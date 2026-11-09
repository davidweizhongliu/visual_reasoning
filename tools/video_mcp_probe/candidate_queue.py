"""Persistent discovery output, independent of the report's quality judgments."""
from contextlib import contextmanager
import fcntl
import json
from pathlib import Path
import re

from pydantic import BaseModel, ConfigDict, Field
from sam3_jobs import write_json


def normalized_name(value):
    return ' '.join(re.findall(r'\w+', value.casefold()))


class CandidateSeed(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)
    name: str = Field(min_length=1, max_length=200)
    requirement_ids: list[str] = Field(min_length=1)
    reason: str = Field(min_length=1)
    aliases: list[str] = Field(default_factory=list)


class CandidateQueue:
    def __init__(self, workspace):
        self.workspace = Path(workspace)
        self.path = self.workspace / 'candidate_models.json'
        self.draft_path = self.workspace / 'probe_report_draft.json'

    @contextmanager
    def locked(self):
        # Share the draft lock: adding a candidate also creates its pending report row.
        with (self.workspace / 'probe_report_draft.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield

    def load(self):
        return json.loads(self.path.read_text()) if self.path.exists() else {'version': 1, 'candidates': []}

    def draft(self):
        return json.loads(self.draft_path.read_text()) if self.draft_path.exists() else {}

    def add(self, candidates):
        candidates = [CandidateSeed.model_validate(c) for c in candidates]
        with self.locked():
            draft = self.draft()
            requirements = {r['id'] for r in draft.get('requirements', [])}
            if not requirements:
                raise ValueError('Save the inspected-video requirements before registering candidate names')
            data = self.load()
            by_name = {normalized_name(c['name']): c for c in data['candidates']}
            leads = draft.setdefault('discovery_leads', [])
            lead_names = {normalized_name(l['name']) for l in leads}
            for candidate in candidates:
                malformed = [r for r in candidate.requirement_ids if not re.fullmatch(r'R[0-9]+', r)]
                if malformed:
                    raise ValueError(f'Requirement IDs must be R1, R2, ... (not {malformed}); give the draft\'s '
                                     'requirements R-number IDs with probe_report_patch first')
                if not normalized_name(candidate.name) or not set(candidate.requirement_ids) <= requirements:
                    raise ValueError('Candidate needs a model name and known requirement IDs')
                if any(not normalized_name(alias) for alias in candidate.aliases):
                    raise ValueError('Aliases must be nonempty model names')
                key = normalized_name(candidate.name)
                if key in by_name:
                    saved = by_name[key]
                    saved['requirement_ids'] = sorted(set(saved['requirement_ids']) | set(candidate.requirement_ids))
                    saved['aliases'] = sorted(set(saved.get('aliases', [])) | set(candidate.aliases))
                    for lead in leads:
                        if normalized_name(lead['name']) == key:
                            lead['requirement_ids'] = sorted(set(lead['requirement_ids']) | set(candidate.requirement_ids))
                else:
                    saved = candidate.model_dump()
                    data['candidates'].append(saved)
                    by_name[key] = saved
                if key not in lead_names:
                    leads.append(dict(name=saved['name'], requirement_ids=saved['requirement_ids'][:],
                        source_document_id=None, source_url=None, source_quote=None,
                        upstream_queries=[], repository_id=None, status='pending', finding=saved['reason']))
                    lead_names.add(key)
            # Commit the durable list first; a missing draft mirror is detectable/recoverable.
            write_json(self.path, data)
            write_json(self.draft_path, draft)
            (self.workspace / 'probe_report.json').unlink(missing_ok=True)
        return self.read()

    def read(self):
        data = self.load()
        leads = {normalized_name(l['name']): l for l in self.draft().get('discovery_leads', [])}
        rows = []
        for candidate in data['candidates']:
            lead = leads.get(normalized_name(candidate['name']), {})
            rows.append({**candidate, 'status': lead.get('status', 'pending'),
                         'finding': lead.get('finding'), 'repository_id': lead.get('repository_id')})
        pending = [r['name'] for r in rows if r['status'] == 'pending']
        return {'artifact': 'candidate_models.json', 'candidates': rows, 'pending_models': pending,
                'next_model': pending[0] if pending else None,
                'note': 'Discovery list is unverified and uncapped. Investigate every entry before choosing at most three final models.'}

    def validate(self, leads):
        if not self.path.exists():
            raise ValueError('Save the discovery list with probe_candidates_add before verification; [] is allowed if no promising model was found')
        seeds = {normalized_name(c['name']): c for c in self.load()['candidates']}
        rows = {normalized_name(l.name): l for l in leads}
        if len(rows) != len(leads):
            raise ValueError('Keep one investigation row per saved candidate name')
        missing = set(seeds) - set(rows)
        if missing:
            raise ValueError('A saved candidate was dropped; restore its investigation row: ' + ', '.join(seeds[k]['name'] for k in sorted(missing)))
        unregistered = set(rows) - set(seeds)
        if unregistered:
            raise ValueError('Register discovered models with probe_candidates_add first: ' + ', '.join(rows[k].name for k in sorted(unregistered)))
        for key, lead in rows.items():
            if not set(seeds[key]['requirement_ids']) <= set(lead.requirement_ids):
                raise ValueError(f'{lead.name}: retain the requirements from the saved discovery list')
        return seeds


def register_candidate_tools(server, workspace):
    queue = CandidateQueue(workspace)

    @server.tool()
    def probe_candidates_add(candidates: list[CandidateSeed]) -> dict:
        """Save named candidates BEFORE verification: name, requirement_ids, reason,
        optional aliases. Prior-knowledge suggestions need no URL, citation or proven
        suitability. Include every model you propose to investigate. Append new leads
        as discovery continues; existing names cannot be removed. Automatically creates
        pending discovery_leads rows in the report draft. An explicit [] saves an empty
        list when nothing promising was found. The final three-model limit does not
        apply to this discovery list.
        """
        return queue.add(candidates)

    @server.tool()
    def probe_candidates_read() -> dict:
        """Read the saved candidate list, current dispositions, and next pending model.
        Verification works through this list. Use probe_report_patch to record each
        discovery_leads item's sources, actual upstream searches and final disposition;
        do not reconstruct or replace the candidate list at report submission.
        """
        return queue.read()
