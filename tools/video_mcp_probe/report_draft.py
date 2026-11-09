"""Checkpoint probe reports so corrections do not retransmit the whole JSON."""
from contextlib import contextmanager
import fcntl
import json
import re
from pathlib import Path
from typing import Any

from sam3_jobs import write_json

REQUIREMENT_ID = re.compile(r'^R[0-9]+$')


def bad_requirement_ids(data):
    """Requirement IDs anywhere in a draft that are not R1, R2, ... (the format submission requires). Checked as soon
    as a patch introduces one, so nothing is saved against a name the final schema will reject."""
    bad = set()
    for r in data.get('requirements', []) if isinstance(data, dict) else []:
        if isinstance(r, dict) and 'id' in r and not (isinstance(r['id'], str) and REQUIREMENT_ID.match(r['id'])):
            bad.add(str(r['id']))
    def walk(x):
        if isinstance(x, dict):
            for k, v in x.items():
                if k == 'requirement_id' and isinstance(v, str) and not REQUIREMENT_ID.match(v):
                    bad.add(v)
                elif k in ('requirement_ids', 'depends_on') and isinstance(v, list):
                    bad.update(str(i) for i in v if not (isinstance(i, str) and REQUIREMENT_ID.match(i)))
                else:
                    walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    walk(data)
    return bad


class ReportDraft:
    def __init__(self, workspace, report_type, save_report):
        self.workspace = Path(workspace)
        self.path = self.workspace / 'probe_report_draft.json'
        self.report_type = report_type
        self.save_report = save_report

    @contextmanager
    def locked(self):
        with (self.workspace / 'probe_report_draft.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield

    def load(self):
        return json.loads(self.path.read_text()) if self.path.exists() else {}

    def store(self, value):
        write_json(self.path, value)
        # A changed/invalid draft must never leave a stale accepted report behind.
        (self.workspace / 'probe_report.json').unlink(missing_ok=True)

    def read(self, path):
        with self.locked():
            data = self.load()
            if not path:
                return {'status': 'draft', 'sections': list(data),
                        'missing_sections': sorted(set(self.report_type.model_fields) - set(data)),
                        'note': 'Read one section/item by path. Patch only changed fields; submit_probe_report() validates the saved draft.'}
            value = data
            for depth, key in enumerate(path):
                try:
                    value = value[key]
                except (KeyError, IndexError, TypeError):
                    raise ValueError(f'Path {path[:depth + 1]} is not in the draft yet (sections present: {sorted(data)})')
            return {'status': 'draft', 'path': path, 'value': value}

    def patch(self, path, value):
        if not path or path[0] not in self.report_type.model_fields:
            raise ValueError('Path must start with a report field from submit_probe_report schema')
        if any(type(key) not in {str, int} or (type(key) is int and key < 0) for key in path):
            raise ValueError('Paths use field names and nonnegative array indices')
        json.dumps(value, allow_nan=False)
        with self.locked():
            if path[0] == 'external_candidates' and value:
                workflow = self.workspace / 'probe_workflow.json'
                state = json.loads(workflow.read_text()) if workflow.exists() else {}
                if state.get('stage') not in {'verify', 'select'}:
                    raise ValueError('Save the candidate list and enter stage verify before writing quality assessments')
            data = self.load(); parent = data
            before = bad_requirement_ids(data)
            for depth, key in enumerate(path[:-1]):
                try:
                    parent = parent[key]
                except (KeyError, IndexError, TypeError):
                    raise ValueError(f'Path {path[:depth + 1]} does not exist in the draft yet: create it first '
                                     f'(patch that path with {{}} for a section or [] for a list), then set the field')
            key = path[-1]
            if isinstance(parent, list):
                if type(key) is not int or key > len(parent):
                    raise ValueError('Use an existing array index, or its length to append one item')
                if key == len(parent): parent.append(value)
                else: parent[key] = value
            elif isinstance(parent, dict) and isinstance(key, str):
                parent[key] = value
            else:
                raise ValueError('Path does not name a field or array item')
            introduced = bad_requirement_ids(data) - before
            if introduced:
                raise ValueError('Requirement IDs must be R1, R2, R3, ... (the submission schema requires ^R[0-9]+$); '
                                 f'not saved: {sorted(introduced)}. Use R-numbers for requirements and in every '
                                 'requirement_id / requirement_ids / depends_on reference.')
            self.store(data)
        return {'status': 'draft_saved', 'path': path, 'validated': False}

    def submit(self, report=None):
        with self.locked():
            data = report.model_dump() if hasattr(report, 'model_dump') else report
            if data is None: data = self.load()
            if not data:
                raise ValueError('No saved draft; write report sections with probe_report_patch first')
            self.store(data)
            try:
                return self.save_report(data, self.workspace)
            except ValueError as exc:
                raise ValueError(str(exc) + '\nDraft retained. Use probe_report_read/probe_report_patch for small corrections, then submit_probe_report with no report argument. Do not retype the full report or strengthen unsupported claims to pass validation.') from exc


def register_draft_tools(server, draft):
    @server.tool()
    def probe_report_read(path: list[str | int] | None = None) -> dict:
        """Read a saved report section/item; omit path for a compact section inventory.
        Example path: ["requirements", 0]. Drafts are unvalidated, not final results.
        """
        return draft.read(path or [])

    @server.tool()
    def probe_report_patch(path: list[str | int], value: Any) -> dict:
        """Save one report section, array item, or field without retransmitting the report.
        Start arrays with [], then append individual items at index equal to length.
        For nested candidates append {}, initialize quality with {}, and fill its
        fields/lists separately. Prefer a field or small item over a whole nested
        quality assessment; the draft need not be schema-complete until submission.
        Example path: ["requirements", 0, "adequacy_reason"]. Use submit_probe_report()
        without a report argument to validate the assembled draft. Changes still need
        evidence; never relabel uncertainty merely to satisfy a validator.
        """
        return draft.patch(path, value)
