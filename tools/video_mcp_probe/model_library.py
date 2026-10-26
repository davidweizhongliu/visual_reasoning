"""Per-evaluation model knowledge, available only after independent discovery.

The library has no agent-facing search/list operation. Publications are immutable,
content-addressed snapshots made by the trusted stage runners, not model-written
claims. Reports, answers, source-video observations and predictions are not shared.
"""
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import wraps
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re

from candidate_queue import CandidateQueue, normalized_name
from sam3_jobs import write_json

VERSION = 1
GUIDANCE = '''
RESEARCH LIBRARY: First inspect this video, assess the base tools, save requirements
and search briefs, perform independent general web discovery, and save the named
candidate list. Only AFTER checkpointing stage=verify may you call
model_library_lookup for a name in that discovery list, then model_library_read
for a returned entry. No library inventory or capability search is available.
Use cached primary documents, exact benchmark protocols and integration recipes
to avoid repeating verified research. They are dated snapshots, not fresh web
verification. Continue external research for missing/stale facts, different
checkpoints or new alternatives. Never choose a model merely because it is cached.
Reassess documented scope, domain, RGB/grayscale, input/output and target scale for
THIS video. Other questions' recommendations, predictions and answers are not
reusable; probe_catalog.training_evidence (ratings and recommendations from completed
earlier runs) is the exception and is described there.
All normal quality gates and citations still apply. Code that worked previously
is a starting recipe, not proof of compatibility or accuracy on this video.
'''


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def file_digest(path):
    sha = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            sha.update(chunk)
    return sha.hexdigest()


def read_json(path, default=None):
    return json.loads(Path(path).read_text()) if Path(path).is_file() else default


def policies():
    from model_quality import QUALITY_POLICY_VERSION
    from research_workflow import WORKFLOW_VERSION
    from web_research import RESEARCH_POLICY_VERSION
    return dict(library=VERSION, quality=QUALITY_POLICY_VERSION,
                workflow=WORKFLOW_VERSION, research=RESEARCH_POLICY_VERSION)


class Library:
    def __init__(self, root, max_age_days=30):
        self.root = Path(root).resolve()
        self.max_age_days = float(max_age_days)
        if not 0 < self.max_age_days <= 365:
            raise ValueError('Library max_age_days must be in (0, 365]')

    @contextmanager
    def locked(self):
        self.root.mkdir(parents=True, exist_ok=True)
        with (self.root/'library.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield

    def publish(self, payload, publication):
        """Immutable payload with first-publication time; a cache hit cannot refresh age."""
        payload = dict(payload, policy_versions=policies())
        key = digest(payload)
        with self.locked():
            path = self.root/'entries'/f'{key}.json'
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists():
                write_json(path, dict(entry_id=key, published_at=datetime.now(timezone.utc).isoformat(),
                                     publication=publication, payload=payload))
            saved = read_json(path)
            index = read_json(self.root/'index.json', {'schema_version': VERSION, 'entries': {}})
            index['entries'][key] = dict(model=payload['repository']['repo_id'],
                revision=payload['repository']['revision'], kind=payload['kind'],
                published_at=saved['published_at'], file='entries/'+key+'.json')
            write_json(self.root/'index.json', index)
        return key

    def read(self, key):
        if not re.fullmatch(r'[0-9a-f]{64}', key):
            raise ValueError('Use an entry_id returned for this model')
        path = self.root/'entries'/f'{key}.json'
        if path.is_symlink():
            raise ValueError('Library entry may not be a symlink')
        value = read_json(path)
        if not value or value['entry_id'] != key or digest(value['payload']) != key:
            raise ValueError('Library entry failed integrity verification')
        if value['payload']['policy_versions'] != policies():
            raise ValueError('Library entry uses a different validation policy; research again')
        age = (datetime.now(timezone.utc)-datetime.fromisoformat(value['payload'].get('evidence_at') or value['published_at'])).total_seconds()/86400
        if age < 0 or age > self.max_age_days:
            raise ValueError('Library entry is stale; research again')
        return value

    def matching(self, names=None, repository=None):
        matches = []
        names = {normalized_name(n) for n in names or []}
        for path in sorted((self.root/'entries').glob('*.json')):
            try:
                value = self.read(path.stem)
            except (ValueError, OSError, KeyError):
                continue  # Bad/stale entries never substitute for research.
            payload = value['payload']
            if repository is not None:
                saved = payload['repository']
                if any(saved.get(k) != repository.get(k) for k in ('kind', 'repo_id', 'revision')):
                    continue
            elif not names & {normalized_name(n) for n in payload['names']}:
                continue
            matches.append(value)
        return matches


def configured(env=None):
    env = os.environ if env is None else env
    root = env.get('VR_RESEARCH_CACHE')
    return Library(root, env.get('VR_RESEARCH_CACHE_MAX_AGE_DAYS', '30')) if root else None


def documents_for(research, repository_ids):
    """Save primary source text, preserving its original retrieval time and hash."""
    docs = {}
    for key, doc in research['documents'].items():
        if doc.get('repository_id') not in repository_ids:
            continue
        if hashlib.sha256(doc['content'].encode()).hexdigest() != doc['sha256']:
            raise ValueError('Cannot publish a changed source document')
        docs[key] = doc
    return docs


def publish_research(workspace, validated, env=None):
    library = configured(env)
    if library is None:
        return []
    workspace = Path(workspace)
    report = validated['report']
    research = read_json(workspace/'model_repositories.json')
    queue = CandidateQueue(workspace).load()['candidates']
    seeds = {normalized_name(c['name']): c for c in queue}
    published = []
    # Publish researched candidates, including documented exclusions. Decisions and
    # video-specific adequacy judgments are deliberately not transferred.
    for candidate in report['external_candidates']:
        rid = candidate['repository_id']; repo = research['repositories'][rid]
        leads = [l for l in report['discovery_leads'] if l.get('repository_id') == rid]
        names = {repo['repo_id']}
        for lead in leads:
            names.add(lead['name'])
            names.update(seeds.get(normalized_name(lead['name']), {}).get('aliases', []))
        quality = candidate['quality']
        benchmarks = [{k: b[k] for k in ('metric', 'value', 'unit', 'dataset', 'split', 'protocol',
            'evaluated_model', 'citations')} for b in quality['benchmarks']]
        # Carry source evidence for scope; never carry the previous video's match rating.
        scope = {digest(dict(document_id=c['document_id'], quote=c['quote'])):
                 dict(document_id=c['document_id'], quote=c['quote'])
                 for d in quality['domain_evidence'] for c in d['citations']}
        facts = dict(release=quality['release'], benchmarks=benchmarks,
            documented_scope=list(scope.values()), weights_status=quality['weights_status'],
            weights_citations=quality['weights_citations'], inference_status=quality['inference_status'],
            inference_citations=quality['inference_citations'])
        payload = dict(kind='research', names=sorted(names), repository=repo,
            repositories={rid: repo}, documents=documents_for(research, {rid}), facts=facts)
        origins = [research.get('cache_document_origins', {}).get(key) for key in payload['documents']]
        if any(origins): payload['evidence_at'] = min(x for x in origins if x)
        published.append(library.publish(payload, dict(stage='probe', source_report_sha256=digest(validated))))
    return published


def publish_downloads(workspace, report, env=None):
    library = configured(env)
    if library is None:
        return []
    workspace = Path(workspace)
    research = read_json(workspace/'model_repositories.json')
    plans = read_json(workspace/'download_plans.json', {})
    published = []
    for model in report['models']:
        if model['status'] != 'complete':
            continue
        plan = plans[model['repository_id']]
        files = []
        for file in plan['files']:
            if file_digest(file['local_path']) != file['sha256']:
                raise ValueError('Changed checkpoint cannot be published')
            files.append({k: file[k] for k in ('filename', 'role', 'bytes', 'sha256', 'source', 'local_path')})
        repo = plan['repository']
        ids = {plan['repository_id']} | {a['source_repository_id'] for a in plan['artifacts'] if a.get('source_repository_id')}
        payload = dict(kind='download', names=[repo['repo_id']], repository=repo,
            repositories={key: research['repositories'][key] for key in ids},
            documents=documents_for(research, ids), checkpoint=plan['checkpoint'], files=files,
            artifacts=[{k: a[k] for k in ('document_id', 'quote', 'filename', 'role', 'purpose',
                'url', 'source_repository_id', 'path', 'expected_sha256')} for a in plan['artifacts']])
        published.append(library.publish(payload, dict(stage='download')))
    return published


def publish_inference(workspace, report, job_root, env=None):
    library = configured(env)
    if library is None:
        return []
    workspace = Path(workspace); research = read_json(workspace/'model_repositories.json')
    published = []
    for model in report['models']:
        if model['status'] != 'inferred':
            continue
        request_id = model['validation']['request_id']
        if not re.fullmatch(r'[0-9a-f]{64}', request_id):
            raise ValueError('Invalid inference request identity')
        root = Path(job_root)/request_id
        plan = read_json(root/'plan.json'); job = read_json(root/'job.json')
        if plan['plan_sha256'] != job['identity']['plan_sha256']:
            raise ValueError('Integration plan identity changed')
        if hashlib.sha256(plan['adapter_code'].encode()).hexdigest() != plan['adapter_sha256']:
            raise ValueError('Integration adapter changed')
        repo = research['repositories'][model['repository_id']]
        recipe = {k: plan[k] for k in ('adapter_code', 'adapter_sha256', 'packages', 'environment',
            'editable_repositories', 'requirement_files', 'requires_cuda')}
        # Keep frame-sampling assumptions explicitly as adaptation requirements.
        recipe['previous_frame_step'] = plan['frame_step']
        recipe['checkpoint_files'] = [{k: f[k] for k in ('filename', 'sha256', 'role')} for f in plan['cached_artifacts']]
        ids = {r['repository_id'] for r in plan['repositories']}
        payload = dict(kind='integration', names=[repo['repo_id']], repository=repo,
            repositories={key: research['repositories'][key] for key in ids},
            documents=documents_for(research, ids), checkpoint=model['checkpoint'], recipe=recipe,
            executor_versions={k:v for k,v in job['identity'].items() if k.endswith('_sha256') and k != 'plan_sha256'},
            execution_verified=True,
            note='Previously executed; recheck checkpoint, preprocessing, input domain and current environment. No prior predictions or accuracy rating is transferred.')
        # Retain reusable dependency resolution, not the video-specific output manifest.
        resolution = {}
        for name in ('environment.resolved.json', 'environment.lock.txt', 'torch_compatibility.json'):
            p = root/'build'/name
            if p.is_file():
                resolution[name] = dict(content=p.read_text(), sha256=file_digest(p))
        payload['dependency_resolution'] = resolution
        published.append(library.publish(payload, dict(stage='inference', request_id=request_id)))
    return published


VERDICTS = ('useful', 'uncertain', 'unusable')


def footage_profile(workspace):
    """Footage type for a rating: research's domain label plus measured video format.

    Deliberately excludes questions, observations and validation notes, which can
    describe the answer; ratings only say how well a model worked on similar footage.
    """
    import subprocess
    selection = read_json(Path(workspace)/'inference_selection.json')
    domain = None
    try:
        rows = read_json(Path(selection['download_report']))
        row = next(r for r in rows if r['key'] == selection['key'])
        probes = read_json(Path(row['probe_report']))
        probe = next(r for r in probes if r['key'] == selection['key'])
        domain = probe['report']['video_assessment']['domain']
    except (KeyError, StopIteration, TypeError, OSError, ValueError):
        pass
    probe = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
                            'stream=width,height,r_frame_rate', '-of', 'json', selection['source_video']],
                           capture_output=True, text=True, timeout=60)
    stream = (json.loads(probe.stdout or '{}').get('streams') or [{}])[0]
    num, _, den = str(stream.get('r_frame_rate', '0/1')).partition('/')
    fps = round(float(num) / float(den or 1), 2) if num else None
    return dict(domain=coarse_domain(domain), width=stream.get('width'), height=stream.get('height'), fps=fps)


def coarse_domain(label):
    """Map research's free-text domain to a preset category, so ratings aggregate and
    carry no video-specific details (teams, venues, events)."""
    from research import DOMAINS
    text = ' ' + re.sub(r'[^a-z0-9]+', ' ', str(label or '').casefold()) + ' '
    # Longer terms first: 'beach volleyball' before 'volleyball', 'table tennis' before 'tennis'.
    for key, term in sorted(DOMAINS.items(), key=lambda kv: -len(kv[1])):
        if term and f' {term} ' in text:
            return key
    return 'other'


def publish_ratings(workspace, report, env=None):
    """After a completed inference stage: one verdict per validated model, for later runs.

    Published only after the stage finishes, so a run never sees its own ratings.
    """
    library = configured(env)
    if library is None:
        return []
    workspace = Path(workspace); research = read_json(workspace/'model_repositories.json')
    footage = footage_profile(workspace)
    published = []
    for model in report['models']:
        verdict = (model.get('validation') or {}).get('verdict')
        if model.get('status') != 'inferred' or verdict not in VERDICTS:
            continue
        repo = research['repositories'][model['repository_id']]
        payload = dict(kind='rating', names=[repo['repo_id']], repository=repo, repositories={},
            documents={}, checkpoint=model['checkpoint'], capability=repo.get('capability'),
            verdict=verdict, footage=footage,
            # Distinguishes independent ratings; it identifies a run, not a question's content.
            observation=hashlib.sha256(str(workspace.resolve()).encode()).hexdigest()[:16])
        if report.get('key'):
            # Opaque question identity: reruns of one question replace, not add to, its rating.
            payload['question'] = hashlib.sha256(report['key'].encode()).hexdigest()[:16]
        published.append(library.publish(payload, dict(stage='inference_rating')))
    return published


def training_evidence(env=None):
    """Priors for research from completed earlier runs: recommendations and rating counts."""
    library = configured(env)
    if library is None or not (library.root/'entries').is_dir():
        return None
    # One vote per (domain, model, question): the latest rating wins, so rerunning the same
    # questions cannot inflate a model's counts.
    latest = {}
    for path in sorted((library.root/'entries').glob('*.json')):
        try:
            value = library.read(path.stem)
        except (ValueError, OSError, KeyError):
            continue  # Stale or invalid entries are never evidence.
        payload = value['payload']
        if payload.get('kind') != 'rating':
            continue
        vote = (coarse_domain(payload['footage']['domain']), payload['repository']['repo_id'],
                payload.get('question') or payload['observation'])
        when = (payload.get('evidence_at') or value['published_at'], path.stem)
        if vote not in latest or when > latest[vote][0]:
            latest[vote] = (when, payload)
    summary = {}
    for (domain, model, _), (_, payload) in sorted(latest.items()):
        footage = payload['footage']
        key = (domain, model)
        row = summary.setdefault(key, dict(domain=key[0], model=key[1], capabilities=[],
                                           checkpoints=[], ratings={v: 0 for v in VERDICTS}, formats=[]))
        row['ratings'][payload['verdict']] += 1
        if payload.get('capability') and payload['capability'] not in row['capabilities']:
            row['capabilities'].append(payload['capability'])
        if payload['checkpoint'] not in row['checkpoints']:
            row['checkpoints'].append(payload['checkpoint'])
        shape = f"{footage.get('width')}x{footage.get('height')}@{footage.get('fps')}"
        if shape not in row['formats']:
            row['formats'].append(shape)
    recommendations = read_json(library.root/'recommendations.json', {}).get('recommendations', [])
    return dict(recommendations=recommendations,
                ratings=sorted(summary.values(), key=lambda r: (r['domain'], -r['ratings']['useful'],
                               r['ratings']['unusable'], r['model'])),
                note=('Priors from earlier training runs: how models were rated (useful/uncertain/unusable) '
                      'after source-frame validation on similar footage (one latest rating per training '
                      'question; several questions may share a video), plus operator recommendations. '
                      'They are evidence about similar videos, not this one: verify documentation and fit as usual.'))


def import_documents(payload, research, published_at=None):
    """Reuse evidence through the existing document tools and quality validators."""
    data = research._read()
    for repo in payload['repositories'].values():
        research.policy.url(repo['url'])
    for doc in payload['documents'].values():
        if hashlib.sha256(doc['content'].encode()).hexdigest() != doc['sha256']:
            raise ValueError('Cached source hash mismatch')
        for url in (doc.get('url'), doc.get('requested_url')):
            if url:
                research.policy.url(url)
        research.policy.content(doc['content'], doc.get('title', ''))
    for collection in ('repositories', 'documents'):
        for key, value in payload[collection].items():
            if key in data[collection] and data[collection][key] != value:
                # Never overwrite fresh evidence or a currently pinned revision.
                if collection == 'repositories':
                    if any(data[collection][key].get(k) != value.get(k) for k in ('kind','repo_id','revision','url')):
                        raise ValueError('Cached repository identity conflicts with current research')
                elif data[collection][key].get('sha256') != value.get('sha256'):
                    raise ValueError('Cached evidence identity conflicts with current research')
            else:
                data[collection][key] = value
                if collection == 'documents' and published_at:
                    data.setdefault('cache_document_origins', {})[key] = payload.get('evidence_at') or published_at
    data['history'].append(dict(action='library_read', repository_id=payload['repository']['repository_id']))
    research._save(data)


def serialized_access(method):
    @wraps(method)
    def wrapped(self, *args, **kwargs):
        with (self.workspace/'model_library_access.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            return method(self, *args, **kwargs)
    return wrapped


class ProbeLibrary:
    def __init__(self, workspace, research, library):
        self.workspace = Path(workspace); self.research = research; self.library = library
        self.access_path = self.workspace/'model_library_access.json'

    def authorize(self, name):
        from research_workflow import WORKFLOW_VERSION, validate_discovery
        from report import Requirement
        from research_workflow import SearchBrief
        state = read_json(self.workspace/'probe_workflow.json', {})
        if state.get('version') != WORKFLOW_VERSION or state.get('stage') not in {'verify', 'select'}:
            raise ValueError('Complete independent discovery and checkpoint verify before library access')
        draft = CandidateQueue(self.workspace).draft()
        requirements = [Requirement.model_validate(r) for r in draft['requirements']]
        briefs = [SearchBrief.model_validate(b) for b in draft['search_briefs']]
        validate_discovery(requirements, briefs, self.research._read())
        access = read_json(self.access_path)
        if access is None:
            access = dict(discovery_candidates=state['discovery_candidates'],
                requirements_sha256=digest(draft['requirements']),
                search_briefs_sha256=digest(draft['search_briefs']), lookups=[])
            write_json(self.access_path, access)  # Freeze before any hit/miss is exposed.
        candidate = next((c for c in access['discovery_candidates'] if normalized_name(c['name']) == normalized_name(name)), None)
        if candidate is None:
            raise ValueError('Library lookup requires a name saved in the independent discovery snapshot')
        if not set(candidate['requirement_ids']) <= {r.id for r in requirements}:
            raise ValueError('Candidate no longer maps to the current requirements')
        capabilities = {r.capability for r in requirements if r.id in candidate['requirement_ids']}
        if not any(h['action'] == 'web_search' and h.get('capability') in capabilities
                   for h in self.research._read()['history']):
            raise ValueError('Attempt independent web discovery for this capability before cache lookup')
        return candidate, access

    @serialized_access
    def lookup(self, name):
        candidate, access = self.authorize(name)
        matches = self.library.matching([candidate['name'], *candidate.get('aliases', [])])
        # A model name resolves to research entries; then exact repository revisions
        # identify its independently published weights and integration recipes.
        for value in list(matches):
            matches.extend(self.library.matching(repository=value['payload']['repository']))
        matches = {v['entry_id']: v for v in matches}
        ids = sorted(matches)
        access['lookups'].append(dict(name=candidate['name'], entry_ids=ids,
                                    at=datetime.now(timezone.utc).isoformat()))
        write_json(self.access_path, access)
        return dict(model=candidate['name'], entries=[dict(entry_id=key, kind=matches[key]['payload']['kind'],
            repository=matches[key]['payload']['repository'], published_at=matches[key]['published_at'],
            checkpoint=matches[key]['payload'].get('checkpoint')) for key in ids],
            note='Cached snapshots only. A miss is not evidence that the model is unsuitable; continue external research.')

    @serialized_access
    def read(self, name, entry_id):
        candidate, access = self.authorize(name)
        if not any(normalized_name(row['name']) == normalized_name(candidate['name']) and entry_id in row['entry_ids'] for row in access['lookups']):
            raise ValueError('Look up this independently discovered model before reading its entry')
        value = self.library.read(entry_id)
        import_documents(value['payload'], self.research, value['published_at'])
        return public_entry(value)


def public_entry(value):
    payload = value['payload']
    return dict(entry_id=value['entry_id'], published_at=value['published_at'],
        **{k:v for k,v in payload.items() if k not in ('documents', 'repositories', 'names', 'note')},
        documents=[{k:d.get(k) for k in ('document_id', 'repository_id', 'url', 'path', 'sha256', 'retrieved_at')}
                   for d in payload['documents'].values()],
        note=payload.get('note', 'Reassess fit for this video. Read cached primary documents with document_read/document_search; research missing or changed facts externally.'))


def register_probe_library(server, workspace, research):
    library = configured()
    if library is None:
        return
    probe = ProbeLibrary(workspace, research, library)

    @server.tool()
    def model_library_lookup(model_name: str) -> dict:
        """After independent web discovery and verify checkpoint, look up ONE saved
        candidate name. No browsing, keyword search, wildcard or inventory access.
        Returns matching research/weights/recipes, not recommendations for this video.
        """
        return probe.lookup(model_name)

    @server.tool()
    def model_library_read(model_name: str, entry_id: str) -> dict:
        """Read a returned entry for the independently discovered model. Imports
        primary source snapshots for existing document/citation tools. Reassess
        scope and benchmark applicability; old decisions and answers are not reused.
        """
        return probe.read(model_name, entry_id)


def register_selected_library(server, research, selected):
    """Downstream access is limited to the models already selected by the probe."""
    library = configured()
    if library is None:
        return

    @server.tool()
    def model_library_recipes(repository_id: str) -> dict:
        """Read cached download/inference recipes for an already selected exact
        repository revision. Verify checkpoint hashes and current compatibility;
        adapt code as needed and use normal submission/validation tools.
        """
        if repository_id not in selected:
            raise ValueError('Use an already selected repository_id')
        matches = library.matching(repository=selected[repository_id]['repository'])
        entries = []
        for value in matches:
            if value['payload']['kind'] in {'download', 'integration'}:
                import_documents(value['payload'], research, value['published_at'])
                # Re-authorize cached dependencies only along saved primary-document links.
                allowed = research.allowed()
                while True:
                    linked = {repo['repository_id'] for repo in value['payload']['repositories'].values()
                              if any(doc.get('repository_id') in allowed and repo['url'] in doc.get('links', [])
                                     for doc in value['payload']['documents'].values())}
                    expanded = allowed | linked
                    if expanded == allowed: break
                    allowed = expanded
                write_json(research.access_path, sorted(allowed))
                entries.append(public_entry(value))
        return dict(entries=entries, note='Recipes do not automatically execute or bypass smoke tests and source-frame validation.')


def publication_audit(workspace, stage, publish, *args, **kwargs):
    """Cache availability must not discard a successful evaluation result."""
    if configured(kwargs.get('env')) is None:
        return {}
    try:
        result = dict(status='published', entry_ids=publish(workspace, *args, **kwargs))
    except Exception as exc:
        result = dict(status='failed', error=type(exc).__name__ + ': ' + str(exc)[:1000])
    write_json(Path(workspace)/('research_cache_' + stage + '.json'), result)
    return result
