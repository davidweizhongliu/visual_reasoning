"""Documentation-only discovery with general search and dataset exclusions."""
import base64
import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import PurePosixPath
from urllib.parse import quote, urlsplit
from urllib.error import HTTPError

from repository_browser import RepositoryBrowser, BANNED, URL_RE, _clean_path, _safe_repo_name, canonical_capability
from web_research import (arxiv_key, secure_link, READABLE_NAMES, ResearchPolicy, ResearchBlocked, fetch_public, extract_document,
                          search_backend, search_error, MAX_TEXT)
from document_access import document_page, search_document, document_links_page

# Links kept per saved document, in document order (an alphabetical cut of 100 dropped weight links
# that appear late in long READMEs).
MAX_LINKS = 1000

CAPABILITIES = {
    'ball_tracking': ('ball tracking', 'ball'),
    'small_fast_object_tracking': ('small fast object tracking', 'object-tracking'),
    'object_detection': ('object detection', 'object-detection'),
    'video_segmentation': ('video object segmentation', 'video-object-segmentation'),
    'point_tracking': ('point tracking', 'point-tracking'),
    'pose': ('pose estimation', 'pose-estimation'),
    'action_recognition': ('action recognition', 'action-recognition'),
    'fine_grained_action': ('fine grained action recognition', 'action-recognition'),
    'human_object_interaction': ('human object interaction', 'human-object-interaction'),
    'object_state': ('object state recognition', 'state'),
    'depth': ('depth estimation', 'depth-estimation'),
    'optical_flow': ('optical flow', 'optical-flow'),
    'audio_events': ('audio event detection', 'audio-classification'),
    'ocr': ('optical character recognition', 'OCR'),
    'reidentification': ('object re identification', 're-identification'),
    'counting': ('visual object counting', 'counting'),
    'camera_calibration': ('camera calibration', 'camera'),
}
# Research/setup may be tuned to the training set; VideoQA never sees these presets.
DOMAINS = {
    'general': '', 'basketball': 'basketball', 'indoor_volleyball': 'volleyball',
    'beach_volleyball': 'beach volleyball', 'tennis': 'tennis',
    'table_tennis': 'table tennis', 'soccer': 'soccer', 'hockey': 'hockey',
    'boxing': 'boxing', 'climbing': 'climbing', 'horse_racing': 'horse racing',
    'hands_objects': 'hand object', 'tabletop': 'tabletop', 'text': 'text',
    'small_objects': 'small object', 'low_resolution': 'low resolution',
}
DOMAIN_SEARCH = ('Optional domain: a preset key from domains, or free text derived from the inspected '
                 'video and requirement for anything else. Dataset, question, video-ID and answer '
                 'lookups remain blocked.')


class ProbeResearch(RepositoryBrowser):
    READABLE_SUFFIXES = {'.md', '.rst', '.txt', '.py', '.yaml', '.yml', '.toml', '.cfg', '.ini', '.json', '.sh', '.cff'}
    def __init__(self, workspace):
        super().__init__(workspace)
        self.policy = ResearchPolicy(workspace)
        self.workflow = None

    def _require_research(self):
        if self.workflow is not None:
            self.workflow.require_started()

    def _request_json(self, url):
        headers = {'Accept': 'application/vnd.github+json'}
        if urlsplit(url).hostname == 'api.github.com' and os.environ.get('GITHUB_TOKEN'):
            headers['Authorization'] = 'Bearer ' + os.environ['GITHUB_TOKEN']
        raw, _, _, _ = fetch_public(self.policy, url, headers=headers, max_bytes=2_000_000)
        return json.loads(raw)

    def _document(self, document_id):
        doc = self._read()['documents'].get(document_id)
        if not doc or not isinstance(doc.get('content'), str):
            raise ValueError('Unknown document_id; read a repository document or web page first')
        # Apply current exclusions to restored documents too.
        self.policy.content(doc['content'], doc.get('title', ''))
        return doc

    def document_read(self, document_id, offset=0, length=4000):
        return document_page(self._document(document_id), offset, length)

    def document_search(self, document_id, query, offset=0, limit=6):
        return search_document(self._document(document_id), query, offset, limit)

    def document_links(self, document_id, offset=0, limit=10):
        doc = dict(self._document(document_id))
        safe = []
        for link in doc.get('links', []):
            try:
                safe.append(self.policy.url(link))
            except (ResearchBlocked, ValueError):
                pass
        doc['links'] = safe
        return document_links_page(doc, offset, limit)

    def _register(self, data, **kwargs):
        self.policy.url(kwargs['url'])
        self.policy.check_text((kwargs.get('metadata') or {}).get('description') or '', dataset_title=True)
        return super()._register(data, **kwargs)

    def web_search(self, query, capability, limit=6):
        if canonical_capability(capability) not in CAPABILITIES or type(limit) is not int or not 1 <= limit <= 10:
            raise ValueError('Use a catalog capability and limit 1..10')
        query = self.policy.query(query)
        self._require_research()
        results = []; blocked = 0; errors = []; diagnostics = []
        try:
            response = search_backend(query, limit)
            if isinstance(response, dict):
                diagnostics = response['backend_diagnostics']
                items = response['results']
            else:
                items = response
            for item in items:
                try:
                    url = self.policy.url(item.get('href') or item.get('url') or '')
                    title = str(item.get('title') or '')
                    snippet = str(item.get('body') or '')
                    self.policy.check_text(title, dataset_title=True)
                    self.policy.check_text(snippet, documentation=True)
                except ResearchBlocked:
                    blocked += 1
                    continue
                if url not in {r['url'] for r in results}:
                    results.append({'url': url, 'title': title, 'snippet': snippet})
                if len(results) >= limit:
                    break
        except Exception as exc:
            errors.append(search_error(exc))
        if not results:
            errors.extend(d for d in diagnostics if d['status'] in {'failed', 'unavailable'})
        record = {'action': 'web_search', 'capability': capability, 'query': query,
                  'results': results, 'blocked_results': blocked, 'errors': errors,
                  'backend_diagnostics': diagnostics,
                  'status': 'failed' if errors else ('complete' if results else 'empty')}
        data = self._read(); data['history'].append(record); self._save(data)
        return {**record, 'note': 'Search snippets are discovery leads, not verified citations. Read primary sources; open model repositories to pin candidates. Failed/empty search leaves discovery unresolved.'}

    def web_read(self, url, repository_id=None):
        url = self.policy.url(url)
        self._require_research()
        data = self._read()
        allowed = set()
        if repository_id:
            repo = self._repo(data, repository_id)
            for doc in data['documents'].values():
                if doc.get('repository_id') == repository_id:
                    for link in doc.get('links', []):
                        try:
                            allowed.add(arxiv_key(self.policy.url(link)))
                        except (ResearchBlocked, ValueError):
                            pass
            # The repository's own pages (its license, docs, raw files) need no link from a document.
            own = re.match(r'https://(?:github\.com|raw\.githubusercontent\.com|huggingface\.co)/' + re.escape(repo['repo_id']) + '(?:/|$)', url)
            if arxiv_key(url) not in allowed and not own:
                raise ValueError('For model-quality citations, first read a pinned repository document linking this exact page/paper')
        raw, kind, final_url, redirects = fetch_public(self.policy, url)
        content, title, links = extract_document(raw, kind, final_url)
        self.policy.content(content, title)
        if len(content) > MAX_TEXT:
            raise ValueError('Document exceeds text limit; read a smaller documentation page')
        safe_links = []
        for link in links:
            try:
                safe_links.append(self.policy.url(secure_link(link)))
            except (ResearchBlocked, ValueError):
                pass
        digest = hashlib.sha256(content.encode()).hexdigest()
        key = 'D' + hashlib.sha256((str(repository_id) + url + digest).encode()).hexdigest()[:20]
        doc = {'document_id': key, 'repository_id': repository_id, 'url': final_url,
               'requested_url': url, 'path': final_url, 'title': title, 'content': content,
               'sha256': digest, 'links': list(dict.fromkeys(safe_links))[:MAX_LINKS], 'redirects': redirects,
               'retrieved_at': datetime.now(timezone.utc).isoformat()}
        data['documents'][key] = doc
        data['history'].append({'action': 'web_read', 'document_id': key, 'url': final_url})
        self._save(data)
        return document_page(doc)

    def open_repository(self, url, capability):
        if canonical_capability(capability) not in CAPABILITIES:
            raise ValueError('Use a catalog capability')
        url = self.policy.url(url)
        self._require_research()
        parsed = urlsplit(url); parts = parsed.path.strip('/').split('/')
        if len(parts) < 2 or parsed.hostname not in {'github.com', 'huggingface.co'}:
            raise ValueError('Use a GitHub or Hugging Face model repository URL')
        if parts[0] in {'datasets', 'spaces', 'api', 'papers', 'collections'}:
            raise ResearchBlocked('Only model repositories can be registered')
        repo_id = _safe_repo_name('/'.join(parts[:2]))
        canonical = f'https://{parsed.hostname}/{repo_id}'
        metadata = {}
        if parsed.hostname == 'github.com':
            kind = 'github'
            try:
                revision = self._request_json(f'https://api.github.com/repos/{repo_id}/commits/HEAD')['sha']
            except HTTPError as exc:
                if exc.code not in {403, 429}: raise
                # Public GitHub embeds the resolved default branch commit in page data.
                raw, _, _, _ = fetch_public(self.policy, canonical)
                match = re.search(rb'"currentOid"\s*:\s*"([0-9a-f]{40})"', raw)
                if not match:
                    raise ValueError('Cannot pin repository after GitHub API rate limit') from exc
                revision = match.group(1).decode()
                metadata['revision_source'] = 'public GitHub page currentOid (API rate limited)'
        else:
            from huggingface_hub import HfApi
            kind = 'huggingface'
            revision = HfApi(endpoint='https://huggingface.co').model_info(repo_id, timeout=30).sha
        data = self._read()
        repo = self._register(data, kind=kind, repo_id=repo_id, revision=revision,
                              capability=capability, url=canonical, metadata=metadata)
        data['history'].append({'action': 'open', 'capability': capability, 'repository_id': repo['repository_id'], 'url': canonical})
        self._save(data)
        return repo

    def follow(self, document_id, url):
        data = self._read(); doc = data['documents'].get(document_id)
        if not doc or url not in doc.get('links', []):
            raise ValueError('URL must appear in a previously read document')
        if not doc.get('repository_id'):
            raise ValueError('Use model_repository_open with a capability for general web links')
        return self.open_repository(url, self._repo(data, doc['repository_id'])['capability'])

    def files(self, repository_id, path='', recursive=False):
        self.policy.check_text(path, dataset_title=True)  # a directory: dataset/annotation folders stay hidden
        result = super().files(repository_id, path, recursive)
        safe = []
        for name in result['paths']:
            try:
                self.policy.check_repository_path(name)
                safe.append(name)
            except ResearchBlocked:
                pass
        result['paths'] = safe
        return result

    def search(self, capability, domain='', source='both', limit=4):
        query_capability = canonical_capability(capability)
        if query_capability not in CAPABILITIES:
            raise ValueError('Use a capability from probe_catalog')
        if not isinstance(domain, str) or len(domain) > 200:
            raise ValueError('domain must be optional free text of at most 200 characters')
        domain = ' '.join(domain.split())
        domain = DOMAINS.get(domain.lower(), domain)  # Preset key, else free text.
        if source not in {'both', 'github', 'huggingface'} or type(limit) is not int or not 1 <= limit <= 8:
            raise ValueError('Invalid source or limit (1..8)')
        gh_term, hf_term = CAPABILITIES[query_capability]
        # Validate before any backend call, including embedded URLs and question text.
        query = self.policy.query(' '.join(x for x in (domain, gh_term) if x))
        self._require_research()
        data = self._read(); found = []; errors = []
        # The domain remains a filter to investigate, never a claim about training data.
        gh_query = query + ' in:name,description'
        hf_query = domain or hf_term
        for kind in ('github', 'huggingface'):
            if source not in {'both', kind}:
                continue
            try:
                if kind == 'github':
                    items = self._request_json('https://api.github.com/search/repositories?q=' +
                        quote(gh_query) + '&per_page=' + str(limit * 2)).get('items', [])
                else:
                    from huggingface_hub import HfApi
                    api = HfApi(endpoint='https://huggingface.co')
                    items = list(api.list_models(search=hf_query, sort='downloads', limit=limit * 2))
                count = 0
                for item in items:
                    repo_id = item['full_name'] if kind == 'github' else item.id
                    if BANNED.search(repo_id) or '/' not in repo_id:
                        continue
                    try:
                        self.policy.check_text(repo_id, dataset_title=True)
                        if kind == 'github':
                            self.policy.check_text(item.get('description') or '', dataset_title=True)
                    except ResearchBlocked:
                        continue
                    if kind == 'github':
                        commit = self._request_json(f'https://api.github.com/repos/{repo_id}/commits/' +
                                                   quote(item.get('default_branch') or 'main', safe=''))
                        revision = commit['sha']; metadata = {'description': item.get('description')}
                    else:
                        info = api.model_info(repo_id, timeout=30)
                        revision = info.sha
                        metadata = {'library': info.library_name, 'downloads': info.downloads}
                    repo = self._register(data, kind=kind, repo_id=repo_id, revision=revision,
                        capability=capability, url=f'https://{"github.com" if kind == "github" else "huggingface.co"}/{repo_id}',
                        metadata=metadata)
                    found.append(repo); count += 1
                    if count >= limit:
                        break
            except Exception as exc:
                errors.append({'source': kind, 'error': type(exc).__name__ + ': ' + str(exc)[:300]})
        record = {'action': 'search', 'capability': capability, 'domain': domain, 'source': source,
                  'queries': {'github': gh_query, 'huggingface': hf_query},
                  'repository_ids': [r['repository_id'] for r in found], 'errors': errors}
        data['history'].append(record); self._save(data)
        return {'repositories': found, 'search': record,
                'note': 'Discovery only; ranking is NOT model quality. Verify training domain, weights, input/output and limitations in pinned documents. Empty or failed search is not proof no suitable model exists.'}

    def read(self, repository_id, path):
        data = self._read(); repo = self._repo(data, repository_id); path = _clean_path(path)
        self.policy.check_repository_path(path)
        # Only bounded technical text. Never snapshots, weights, archives or datasets.
        if (PurePosixPath(path).suffix.lower() not in self.READABLE_SUFFIXES
                and not READABLE_NAMES.match(PurePosixPath(path).name)):
            raise ValueError('Only documentation and technical source text are readable (.md .rst .txt .py '
                             '.yaml .yml .toml .cfg .ini .json .sh, LICENSE*, Dockerfile*, requirements*)')
        if repo['kind'] == 'github':
            try:
                item = self._request_json(f"https://api.github.com/repos/{repo['repo_id']}/contents/{quote(path)}?ref={repo['revision']}")
                if item.get('encoding') != 'base64' or item.get('size', 0) > 250_000:
                    raise ValueError('Not a text file within the 250 KB limit')
                raw = base64.b64decode(item['content'])
            except HTTPError as exc:
                if exc.code not in {403, 429}: raise
                raw, _, _, _ = fetch_public(self.policy,
                    f"https://raw.githubusercontent.com/{repo['repo_id']}/{repo['revision']}/{quote(path)}", max_bytes=250_000,
                    repository_code=True)
        else:
            from huggingface_hub import hf_hub_url
            url = hf_hub_url(repo['repo_id'], path, revision=repo['revision'])
            raw, _, _, _ = fetch_public(self.policy, url, max_bytes=250_000, repository_code=True)
        if len(raw) > 250_000 or b'\0' in raw:
            raise ValueError('Not bounded UTF-8 technical text')
        content = raw.decode('utf-8')
        self.policy.content(content)
        digest = hashlib.sha256(raw).hexdigest()
        doc_id = 'D' + hashlib.sha256((repository_id + ':' + path + ':' + digest).encode()).hexdigest()[:20]
        links = list(dict.fromkeys(secure_link(u.rstrip('.,;:')) for u in URL_RE.findall(content)
                                   if len(u) <= 2048))[:MAX_LINKS]
        doc = {'document_id': doc_id, 'repository_id': repository_id, 'path': path,
               'url': f"{repo['url']}/blob/{repo['revision']}/{quote(path)}",
               'sha256': digest, 'links': links, 'content': content}
        data['documents'][doc_id] = doc
        data['history'].append({'action': 'read', 'repository_id': repository_id, 'document_id': doc_id})
        self._save(data)
        return document_page(doc)
