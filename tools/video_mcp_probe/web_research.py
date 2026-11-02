"""Public model research with query, URL, redirect and content dataset exclusions."""
import fcntl
import html
from html.parser import HTMLParser
import io
import ipaddress
import json
import os
from pathlib import Path
import re
import socket
import tempfile
import time
import unicodedata
import xml.etree.ElementTree as ElementTree
from concurrent.futures import ThreadPoolExecutor
from urllib.error import HTTPError
from urllib.parse import quote, unquote, urlencode, urljoin, urlsplit, urlunsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener, urlopen

RESEARCH_POLICY_VERSION = 1
MAX_BYTES = 4_000_000
MAX_TEXT = 160_000
FORBIDDEN = re.compile(r'(?<![a-z0-9])(?:fable(?:_test_data)?|vstat[a-z_]*|answer[-_ ]?keys?|'
                       r'ground[-_ ]?truth|qa[-_ ]?annotations?)(?![a-z0-9])', re.I)
DATASET = re.compile(r'(?<![a-z0-9])(?:datasets?|annotations?|labels|answer[-_ ]?keys?|'
                     r'ground[-_ ]?truth|test[-_ ]?data|qa[-_ ]?pairs)(?![a-z0-9])', re.I)
# Search queries: models are routinely described by their training data ("COCO dataset",
# "keypoint annotations"), so only answer-key style terms block a query; dataset pages and
# cards found by a search are still filtered by title, URL and content.
QUERY_DATASET = re.compile(r'(?<![a-z0-9])(?:answer[-_ ]?keys?|ground[-_ ]?truth|test[-_ ]?data|'
                           r'qa[-_ ]?pairs)(?![a-z0-9])', re.I)
# Extensionless repository files that are documentation or build text, never data.
READABLE_NAMES = re.compile(r'^(?:license|licence|copying|notice|dockerfile|makefile|readme|citation|'
                            r'authors|changelog|model_card|requirements)(?:[._-][a-z0-9._-]*)?$|^\.git(?:modules|attributes)$', re.I)


def secure_link(url):
    """Documented http:// links are read over https (the policy only fetches https)."""
    return 'https://' + url[len('http://'):] if url.lower().startswith('http://') else url


def raw_file_url(url):
    """The downloadable form of a documented Hugging Face or GitHub "blob" page link (an HTML viewer),
    else the URL itself: huggingface.co/.../blob/REV/PATH -> .../resolve/REV/PATH and
    github.com/O/R/blob/REV/PATH -> raw.githubusercontent.com/O/R/REV/PATH."""
    m = re.match(r'(https://huggingface\.co/(?:(?:spaces|datasets)/)?[^/]+/[^/]+)/blob/(.+)$', url)
    if m:
        return f'{m.group(1)}/resolve/{m.group(2)}'
    m = re.match(r'https://github\.com/([^/]+/[^/]+)/blob/(.+)$', url)
    return f'https://raw.githubusercontent.com/{m.group(1)}/{m.group(2)}' if m else url


def arxiv_key(url):
    """One identity for the abs/pdf/html/versioned forms of an arXiv paper, else the URL itself."""
    m = re.match(r'https?://(?:www\.)?arxiv\.org/(?:abs|pdf|html)/(\d{4}\.\d{4,5})(?:v\d+)?(?:\.pdf)?/?$', url, re.I)
    return 'arxiv:' + m.group(1) if m else url
VIDEO_ID = re.compile(r'\b[a-z][a-z_-]*[-_]\d{3,}[-_]pt\d+\b', re.I)
BLOCKED_URL_PREFIXES = ('https://vision-x-nyu.github.io/vstat-site',
    'https://github.com/vision-x-nyu/vstat',
    'https://huggingface.co/datasets/nyu-visionx/vstat',
    'https://huggingface.co/datasets/vstat-neurips2026/vstat',
    'https://arxiv.org/abs/2606.03920', 'https://arxiv.org/pdf/2606.03920',
    'https://arxiv.org/html/2606.03920')
BLOCKED_EXTENSIONS = {'.csv', '.tsv', '.jsonl', '.parquet', '.arrow', '.zip', '.tar', '.gz',
    '.7z', '.pt', '.pth', '.ckpt', '.safetensors', '.onnx', '.bin', '.npz', '.npy',
    '.mp4', '.webm', '.mov', '.avi', '.mp3', '.wav'}
# Source files of an opened, pinned model repository. A word like "dataset" in their path names
# the repository's own data-loading code (e.g. src/dataloaders/dataset_loader.py), not benchmark
# data, so only the evaluation-specific checks apply to them; .md/.txt/.rst keep the dataset rule.
CODE_SUFFIXES = {'.py', '.yaml', '.yml', '.toml', '.cfg', '.sh'}
BLOCKED_HOSTS = {'kaggle.com', 'www.kaggle.com', 'datasetsearch.research.google.com',
    'universe.roboflow.com',
    'r.jina.ai', 'webcache.googleusercontent.com', 'web.archive.org', 'translate.google.com',
    'bit.ly', 'tinyurl.com', 't.co'}


class ResearchBlocked(ValueError):
    """A model research request would expose excluded data."""


def normalized(value):
    value = unicodedata.normalize('NFKC', html.unescape(str(value)))
    for _ in range(3):
        value = unquote(value)
    return ''.join(c for c in value.casefold() if unicodedata.category(c) != 'Cf')


def words(value):
    return re.findall(r'[a-z0-9]+', normalized(value))


class ResearchPolicy:
    def __init__(self, workspace):
        path = Path(workspace) / 'probe_research_policy.json'
        config = json.loads(path.read_text()) if path.exists() else {}
        self.terms = [normalized(x) for x in config.get('blocked_terms', []) if x]
        self.terms += [normalized(Path(x).stem) for x in config.get('video_names', []) if x]
        self.question_phrases = set()
        for question in config.get('questions', []):
            tokens = words(question)
            size = min(6, len(tokens))
            if size >= 4:
                self.question_phrases.update(' '.join(tokens[i:i+size]) for i in range(len(tokens)-size+1))

    def check_text(self, value, *, dataset_title=False, documentation=False):
        value = normalized(value)
        forbidden = re.compile(r'(?<![a-z0-9])(?:fable(?:_test_data)?|vstat[a-z_]*)(?![a-z0-9])', re.I) if documentation else FORBIDDEN
        if forbidden.search(value) or VIDEO_ID.search(value):
            raise ResearchBlocked('Evaluation dataset identity, video ID, annotations or answers are blocked')
        if any(term in value for term in self.terms):
            raise ResearchBlocked('This evaluation dataset/video identifier is blocked')
        tokens = ' '.join(words(value))
        if any(phrase in tokens for phrase in self.question_phrases):
            raise ResearchBlocked('Evaluation question text is blocked; search for model capabilities instead')
        if dataset_title and DATASET.search(value):
            raise ResearchBlocked('Dataset/annotation pages and searches are blocked')

    def check_repository_path(self, path):
        self.check_text(path, dataset_title=Path(normalized(path)).suffix not in CODE_SUFFIXES)

    def query(self, query):
        if not isinstance(query, str) or not 3 <= len(query.strip()) <= 400:
            raise ValueError('Use a model-research query of 3..400 characters')
        self.check_text(query)
        if QUERY_DATASET.search(normalized(query)):
            raise ResearchBlocked('Answer-key/ground-truth searches are blocked; search for model capabilities instead')
        # Validate URLs supplied as search operands as well as normal prose.
        for url in re.findall(r'https?://\S+', query):
            self.url(url)
        return query.strip()

    def url(self, url, *, repository_code=False):
        if not isinstance(url, str) or len(url) > 2048:
            raise ResearchBlocked('Invalid research URL')
        self.check_text(url)
        if any(normalized(url).startswith(prefix) for prefix in BLOCKED_URL_PREFIXES):
            raise ResearchBlocked('VSTAT project, repositories and paper are blocked')
        parsed = urlsplit(url)
        host = (parsed.hostname or '').lower().rstrip('.')
        if parsed.scheme != 'https' or not host or parsed.username or parsed.password or parsed.port not in (None, 443):
            raise ResearchBlocked('Only public HTTPS documentation URLs are allowed')
        if host in BLOCKED_HOSTS or any(host.endswith('.'+x) for x in BLOCKED_HOSTS):
            raise ResearchBlocked('Dataset host or proxy/cache URL is blocked')
        if host in {'localhost', 'localhost.localdomain'} or host.endswith(('.local', '.internal')):
            raise ResearchBlocked('Private addresses are blocked')
        try:
            address = ipaddress.ip_address(host)
        except ValueError:
            address = None
        if address and not address.is_global:
            raise ResearchBlocked('Private addresses are blocked')
        path = normalized(parsed.path)
        code = repository_code and Path(path).suffix in CODE_SUFFIXES
        if (DATASET.search(path) and not code) or DATASET.search(normalized(parsed.query)):
            raise ResearchBlocked('Dataset/annotation URLs are blocked')
        if Path(path).suffix in BLOCKED_EXTENSIONS:
            raise ResearchBlocked('Data, media, weights and archives cannot be downloaded by the probe')
        return urlunsplit((parsed.scheme, parsed.netloc, parsed.path or '/', parsed.query, ''))

    def public_address(self, url):
        # Recheck every redirect destination before making a request.
        addresses = socket.getaddrinfo(urlsplit(url).hostname, 443, type=socket.SOCK_STREAM)
        if not addresses or any(not ipaddress.ip_address(x[4][0]).is_global for x in addresses):
            raise ResearchBlocked('Research URLs must resolve to public addresses')

    def content(self, text, title=''):
        self.check_text(title, dataset_title=True)
        # Model papers legitimately discuss ground truth and training datasets.
        self.check_text(text, documentation=True)
        if re.search(r'(?im)^\s*(?:task_categories|dataset_info|dataset_size|annotations_files)\s*:', text):
            raise ResearchBlocked('Dataset card content is blocked')


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def fetch_public(policy, url, *, headers=None, max_bytes=MAX_BYTES, repository_code=False):
    """Bounded GET; never send ambient API credentials to public pages."""
    original_host = urlsplit(url).hostname
    redirects = []
    opener = build_opener(NoRedirect())
    for _ in range(6):
        url = policy.url(url, repository_code=repository_code)
        policy.public_address(url)
        request_headers = {'User-Agent': 'visual-reasoning-model-research/1',
                           'Accept': 'text/html, text/plain, application/pdf;q=0.9, */*;q=0.1',
                           'Accept-Encoding': 'identity'}
        if urlsplit(url).hostname == original_host:
            request_headers.update(headers or {})
        try:
            with opener.open(Request(url, headers=request_headers), timeout=25) as response:
                if int(response.headers.get('Content-Length', '0') or 0) > max_bytes:
                    raise ValueError('Research document exceeds byte limit')
                raw = response.read(max_bytes+1)
                if len(raw) > max_bytes:
                    raise ValueError('Research document exceeds byte limit')
                return raw, response.headers.get_content_type(), url, redirects
        except HTTPError as exc:
            if exc.code not in {301, 302, 303, 307, 308}:
                raise
            target = exc.headers.get('Location')
            if not target:
                raise ValueError('Redirect has no destination') from exc
            redirects.append(url)
            url = policy.url(urljoin(url, target))
    raise ValueError('Too many research page redirects')


class PageText(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []; self.links = []; self.title = []; self.heading = []
        self.hidden = 0; self.in_title = False; self.in_h1 = False; self.h1_done = False

    def handle_starttag(self, tag, attrs):
        if tag in {'script', 'style', 'noscript', 'svg'}:
            self.hidden += 1
        if tag == 'title': self.in_title = True
        if tag == 'h1' and not self.h1_done: self.in_h1 = True
        if tag == 'a':
            href = dict(attrs).get('href')
            if href: self.links.append(href)
        if tag in {'p', 'div', 'br', 'li', 'tr', 'h1', 'h2', 'h3', 'pre'}: self.parts.append('\n')
        if tag in {'td', 'th'}: self.parts.append(' | ')

    def handle_endtag(self, tag):
        if tag in {'script', 'style', 'noscript', 'svg'}: self.hidden = max(0, self.hidden-1)
        if tag == 'title': self.in_title = False
        if tag == 'h1' and self.in_h1: self.in_h1 = False; self.h1_done = True
        if tag in {'title', 'h1', 'h2', 'h3', 'p', 'div', 'li', 'tr', 'pre'}: self.parts.append('\n')

    def handle_data(self, data):
        if self.hidden: return
        self.parts.append(data)
        if self.in_title: self.title.append(data)
        if self.in_h1: self.heading.append(data)


def extract_document(raw, content_type, url):
    if content_type == 'application/pdf' or raw.startswith(b'%PDF'):
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(raw))
        if len(reader.pages) > 60:
            raise ValueError('Paper exceeds the 60-page reading limit')
        text = '\n'.join(page.extract_text() or '' for page in reader.pages)
        title = str((reader.metadata or {}).get('/Title') or '')
        return text, title, re.findall(r'https://[^\s<>"\[\]]+', text)
    if content_type not in {'text/html', 'application/xhtml+xml', 'text/plain', 'text/markdown', 'text/x-rst'}:
        raise ResearchBlocked('Only documentation text/HTML and paper PDFs may be read')
    if b'\0' in raw:
        raise ResearchBlocked('Binary artifacts are blocked')
    text = raw.decode('utf-8', errors='replace')
    if content_type in {'text/html', 'application/xhtml+xml'}:
        page = PageText(); page.feed(text)
        return '\n'.join(line.strip() for line in ''.join(page.parts).splitlines() if line.strip()), ''.join(page.title or page.heading), [urljoin(url, x) for x in page.links]
    heading = re.search(r'(?m)^#\s+(.+)$', text)
    return text, heading.group(1) if heading else '', re.findall(r'https://[^\s<>"\[\]()]+', text)


def search_error(exc):
    """Useful bounded diagnostics without echoing URLs, tokens or excluded content."""
    message = str(exc).casefold()
    if 'no results found' in message:
        code, detail = 'no_results', 'The backend returned no usable parsed/ranked results.'
    elif 'timed out' in message or 'timeout' in message:
        code, detail = 'timeout', 'The search backend timed out.'
    elif '429' in message or 'rate limit' in message or 'ratelimit' in message:
        code, detail = 'rate_limited', 'The backend reported rate limiting.'
    elif 'captcha' in message or 'challenge' in message:
        code, detail = 'challenge', 'The backend reported a bot challenge.'
    elif '403' in message or 'forbidden' in message:
        code, detail = 'access_denied', 'The backend denied access.'
    else:
        code, detail = 'backend_error', 'Search backend failed; raw exception text withheld.'
    return {'code': code, 'message': detail}


# Scraped Brave/Google result pages are blocked from cluster hosts (always 429/403).
# Yahoo (Bing-powered) and DuckDuckGo work intermittently when paced; arXiv and
# Semantic Scholar are official free APIs.
# Keyless Semantic Scholar is a shared pool that answers 429 from this cluster, so it
# is a default only with a (free) SEMANTIC_SCHOLAR_API_KEY.
def default_backends():
    return 'yahoo,duckduckgo,arxiv' + (',semantic_scholar' if os.environ.get('SEMANTIC_SCHOLAR_API_KEY') else '')
API_BACKENDS = ('arxiv', 'semantic_scholar')
# Minimum seconds between requests per backend, shared by all research processes on a host.
MIN_INTERVAL = {'yahoo': 2.5, 'duckduckgo': 2.5, 'brave': 2.5, 'google': 2.5, 'arxiv': 3.0,
                'semantic_scholar': 3.5}
# Seconds before retrying a bot challenge or rate limit. Longer retries rarely succeeded
# under load and stalled research, so retry once.
RETRY_BACKOFF = (4.0,)
STOPWORDS = {'a', 'an', 'and', 'for', 'in', 'of', 'on', 'or', 'the', 'to', 'with', 'from', 'by', 'using', 'model', 'models'}


def throttle(backend):
    """Serialize requests to one backend across processes: one per MIN_INTERVAL seconds."""
    interval = MIN_INTERVAL.get(backend, 0)
    if interval <= 0:
        return
    root = Path(os.environ.get('VR_PROBE_SEARCH_STATE', Path(tempfile.gettempdir()) / f'vr-search-{os.getuid()}'))
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    with open(root / f'{backend}.last', 'a+') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)  # Held while waiting, so callers queue in order.
        handle.seek(0)
        try:
            last = float(handle.read().strip() or 0)
        except ValueError:
            last = 0.0
        wait = last + interval - time.time()
        if wait > 0:
            time.sleep(wait)
        handle.seek(0); handle.truncate(); handle.write(str(time.time())); handle.flush()


def api_json_or_xml(url, statuses, headers=None):
    request = Request(url, headers={'User-Agent': 'visual-reasoning-model-research/1 (academic research)',
                                    **(headers or {})})
    try:
        with urlopen(request, timeout=20) as response:
            statuses.append(int(response.status))
            return response.read(MAX_BYTES)
    except HTTPError as exc:
        statuses.append(int(exc.code))
        raise RuntimeError(f'HTTP {exc.code}') from None


def arxiv_search(query, limit, statuses):
    words = [w for w in re.findall(r'[A-Za-z0-9][A-Za-z0-9.+-]*', query) if w.casefold() not in STOPWORDS]
    entries = []
    # All significant words first; arXiv's AND search is strict, so relax to fewer words.
    for count in dict.fromkeys((min(len(words), 6), min(len(words), 3))):
        if not count:
            break
        search = ' AND '.join('all:' + w for w in words[:count])
        throttle('arxiv')
        body = api_json_or_xml('https://export.arxiv.org/api/query?' + urlencode(
            dict(search_query=search, start=0, max_results=limit, sortBy='relevance')), statuses)
        ns = {'a': 'http://www.w3.org/2005/Atom'}
        entries = ElementTree.fromstring(body).findall('a:entry', ns)
        if entries:
            break
    rows = []
    for entry in entries:
        text = lambda tag: ' '.join((entry.findtext('a:' + tag, '', ns) or '').split())
        link = text('id').replace('http://', 'https://')
        rows.append(dict(title=text('title'), href=link,
                         body=(text('published')[:4] + ' arXiv: ' + text('summary'))[:500]))
    return rows


def semantic_scholar_search(query, limit, statuses):
    url = 'https://api.semanticscholar.org/graph/v1/paper/search?' + urlencode(
        dict(query=query, limit=limit, fields='title,abstract,year,url,externalIds'))
    key = os.environ.get('SEMANTIC_SCHOLAR_API_KEY')  # Sent as a header; never recorded.
    for attempt, delay in enumerate((0.0, RETRY_BACKOFF[-1])):
        time.sleep(delay)
        throttle('semantic_scholar')
        try:
            value = json.loads(api_json_or_xml(url, statuses, {'x-api-key': key} if key else None))
            break
        except RuntimeError:
            if statuses[-1:] != [429] or attempt == 1:  # One retry, after a rate limit only.
                raise
    rows = []
    for paper in value.get('data') or []:
        arxiv = (paper.get('externalIds') or {}).get('ArXiv')
        href = f'https://arxiv.org/abs/{quote(arxiv)}' if arxiv else paper.get('url')
        if href:
            rows.append(dict(title=paper.get('title') or '', href=href,
                             body=(f"{paper.get('year') or ''} Semantic Scholar: {paper.get('abstract') or ''}")[:500]))
    return rows


def search_backend(query, limit):
    from ddgs import DDGS
    from ddgs.engines import ENGINES
    requested = list(dict.fromkeys(x.strip() for x in
        os.environ.get('VR_PROBE_SEARCH_BACKENDS', default_backends()).split(',') if x.strip()))
    available = ENGINES.get('text', {})
    names = [name for name in requested if name in available or name in API_BACKENDS]
    diagnostics = [{'backend': name if re.fullmatch(r'[a-z_]{1,32}', name) else 'invalid',
                    'status': 'unavailable', 'code': 'disabled_or_unknown',
                    'message': 'Not enabled in the installed DDGS engine registry.'}
                   for name in requested if name not in names]

    def failure(name, statuses, exc, attempts):
        error = search_error(exc)
        if 429 in statuses:
            error = search_error(RuntimeError('HTTP 429'))
        elif 403 in statuses:
            error = search_error(RuntimeError('HTTP 403'))
        elif 202 in statuses and name in available:
            error = search_error(RuntimeError('bot challenge'))  # DuckDuckGo's anti-bot reply.
        elif any(code >= 400 for code in statuses):
            error = {'code': 'http_error', 'message': 'The search engine returned an HTTP error.'}
        return [], {'backend': name, 'status': 'failed', 'http_statuses': statuses, 'attempts': attempts, **error}

    def run_api(name):
        statuses = []
        try:
            search = arxiv_search if name == 'arxiv' else semantic_scholar_search
            rows = search(query, min(10, limit * 2), statuses)
            return rows, {'backend': name, 'status': 'complete' if rows else 'empty',
                          'result_count': len(rows), 'http_statuses': statuses, 'attempts': 1}
        except Exception as exc:
            return failure(name, statuses, exc, 1)

    def run(name):
        if name in API_BACKENDS:
            return run_api(name)
        statuses = []
        for attempt in range(len(RETRY_BACKOFF) + 1):
            attempt_statuses = []
            try:
                throttle(name)
                # Explicit per-engine calls prevent hidden fallback and expose partial failure.
                client = DDGS(timeout=15)
                # DDGS 9.16 drops non-200 responses in BaseSearchEngine.request and
                # later reports "No results found". Observe codes, never raw bodies/URLs.
                for engine in client._get_engines('text', name):
                    # Wrap the original once, even if an engine object is reused on retry.
                    http = engine.http_client
                    request = getattr(http, '__dict__', {}).get('_vr_original_request') or http.request
                    http._vr_original_request = request

                    def observed(*args, _request=request, **kwargs):
                        response = _request(*args, **kwargs)
                        attempt_statuses.append(int(response.status_code))
                        return response

                    engine.http_client.request = observed
                rows = client.text(query, max_results=min(20, limit*2), backend=name)
                statuses += attempt_statuses
                return rows, {'backend': name, 'status': 'complete' if rows else 'empty',
                              'result_count': len(rows), 'http_statuses': statuses, 'attempts': attempt + 1}
            except Exception as exc:
                statuses += attempt_statuses
                # Retry only throttling: a bot challenge (202) or rate limit (429).
                if attempt < len(RETRY_BACKOFF) and {202, 429} & set(attempt_statuses):
                    time.sleep(RETRY_BACKOFF[attempt])
                    continue
                return failure(name, statuses, exc, attempt + 1)

    results = []
    if names:
        with ThreadPoolExecutor(max_workers=min(3, len(names))) as pool:
            batches = list(pool.map(run, names))
        diagnostics.extend(diagnostic for _, diagnostic in batches)
        # Interleave engines so one backend cannot monopolize the result limit.
        for i in range(max((len(rows) for rows, _ in batches), default=0)):
            for rows, _ in batches:
                if i < len(rows):
                    results.append(rows[i])
    return {'results': results, 'backend_diagnostics': diagnostics}


def register_web_tools(server, research):
    @server.tool()
    def web_search(query: str, capability: str, limit: int = 6) -> dict:
        """General web search for specialist models, methods and published performance.
        Search capabilities/domain/model names, never evaluation questions, datasets,
        video identifiers, annotations or answers. VSTAT is blocked. Search snippets
        are leads: read primary documents before citing claims.
        """
        return research.web_search(query, capability, limit)

    @server.tool()
    def web_read(url: str, repository_id: str | None = None) -> dict:
        """Read public documentation/papers with dataset/VSTAT and redirect exclusions.
        For quality citations supply a repository_id whose already-read pinned document
        links to this exact URL. Otherwise read for discovery with no repository_id.
        No model weights, media, archives or data downloads.
        Returns the first bounded excerpt and document_id. Use document_search/read
        for the remaining text and tables, and document_links to find paper links.
        """
        return research.web_read(url, repository_id)

    @server.tool()
    def document_read(document_id: str, offset: int = 0, length: int = 4000) -> dict:
        """Read a bounded excerpt of an already saved document using character offsets.
        Follow next_offset to read more without refetching. Keep table rows together
        with their column headings and caption when interpreting numeric results.
        """
        return research.document_read(document_id, offset, length)

    @server.tool()
    def document_search(document_id: str, query: str, offset: int = 0, limit: int = 6) -> dict:
        """Search ALL saved text for a literal phrase, allowing case/whitespace differences.
        Find table labels, metric/model names or sections, then read surrounding text
        with document_read. Follow next_offset for further matches. No network call.
        """
        return research.document_search(document_id, query, offset, limit)

    @server.tool()
    def document_links(document_id: str, offset: int = 0, limit: int = 10) -> dict:
        """List a bounded page of allowed links from saved documentation; follow next_offset.
        Use to reach a linked paper's full text/PDF from its abstract or repository.
        """
        return research.document_links(document_id, offset, limit)

    @server.tool()
    def model_repository_open(url: str, capability: str) -> dict:
        """Pin a GitHub/Hugging Face model repository discovered through web research.
        Then read its README/source with model_repository_read for verified citations.
        """
        return research.open_repository(url, capability)
