"""Public model research with query, URL, redirect and content dataset exclusions."""
import html
from html.parser import HTMLParser
import io
import ipaddress
import json
import os
from pathlib import Path
import re
import socket
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from urllib.error import HTTPError
from urllib.parse import unquote, urljoin, urlsplit, urlunsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

RESEARCH_POLICY_VERSION = 1
MAX_BYTES = 4_000_000
MAX_TEXT = 160_000
FORBIDDEN = re.compile(r'(?<![a-z0-9])(?:fable(?:_test_data)?|vstat[a-z_]*|answer[-_ ]?keys?|'
                       r'ground[-_ ]?truth|qa[-_ ]?annotations?)(?![a-z0-9])', re.I)
DATASET = re.compile(r'(?<![a-z0-9])(?:datasets?|annotations?|labels|answer[-_ ]?keys?|'
                     r'ground[-_ ]?truth|test[-_ ]?data|qa[-_ ]?pairs)(?![a-z0-9])', re.I)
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

    def query(self, query):
        if not isinstance(query, str) or not 3 <= len(query.strip()) <= 400:
            raise ValueError('Use a model-research query of 3..400 characters')
        self.check_text(query, dataset_title=True)
        # Validate URLs supplied as search operands as well as normal prose.
        for url in re.findall(r'https?://\S+', query):
            self.url(url)
        return query.strip()

    def url(self, url):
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
        if DATASET.search(path) or DATASET.search(normalized(parsed.query)):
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


def fetch_public(policy, url, *, headers=None, max_bytes=MAX_BYTES):
    """Bounded GET; never send ambient API credentials to public pages."""
    original_host = urlsplit(url).hostname
    redirects = []
    opener = build_opener(NoRedirect())
    for _ in range(6):
        url = policy.url(url)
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


def search_backend(query, limit):
    from ddgs import DDGS
    from ddgs.engines import ENGINES
    requested = list(dict.fromkeys(x.strip() for x in
        os.environ.get('VR_PROBE_SEARCH_BACKENDS', 'brave,duckduckgo,google').split(',') if x.strip()))
    available = ENGINES.get('text', {})
    names = [name for name in requested if name in available]
    diagnostics = [{'backend': name if re.fullmatch(r'[a-z_]{1,32}', name) else 'invalid',
                    'status': 'unavailable', 'code': 'disabled_or_unknown',
                    'message': 'Not enabled in the installed DDGS engine registry.'}
                   for name in requested if name not in available]

    def run(name):
        statuses = []
        try:
            # Explicit per-engine calls prevent hidden fallback and expose partial failure.
            client = DDGS(timeout=15)
            # DDGS 9.16 drops non-200 responses in BaseSearchEngine.request and
            # later reports "No results found". Observe codes, never raw bodies/URLs.
            for engine in client._get_engines('text', name):
                request = engine.http_client.request

                def observed(*args, _request=request, **kwargs):
                    response = _request(*args, **kwargs)
                    statuses.append(int(response.status_code))
                    return response

                engine.http_client.request = observed
            rows = client.text(query, max_results=min(20, limit*2), backend=name)
            return rows, {'backend': name, 'status': 'complete' if rows else 'empty',
                          'result_count': len(rows), 'http_statuses': statuses}
        except Exception as exc:
            error = search_error(exc)
            if 429 in statuses:
                error = search_error(RuntimeError('HTTP 429'))
            elif 403 in statuses:
                error = search_error(RuntimeError('HTTP 403'))
            elif any(code >= 400 for code in statuses):
                error = {'code': 'http_error', 'message': 'The search engine returned an HTTP error.'}
            return [], {'backend': name, 'status': 'failed', 'http_statuses': statuses, **error}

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
