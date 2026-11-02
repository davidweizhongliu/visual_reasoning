"""Stream documented HTTPS artifacts, including public Google Drive files.

Uses the probe's dataset/VSTAT and public-address checks on every redirect.
Weight extensions are enabled only here; the research-only probe stays unchanged.
"""
from contextlib import contextmanager
from html.parser import HTMLParser
from http.cookiejar import CookieJar
from pathlib import PurePosixPath
import re
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlencode, urljoin, urlsplit, urlunsplit
from urllib.request import HTTPCookieProcessor, Request, build_opener

import bootstrap  # noqa: F401
from web_research import ResearchPolicy, NoRedirect

ARTIFACT_SUFFIXES = {'.pt', '.pth', '.ckpt', '.safetensors', '.onnx', '.bin', '.h5', '.hdf5',
                     '.pkl', '.pickle', '.msgpack', '.tflite', '.pb', '.params', '.weights',
                     '.tar', '.gz', '.zip', '.npz', '.npy', '.json', '.yaml', '.yml', '.txt',
                     '.model', '.vocab'}


class ArtifactPolicy(ResearchPolicy):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Hosts that serve a documented artifact only over plain HTTP (registered per cited URL);
        # the file's SHA-256 is recorded on download either way.
        self.plain_http_hosts = set()

    def allow_plain_http(self, url):
        self.plain_http_hosts.add(urlsplit(url).hostname)

    def url(self, url):
        parsed = urlsplit(url)
        suffix = PurePosixPath(parsed.path.lower()).suffix
        # Retain all identity/host/path checks while enabling documented weights.
        checked = urlunsplit(parsed._replace(path=parsed.path + '.artifact')) if suffix in ARTIFACT_SUFFIXES else url
        if parsed.scheme == 'http' and parsed.hostname in self.plain_http_hosts:
            checked = 'https' + checked[len('http'):]  # every other check still applies
        super().url(checked)
        return urlunsplit(parsed._replace(fragment=''))


def drive_id(url):
    parsed = urlsplit(url)
    if parsed.hostname not in {'drive.google.com', 'drive.usercontent.google.com'}:
        return None
    match = re.search(r'/file/d/([A-Za-z0-9_-]+)', parsed.path)
    value = match.group(1) if match else parse_qs(parsed.query).get('id', [None])[0]
    if value and re.fullmatch(r'[A-Za-z0-9_-]{10,200}', value):
        return value
    raise ValueError('Use a documented Google Drive FILE link, not a folder or login page')


class Confirmation(HTMLParser):
    def __init__(self):
        super().__init__(); self.action = None; self.fields = {}; self.active = False

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == 'form' and attrs.get('id') == 'download-form':
            self.active = True; self.action = attrs.get('action')
        elif self.active and tag == 'input' and attrs.get('name'):
            self.fields[attrs['name']] = attrs.get('value', '')

    def handle_endtag(self, tag):
        if tag == 'form':
            self.active = False


class Transport:
    def __init__(self, workspace, timeout=120):
        self.policy = ArtifactPolicy(workspace)
        self.timeout = timeout

    @contextmanager
    def open(self, source_url):
        self.policy.url(source_url)
        file_id = drive_id(source_url)
        url = ('https://drive.google.com/uc?' + urlencode({'export': 'download', 'id': file_id})
               if file_id else source_url)
        opener = build_opener(NoRedirect(), HTTPCookieProcessor(CookieJar()))
        response = None
        for _ in range(10):
            url = self.policy.url(url)
            self.policy.public_address(url)
            headers = {'User-Agent': 'visual-reasoning-model-download/1', 'Accept-Encoding': 'identity'}
            host = urlsplit(url).hostname
            # Credentials never accompany cross-host CDN redirects.
            if host == 'huggingface.co':
                from huggingface_hub import get_token
                token = get_token()
                if token:
                    headers['Authorization'] = 'Bearer ' + token
            try:
                response = opener.open(Request(url, headers=headers), timeout=self.timeout)
            except HTTPError as exc:
                if exc.code not in {301, 302, 303, 307, 308}:
                    code = exc.code; exc.close()
                    raise ValueError(f'Artifact server returned HTTP {code}; check documented access/license requirements') from None
                target = exc.headers.get('Location'); exc.close()
                if not target:
                    raise ValueError('Artifact redirect has no destination')
                url = urljoin(url, target)
                continue
            content_type = response.headers.get_content_type()
            if content_type in {'text/html', 'application/xhtml+xml'}:
                try:
                    raw = response.read(1_000_001)
                finally:
                    response.close(); response = None
                if not file_id or len(raw) > 1_000_000:
                    raise ValueError('Artifact link returned a web/login page instead of weights')
                page = Confirmation(); page.feed(raw.decode('utf-8', errors='replace'))
                action = urljoin(url, page.action or '')
                if (urlsplit(action).hostname not in {'drive.google.com', 'drive.usercontent.google.com'}
                        or page.fields.get('id') != file_id or not page.action):
                    raise ValueError('Google Drive file is not publicly downloadable (or quota/confirmation unavailable)')
                url = action + '?' + urlencode(page.fields)
                continue
            if response.headers.get('Content-Encoding', 'identity') not in {'identity', ''}:
                response.close()
                raise ValueError('Compressed HTTP transfer is not supported for byte accounting')
            value = response.headers.get('Content-Length')
            try:
                declared = int(value) if value is not None else None
            except ValueError:
                response.close(); raise ValueError('Invalid content length') from None
            if declared is not None and declared < 0:
                response.close(); raise ValueError('Invalid content length')
            try:
                yield response, declared, dict(host=host, content_type=content_type,
                                               etag=response.headers.get('ETag'))
            finally:
                response.close()
            return
        if response is not None:
            response.close()
        raise ValueError('Too many artifact redirects or Drive confirmations')
