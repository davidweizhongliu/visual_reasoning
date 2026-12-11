"""Mint a Google OAuth access token from the Vertex service-account key (2026-12-05, Argon via Vertex AI).
No google-auth needed: RS256 JWT signed with `cryptography`, exchanged at oauth2.googleapis.com. Token lasts 1 h.
Usage as a module: token() -> str (cached, refreshed 5 min before expiry). Never prints the key or the token."""
import base64, json, os, threading, time, urllib.parse, urllib.request
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding

KEY_FILE = os.environ.get('VERTEX_SA_FILE', os.path.expanduser('~/.secrets/vertex-sa.json'))
_sa = json.load(open(KEY_FILE))
PROJECT = _sa['project_id']
_lock, _cache = threading.Lock(), {'tok': None, 'exp': 0}


def _b64(b):
    return base64.urlsafe_b64encode(b).rstrip(b'=').decode()


def token():
    with _lock:
        if _cache['tok'] and time.time() < _cache['exp'] - 300:
            return _cache['tok']
        now = int(time.time())
        head = _b64(json.dumps({'alg': 'RS256', 'typ': 'JWT'}).encode())
        claim = _b64(json.dumps({'iss': _sa['client_email'], 'scope': 'https://www.googleapis.com/auth/cloud-platform',
                                 'aud': 'https://oauth2.googleapis.com/token', 'iat': now, 'exp': now + 3600}).encode())
        key = serialization.load_pem_private_key(_sa['private_key'].encode(), password=None)
        sig = _b64(key.sign(f'{head}.{claim}'.encode(), padding.PKCS1v15(), hashes.SHA256()))
        body = urllib.parse.urlencode({'grant_type': 'urn:ietf:params:oauth:grant-type:jwt-bearer',
                                       'assertion': f'{head}.{claim}.{sig}'}).encode()
        r = json.load(urllib.request.urlopen('https://oauth2.googleapis.com/token', body, timeout=60))
        _cache.update(tok=r['access_token'], exp=now + int(r.get('expires_in', 3600)))
        return _cache['tok']
