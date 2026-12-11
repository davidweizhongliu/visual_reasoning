"""Local Gemini-API -> Vertex AI relay (2026-12-05, Argon overlay finish via Vertex; Kaggle key expired, OpenRouter has an
8 MB request cap, the Gemini API key cannot use Argon).

The Gemini CLI and the overview screening speak the Gemini API (x-goog-api-key, /v1beta/models/M:method). This relay
listens on 127.0.0.1 only, drops whatever key the client sends, adds a Vertex OAuth token minted from the service-account
key (_vertex_token.py; the key file never enters an agent's environment) and forwards to
  https://aiplatform.googleapis.com/v1beta1/projects/P/locations/global/publishers/google/models/M:method
Bodies pass through unchanged; responses (incl. SSE streams) are copied through chunk by chunk.
Transport only: 429/500/503 before any response byte is sent are retried with backoff (an API failure is not the
model's answer). Every request is logged with its size, status and time (_vertex_relay.log), no content.
Usage: python3 _vertex_relay.py PORT"""
import http.client, json, os, random, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _vertex_token as vt

HOST = 'aiplatform.googleapis.com'
PREFIX = f'/v1beta1/projects/{vt.PROJECT}/locations/global/publishers/google/models/'
LOG = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '_vertex_relay.log'), 'a', buffering=1)
_log_lock = threading.Lock()


def log(**kw):
    with _log_lock:
        LOG.write(json.dumps({'t': time.strftime('%H:%M:%S', time.gmtime()), 'p': vt.PROJECT[:16], **kw}) + '\n')   # 2026-12-06: project tag (two relays share this log)


class Aimd:
    """AIMD limit on requests in flight to Vertex (2026-12-06, user: "AIMD type of gradual load"; on only with VERTEX_AIMD=1).
    Agents beyond the limit wait here instead of hitting Google. Each success raises the limit by 1/limit (about +1 per
    full round); a 429/403/503/timeout halves it, at most once per COOL seconds (one burst of 429s = one cut). A request
    holds its slot until its response has been fully streamed; it gives the slot back while it sleeps before a retry."""
    def __init__(s, start, lo, hi, cool):
        s.w, s.lo, s.hi, s.cool, s.n, s.cut = float(start), lo, hi, cool, 0, 0.0
        s.cv = threading.Condition()

    def acquire(s):
        t = time.time()
        with s.cv:
            while s.n >= int(s.w):
                s.cv.wait(5)
            s.n += 1
        return time.time() - t

    def release(s):
        with s.cv:
            s.n -= 1
            s.cv.notify_all()

    def ok(s):
        with s.cv:
            s.w = min(s.hi, s.w + 1.0 / s.w)
            s.cv.notify_all()

    def bad(s):
        # 2026-12-07 (user: "this is still pretty minimal errors"; v1 halved on every isolated 429/503 and fell to 5 with
        # ~4% errors): cut only when >= MIN_ERR errors fell in the last ERR_WIN s, by FACTOR, at most once per COOL s.
        # The tunables are re-read from _vertex_relay_aimd_<port>.json (if present) so they can change without a restart.
        now = time.time()
        with s.cv:
            s.errs = [t for t in getattr(s, 'errs', []) if now - t < s.p('err_win', 60)] + [now]
            if len(s.errs) >= s.p('min_err', 3) and now - s.cut >= s.p('cool', 90):
                s.w, s.cut, s.errs = max(s.lo, s.w * s.p('factor', 0.7)), now, []

    def p(s, k, default):
        if time.time() - getattr(s, '_rt', 0) > 30:
            s._rt = time.time()
            try:
                s._ctl = json.load(open(CTL))
                s.hi = float(s._ctl.get('max', s.hi))
            except (OSError, ValueError):
                s._ctl = {}
        return float(getattr(s, '_ctl', {}).get(k, default))


CTL = os.path.join(os.path.dirname(os.path.abspath(__file__)), f'_vertex_relay_aimd_{sys.argv[1] if len(sys.argv) > 1 else "x"}.json')
A = (Aimd(float(os.environ.get('VERTEX_AIMD_START', '4')), 2, float(os.environ.get('VERTEX_AIMD_MAX', '40')),
          float(os.environ.get('VERTEX_AIMD_COOL', '30'))) if os.environ.get('VERTEX_AIMD') == '1' else None)


SCREEN_OFF = os.environ.get('VERTEX_SCREEN_OFF') == '1'
SCREEN_TEXT = 'Describe this image in one short sentence.'


def _is_screen(body):
    """True for exactly native.py's overview image check: one user turn = that text + one image, maxOutputTokens 16."""
    try:
        req = json.loads(body)
        cs = req.get('contents') or []
        ps = (cs[0].get('parts') or []) if len(cs) == 1 else []
        return (len(ps) == 2 and ps[0].get('text') == SCREEN_TEXT and 'inlineData' in ps[1]
                and (req.get('generationConfig') or {}).get('maxOutputTokens') == 16 and not req.get('tools'))
    except Exception:
        return False


class H(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, *a):
        pass

    def _relay(self, method):
        t0 = time.time()
        path, _, query = self.path.partition('?')
        q = '&'.join(p for p in query.split('&') if p and not p.startswith('key='))
        for pre in ('/v1beta/models/', '/v1/models/', '/v1beta1/models/'):
            if path.startswith(pre):
                path = PREFIX + path[len(pre):]
                break
        else:
            self.send_error(404, 'relay: only /v1beta/models/... is forwarded')
            return
        n = int(self.headers.get('content-length') or 0)
        body = self.rfile.read(n) if n else None
        model = path.rsplit('/', 1)[-1]
        if SCREEN_OFF and method == 'POST' and model.endswith(':generateContent') and _is_screen(body):
            # Overview image check OFF (the user, 2026-12-06 ~05:15): native.py's gemini_screen_overview asks only
            # whether Google's input filter blocks an image (reply discarded). Answer "not blocked" here without calling
            # Vertex, so the image enters the session as it is. Agent sessions are never touched by this.
            out = b'{"candidates":[{"content":{"role":"model","parts":[{"text":"(check off)"}]},"finishReason":"STOP"}]}'
            self.send_response(200)
            self.send_header('content-type', 'application/json')
            self.send_header('content-length', str(len(out)))
            self.end_headers()
            self.wfile.write(out)
            log(model=model, bytes=n, screen='off')
            return
        roles = None
        if body and method == 'POST':
            # Format fix only (2026-12-05 13:50): the Gemini API treats a content without "role" as the user's; Vertex
            # does not ("Requests ending with a model turn are not supported" after image tool results). Fill in
            # role "user" where it is missing; nothing else in the request changes.
            try:
                req = json.loads(body)
                cs = req.get('contents')
                if isinstance(cs, list):
                    fixed = 0
                    for c in cs:
                        if isinstance(c, dict) and not c.get('role'):
                            c['role'] = 'user'; fixed += 1
                    # Format fix (2026-12-05, revised 18:05): after read_file on images the Gemini CLI sends user messages
                    # whose parts are functionResponse parts each FOLLOWED by its image (inlineData) part, e.g.
                    # [FR1, IMG1, FR2, IMG2] for parallel calls. The Gemini API accepts that; Vertex answers 400
                    # "Requests ending with a model turn are not supported" (reproduced directly on Vertex, 1 and 3 calls).
                    # Fix: move each image into the functionResponse it follows (functionResponse.parts), keeping every
                    # image with its own tool result, in order (tested on Vertex: accepted, the model sees all images).
                    # Nothing is added or removed. (The 14:05 version split the message at the first image and failed on
                    # parallel calls: Argon smoke 15:23.)
                    out = []
                    for c in cs:
                        ps = c.get('parts') if isinstance(c, dict) else None
                        if isinstance(ps, list) and c.get('role') == 'user' and any('functionResponse' in p for p in ps):
                            nps, last_fr, moved = [], None, 0
                            for p in ps:
                                if 'functionResponse' in p:
                                    p = {**p, 'functionResponse': dict(p['functionResponse'])}
                                    nps.append(p); last_fr = p['functionResponse']
                                elif last_fr is not None and ('inlineData' in p or 'fileData' in p):
                                    last_fr.setdefault('parts', []).append(p); moved += 1
                                else:
                                    nps.append(p)
                            if moved:
                                c = {**c, 'parts': nps}; fixed += 1
                        out.append(c)
                    req['contents'] = cs = out
                    roles = [c.get('role') if isinstance(c, dict) else '?' for c in cs][-6:]
                    if fixed:
                        body = json.dumps(req).encode()
                        log(model=model, roles_filled=fixed)
            except Exception as e:
                log(model=model, parse_err=repr(e)[:120])
        waited = 0.0
        for attempt in range(10):
            if A:
                waited += A.acquire()
            conn = http.client.HTTPSConnection(HOST, timeout=3600)
            try:
                conn.request(method, path + ('?' + q if q else ''), body,
                             {'Authorization': 'Bearer ' + vt.token(), 'content-type': 'application/json'})
                r = conn.getresponse()
            except Exception as e:
                conn.close()
                if A:
                    A.bad(); A.release()
                log(model=model, bytes=n, err=repr(e)[:200], attempt=attempt, **({'w': round(A.w, 1)} if A else {}))
                time.sleep(min(120, 2 ** attempt) * random.uniform(0.5, 1.5))   # 2026-12-06: longer, jittered (the old project was throttled after hours of synchronized 429 retries)
                continue
            if (r.status in (429, 500, 503) or (A and r.status == 403)) and attempt < 9:
                raw = r.read()
                detail = raw[:300].decode('utf-8', 'replace')
                conn.close()
                # 403 is retried only with AIMD on and only for the transient billing check of a just-upgraded account
                # ("Access requires an eligible paid billing account", seen intermittently on glass-flux 2026-12-06);
                # any other 403 goes back to the client unchanged.
                if r.status == 403 and 'billing account' not in detail:
                    A.release()
                    self.send_response(403)
                    self.send_header('content-type', 'application/json')
                    self.send_header('content-length', str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    log(model=model, bytes=n, status=403, detail=detail)
                    return
                if A:
                    A.bad(); A.release()
                log(model=model, bytes=n, status=r.status, retry=attempt, detail=detail, **({'w': round(A.w, 1)} if A else {}))
                time.sleep(min(120, 2 ** attempt) * random.uniform(0.5, 1.5))   # 2026-12-06: longer, jittered (the old project was throttled after hours of synchronized 429 retries)
                continue
            if A and r.status < 400:
                A.ok()
            break
        else:
            self.send_error(502, 'relay: upstream unreachable')
            return
        try:
            self._send(r, conn, model, n, t0, roles, body, waited)
        finally:
            if A:
                A.release()

    def _send(self, r, conn, model, n, t0, roles, body, waited):
        self.send_response(r.status)
        for k, v in r.getheaders():
            if k.lower() in ('content-type',):
                self.send_header(k, v)
        self.send_header('transfer-encoding', 'chunked')
        self.end_headers()
        out = 0
        try:
            while True:
                chunk = r.read1(65536)
                if not chunk:
                    break
                out += len(chunk)
                self.wfile.write(b'%x\r\n%s\r\n' % (len(chunk), chunk))
                self.wfile.flush()
            self.wfile.write(b'0\r\n\r\n')
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            conn.close()
        log(model=model, bytes=n, status=r.status, out=out, s=round(time.time() - t0, 1),
            **({} if r.status == 200 else {'last_roles': roles}),
            **({'w': round(A.w, 1), 'inflight': A.n, 'wait': round(waited, 1)} if A else {}))
        if r.status == 400 and body:     # debugging: the request's shape (keys, roles, part types), no data
            def shape(x):
                if isinstance(x, dict):
                    return {k: (f'<{len(v)} chars>' if k == 'data' and isinstance(v, str) else
                                (v[:80] if isinstance(v, str) else shape(v))) for k, v in x.items()}
                if isinstance(x, list):
                    return [shape(v) for v in x]
                return x
            try:
                req = json.loads(body)
                open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '_vertex_relay_400.json'), 'w').write(
                    json.dumps({'contents_tail': shape(req.get('contents', [])[-3:]),
                                'other_keys': [k for k in req if k != 'contents']}, indent=1))
            except Exception:
                pass

    def do_POST(self):
        self._relay('POST')

    def do_GET(self):
        self._relay('GET')


if __name__ == '__main__':
    port = int(sys.argv[1])
    vt.token()
    log(start=port, project=vt.PROJECT)
    print(f'vertex relay on 127.0.0.1:{port}', flush=True)
    ThreadingHTTPServer(('127.0.0.1', port), H).serve_forever()
