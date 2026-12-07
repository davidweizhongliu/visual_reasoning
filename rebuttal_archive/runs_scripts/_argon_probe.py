#!/usr/bin/env python3
"""2026-12-05: is Gemini 4 Argon answering through the Kaggle proxy again? Every 15 min: one "Reply with OK." to Argon
(plain and streaming) with Hydrogen as a control; one line per check in runs/_argon_probe.log. Stops at the key's
expiry (MODEL_PROXY_EXPIRY_TIME). Key from ~/.secrets/kaggle.env (exported by the caller); never printed."""
import concurrent.futures as cf
import datetime
import json
import os
import time
import urllib.request

P = os.environ['MODEL_PROXY_URL'].rstrip('/')
K = os.environ['MODEL_PROXY_API_KEY']
EXPIRY = datetime.datetime.fromisoformat(os.environ['MODEL_PROXY_EXPIRY_TIME'].replace('Z', '+00:00'))
LOG = '/mnt/video/visual_reasoning/runs/_argon_probe.log'
BODY = json.dumps({'contents': [{'role': 'user', 'parts': [{'text': 'Reply with OK.'}]}]}).encode()


def probe(job):
    model, stream = job
    path = ':streamGenerateContent?alt=sse' if stream else ':generateContent'
    t = time.time()
    try:
        r = urllib.request.urlopen(urllib.request.Request(P + f'/genai/v1beta/models/{model}{path}', data=BODY,
                                   headers={'x-goog-api-key': K, 'content-type': 'application/json'}), timeout=150)
        r.read()
        return f'{model}{" stream" if stream else ""} OK {time.time() - t:.0f}s'
    except urllib.error.HTTPError as e:
        return f'{model}{" stream" if stream else ""} HTTP {e.code}'
    except Exception:
        return f'{model}{" stream" if stream else ""} no answer {time.time() - t:.0f}s'


while datetime.datetime.now(datetime.timezone.utc) < EXPIRY - datetime.timedelta(minutes=5):
    with cf.ThreadPoolExecutor(3) as ex:
        res = list(ex.map(probe, [('gemini-4-argon', False), ('gemini-4-argon', True), ('gemini-4-hydrogen', False)]))
    line = f'{datetime.datetime.now(datetime.timezone.utc):%Y-%m-%d %H:%M} UTC | ' + ' | '.join(res)
    if res[0].startswith('gemini-4-argon OK') or res[1].startswith('gemini-4-argon stream OK'):
        line += '   <<< ARGON ANSWERING'
    print(line, flush=True)
    open(LOG, 'a').write(line + '\n')
    time.sleep(15 * 60)
print('key expires within 5 min: probe stopped', flush=True)
open(LOG, 'a').write(f'{datetime.datetime.now(datetime.timezone.utc):%Y-%m-%d %H:%M} UTC | stopped (key expiry)\n')
