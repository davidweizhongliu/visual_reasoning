"""One small OpenRouter request (a red square: "what colour is this?") that checks the OpenRouter route serves
DeepSeek V4.1 Flash from DeepSeek itself and passes images through. Exits 0 when both hold, 1 otherwise.

OpenRouter picks the host per request unless the account restricts it, and dsh cannot send per-request
routing, so a run would silently mix hosts (most serve fp4/fp8 quantizations) without the account setting.
The key is read from OPENROUTER_API_KEY and never printed. Cost: a fraction of a cent.

    python3 scripts/setup/check_openrouter.py
"""
import base64
import json
import os
import struct
import sys
import urllib.error
import urllib.request
import zlib

MODEL = 'deepseek/deepseek-v4.1-flash-1017'


def red_square_png(side=64):
    row = b'\x00' + b'\xdc\x14\x14' * side
    def chunk(kind, data):
        return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data))
    return (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', side, side, 8, 2, 0, 0, 0))
            + chunk(b'IDAT', zlib.compress(row * side)) + chunk(b'IEND', b''))


def main():
    key = os.environ.get('OPENROUTER_API_KEY')
    if not key:
        print('OPENROUTER_API_KEY is not set'); return 1
    image = 'data:image/png;base64,' + base64.b64encode(red_square_png()).decode()
    body = dict(model=MODEL, max_tokens=2000, reasoning=dict(effort='low'), messages=[dict(role='user', content=[
        dict(type='text', text='What colour is this image? Answer with one word.'),
        dict(type='image_url', image_url=dict(url=image))])])
    request = urllib.request.Request('https://openrouter.ai/api/v1/chat/completions', data=json.dumps(body).encode(),
                                     headers={'Content-Type': 'application/json', 'Authorization': 'Bearer ' + key})
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            reply = json.loads(response.read().decode())
    except urllib.error.HTTPError as error:
        print(f'OpenRouter request failed: HTTP {error.code} {error.read().decode()[:300]}'); return 1
    provider = reply.get('provider')
    text = (reply['choices'][0]['message'].get('content') or '').strip()
    print(f'model {reply.get("model")}, served by {provider}, answer {text[:40]!r}')
    problems = []
    if provider != 'DeepSeek':
        problems.append(f'served by {provider}, not DeepSeek: restrict the OpenRouter account to the DeepSeek '
                        'provider (openrouter.ai settings, allowed providers)')
    if 'red' not in text.lower():
        problems.append('the image did not get through (the answer does not say red)')
    for problem in problems:
        print(problem)
    return 1 if problems else 0


if __name__ == '__main__':
    sys.exit(main())
