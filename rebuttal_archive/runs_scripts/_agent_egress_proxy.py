#!/usr/bin/env python3
"""Allowlisting HTTPS proxy for sandboxed agents (2026-12-06, after the leak audit: DeepSeek video-plan planners
downloaded VSTAT/CinePile from Hugging Face with curl; the sandbox hid files but not the network).
Agents in the network-isolated cgroup can only reach loopback (iptables, _agent_netblock.sh); to reach their model API
they must CONNECT through this proxy, which allows only the hosts given on the command line and refuses the rest.
Every request is logged (host, port, allowed, bytes) to runs/_agent_egress_proxy.log. No content is logged.
   python3 _agent_egress_proxy.py 47950 api.deepseek.com
"""
import asyncio, json, os, sys, time

PORT = int(sys.argv[1])
ALLOW = {h.lower() for h in sys.argv[2:]}
LOG = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '_agent_egress_proxy.log'), 'a', buffering=1)


def log(**kw):
    LOG.write(json.dumps({'t': time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime()), **kw}) + '\n')


async def pipe(r, w, count):
    try:
        while True:
            b = await r.read(65536)
            if not b:
                break
            count[0] += len(b)
            w.write(b)
            await w.drain()
    except (ConnectionError, asyncio.CancelledError):
        pass
    finally:
        try:
            w.close()
        except Exception:
            pass


async def handle(cr, cw):
    try:
        head = await asyncio.wait_for(cr.readuntil(b'\r\n\r\n'), 60)
    except Exception:
        cw.close(); return
    line = head.split(b'\r\n', 1)[0].decode('latin-1')
    parts = line.split()
    if len(parts) < 2 or parts[0].upper() != 'CONNECT':
        log(req=line[:200], allowed=False, why='not CONNECT')
        cw.write(b'HTTP/1.1 403 Forbidden\r\n\r\n'); await cw.drain(); cw.close(); return
    host, _, port = parts[1].rpartition(':')
    host, port = host.strip('[]').lower(), int(port or 443)
    if host not in ALLOW or port != 443:
        log(host=host, port=port, allowed=False)
        cw.write(b'HTTP/1.1 403 Forbidden\r\n\r\n'); await cw.drain(); cw.close(); return
    try:
        ur, uw = await asyncio.wait_for(asyncio.open_connection(host, port), 30)
    except Exception as e:
        log(host=host, port=port, allowed=True, error=str(e)[:200])
        cw.write(b'HTTP/1.1 502 Bad Gateway\r\n\r\n'); await cw.drain(); cw.close(); return
    cw.write(b'HTTP/1.1 200 Connection established\r\n\r\n'); await cw.drain()
    up, down = [0], [0]
    await asyncio.gather(pipe(cr, uw, up), pipe(ur, cw, down))
    log(host=host, port=port, allowed=True, up=up[0], down=down[0])


async def main():
    srv = await asyncio.start_server(handle, '127.0.0.1', PORT, limit=1 << 20)
    log(start=PORT, allow=sorted(ALLOW))
    print(f'egress proxy on 127.0.0.1:{PORT}, allow {sorted(ALLOW)}', flush=True)
    async with srv:
        await srv.serve_forever()

asyncio.run(main())
