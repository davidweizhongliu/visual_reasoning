"""Exercise the published dsh CLI against a local SSE server; no external API calls.

Set DSH_TEST_CLI to the installed dsh/lib/bin.js and DSH_TEST_NODE to its Node binary.
"""
import copy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import unittest

import yaml


class PatchLoader(yaml.SafeLoader):
    pass


PatchLoader.add_constructor('tag:yaml.org,2002:js', lambda loader, node: loader.construct_scalar(node))


def retry_entry():
    entries = yaml.load(Path(__file__).with_name('deepseek.patch.yml').read_text(), Loader=PatchLoader)
    return next(e for e in entries if e.get('id') == 'llm-deepseek')


def sse(blocks):
    events = [dict(type='message_start', message=dict(id='msg_test',type='message',role='assistant',
                model='deepseek-flash',content=[],stop_reason=None,stop_sequence=None,
                usage=dict(input_tokens=10,output_tokens=0)))]
    for index, (name, value) in enumerate(blocks):
        if name == 'text':
            block = dict(type='text',text='')
            delta = dict(type='text_delta',text=value)
        else:
            block = dict(type='tool_use',id=f'call_{index}',name=name,input={})
            delta = dict(type='input_json_delta',partial_json=value)
        events.extend([dict(type='content_block_start',index=index,content_block=block),
                       dict(type='content_block_delta',index=index,delta=delta),
                       dict(type='content_block_stop',index=index)])
    stop = 'end_turn' if all(name=='text' for name, _ in blocks) else 'tool_use'
    events.extend([dict(type='message_delta',delta=dict(stop_reason=stop,stop_sequence=None),usage=dict(output_tokens=10)),
                   dict(type='message_stop')])
    return ''.join('event: '+e['type']+'\ndata: '+json.dumps(e)+'\n\n' for e in events).encode()


class RetryConfigTest(unittest.TestCase):
    def test_malformed_output_joins_bounded_transient_policy(self):
        policy = retry_entry()['config']['retryPolicy']
        self.assertEqual(policy['mode'],'normal')
        self.assertEqual(policy['maxRetries'],5)
        self.assertEqual(set(policy['retryableCodes']),
                         {'EMPTY_RESPONSE','RATE_LIMIT','SERVER','TIMEOUT','TRANSPORT','MALFORMED_RESPONSE'})


@unittest.skipUnless(os.environ.get('DSH_TEST_CLI'), 'Set DSH_TEST_CLI for local published-CLI integration tests')
class PublishedRetryTest(unittest.TestCase):
    def run_cli(self, scenario):
        calls, headers, title_calls = [], [], []
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass
            def do_POST(self):
                body=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                if body.get('max_tokens') == 64:
                    title_calls.append(body)
                    payload=sse([('text','Retry test')])
                else:
                    calls.append(body); headers.append(dict(self.headers))
                    payload=sse(scenario(len(calls)))
                self.send_response(200)
                self.send_header('Content-Type','text/event-stream')
                self.send_header('Content-Length',str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
        server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        try:
            with tempfile.TemporaryDirectory(prefix='dsh-retry-test-') as temporary:
                root=Path(temporary); work=root/'work';work.mkdir()
                entry=copy.deepcopy(retry_entry())
                entry['config']['baseURL']=f'http://127.0.0.1:{server.server_port}/anthropic'
                entry['config']['retryPolicy']['backoff']=dict(initialDelayMs=1,maxDelayMs=1,jitterRatio=0)
                config=root/'retry.yml';config.write_text(yaml.safe_dump([entry]))
                node=os.environ.get('DSH_TEST_NODE','node')
                env=dict(PATH=str(Path(node).parent)+os.pathsep+os.environ.get('PATH',''),
                         DSH_HOME=str(root/'dsh'),DEEPSEEK_API_KEY='local-test-placeholder',
                         DEEPSEEK_BASE_URL=entry['config']['baseURL'],
                         NO_PROXY='127.0.0.1,localhost',no_proxy='127.0.0.1,localhost')
                result=subprocess.run([node,os.environ['DSH_TEST_CLI'],'--profile','headless',
                       '--patch',str(config),'Run the local retry fixture and finish.'],
                       cwd=work,env=env,capture_output=True,text=True,timeout=60)
                files={p.name:p.read_text() for p in work.glob('*.txt')}
                sessions=[]
                for path in (root/'dsh/sessions').glob('*/*/session.v*.jsonl.zstd'):
                    data=subprocess.run(['zstd','-dc',str(path)],capture_output=True,check=True).stdout
                    sessions.append([json.loads(line) for line in data.splitlines()])
                return result,calls,headers,files,sessions
        finally:
            server.shutdown();server.server_close();thread.join(timeout=5)

    def test_retry_retains_completed_tools_and_never_executes_invalid_batch(self):
        def scenario(number):
            if number==1:
                return [('bash',json.dumps(dict(command="printf x >> completed.txt",description='One completed tool')))]
            if number==2:
                # Same control-token corruption seen in the real failed run.
                return [('bash','{"enter"></｜｜DSML｜｜: "broken"}'),
                        ('bash',json.dumps(dict(command="printf bad > must_not_exist.txt",description='Invalid batch companion')))]
            return [('text','RECOVERED')]
        proc,calls,headers,files,sessions=self.run_cli(scenario)
        self.assertEqual(proc.returncode,0,proc.stderr[-2000:])
        self.assertIn('RECOVERED',proc.stdout)
        self.assertEqual(len(calls),3)
        self.assertEqual(files.get('completed.txt'),'x')
        self.assertNotIn('must_not_exist.txt',files)
        self.assertEqual(calls[1]['messages'],calls[2]['messages'])
        self.assertNotIn('DSML',json.dumps(calls[-1]['messages']))
        ids=[{k.lower():v for k,v in h.items()}.get('x-deepseek-harness-session-id') for h in headers]
        self.assertTrue(ids[0])
        self.assertEqual(len(set(ids)),1)
        retries=[e for session in sessions for e in session if e['type']=='llm/retry']
        self.assertEqual(len(retries),1)
        self.assertEqual(retries[0]['data']['failure']['code'],'MALFORMED_RESPONSE')

    def test_persistent_malformed_json_exhausts_bound_without_tool_execution(self):
        proc,calls,_,files,_=self.run_cli(lambda _: [('bash','{"command": broken}')])
        self.assertNotEqual(proc.returncode,0)
        self.assertIn('MALFORMED_RESPONSE',proc.stderr)
        self.assertEqual(len(calls),6)  # original request plus five bounded retries
        self.assertEqual(files,{})


if __name__ == '__main__':
    unittest.main()
