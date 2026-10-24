"""Offline recovery checks, including the published CLI with a local SSE endpoint.

Set DSH_TEST_CLI and DSH_TEST_NODE to enable the CLI integration check.
"""
from compression import zstd
import copy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, patch

import yaml

from json_recovery import TOOL_JSON_ERROR, failed_session, run_with_json_recovery


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='json-recovery-test-')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.work = self.root/'workspace'
        self.trace = self.root/'trace'
        self.work.mkdir(); self.trace.mkdir()
        self.env = dict(DSH_HOME=str(self.root/'dsh'))

    def session(self, name='session-test', **header_changes):
        folder = '--'+str(self.work.resolve()).strip('/').replace('/', '-')+'--'
        path = Path(self.env['DSH_HOME'])/'sessions'/folder/name/'session.v4.jsonl.zstd'
        path.parent.mkdir(parents=True, exist_ok=True)
        header = dict(type='session', id=name, cwd=str(self.work), delegationDepth=0)
        header.update(header_changes)
        rows = [header,
                dict(type='assistant/attempt', data=[dict(type='block-end', block=dict(
                    type='tool-call', name='mcp__video__probe_report_patch',
                    arguments='{"path":["x"],"value":{"items":[]}]}'))]),
                dict(type='turn/end', data=dict(reason=dict(kind='error', error=dict(
                    code='MALFORMED_RESPONSE', message=TOOL_JSON_ERROR))))]
        with zstd.open(path, 'wt') as stream:
            stream.write(''.join(json.dumps(row)+'\n' for row in rows))
        return path

    def run_recovery(self, scenario, deadline=None, command=None):
        self.calls = []
        with (self.trace/'stderr.txt').open('w') as stderr, (self.trace/'stdout.txt').open('w') as stdout:
            def launch(argv, remaining):
                self.calls.append((argv, remaining))
                return scenario(len(self.calls), stderr, stdout)
            return run_with_json_recovery(command or ['dsh', '--profile', 'headless', 'original task'],
                workspace=self.work, trace_dir=self.trace, env=self.env,
                deadline=deadline or time.monotonic()+60, launch=launch, stderr=stderr, stdout=stdout)

    def audit(self):
        return json.loads((self.trace/'json_recovery.json').read_text())

    def malformed(self, number, stderr, stdout):
        self.session()
        stderr.write('dsh: MALFORMED_RESPONSE: '+TOOL_JSON_ERROR+'\n')
        stdout.write('unfinished draft')
        return 1

    def test_resumes_same_session_with_feedback_and_preserves_attempts(self):
        def scenario(number, stderr, stdout):
            if number == 1:
                return self.malformed(number, stderr, stdout)
            stdout.write('FINISHED')
            return 0
        self.assertEqual(self.run_recovery(scenario), 0)
        self.assertEqual(self.calls[1][0][-3:-1], ['--session-id', 'session-test'])
        self.assertIn('Parser diagnostics:', self.calls[1][0][-1])
        self.assertIn('probe_report_patch', self.calls[1][0][-1])
        self.assertLess(self.calls[1][1], self.calls[0][1])
        self.assertEqual((self.trace/'stdout.txt').read_text(), 'FINISHED')
        self.assertEqual((self.trace/'json_recovery/attempt_00.stdout.txt').read_text(), 'unfinished draft')
        self.assertEqual(self.audit()['status'], 'complete')

    def test_persistent_failure_stops_after_two_continuations(self):
        self.assertEqual(self.run_recovery(self.malformed), 1)
        self.assertEqual(len(self.calls), 3)
        self.assertEqual(self.audit()['status'], 'recovery_limit_reached')

    def test_auth_and_other_malformed_errors_are_not_retried(self):
        for error in ('AUTH: Authentication fails', 'MALFORMED_RESPONSE: missing message_stop'):
            with self.subTest(error=error):
                def scenario(number, stderr, stdout):
                    stderr.write('dsh: '+error+'\n')
                    return 1
                self.assertEqual(self.run_recovery(scenario), 1)
                self.assertEqual(len(self.calls), 1)
                self.assertEqual(self.audit()['status'], 'process_failed')

    def test_disabled_recovery_does_not_launch_continuation(self):
        self.env['VR_JSON_RECOVERY_ATTEMPTS'] = '0'
        self.assertEqual(self.run_recovery(self.malformed), 1)
        self.assertEqual(len(self.calls), 1)

    def test_expired_deadline_and_interrupt_do_not_launch_more_work(self):
        with self.assertRaises(subprocess.TimeoutExpired):
            self.run_recovery(self.malformed, deadline=time.monotonic()-1)
        self.assertEqual(self.calls, [])
        def interrupted(*args):
            raise InterruptedError('stopped')
        with self.assertRaises(InterruptedError):
            self.run_recovery(interrupted)
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(self.audit()['status'], 'interrupted')

    def test_stale_or_ambiguous_sessions_cannot_be_resumed(self):
        self.session('old-session')
        with self.assertRaises(ValueError):
            failed_session(self.work, self.env, {'old-session'})
        self.session('child-session', delegationDepth=1, parentSession='old-session')
        self.session('wrong-cwd', cwd=str(self.root))
        self.assertEqual(failed_session(self.work, self.env, set())['session_id'], 'old-session')
        self.session('other-parent')
        with self.assertRaises(ValueError):
            failed_session(self.work, self.env, set())

    def test_missing_or_corrupt_session_returns_original_failure(self):
        for corrupt in (False, True):
            with self.subTest(corrupt=corrupt):
                def scenario(number, stderr, stdout):
                    if corrupt:
                        path = self.session()
                        path.write_bytes(b'broken zstd stream')
                    stderr.write('dsh: MALFORMED_RESPONSE: '+TOOL_JSON_ERROR+'\n')
                    return 1
                self.assertEqual(self.run_recovery(scenario), 1)
                self.assertEqual(len(self.calls), 1)
                self.assertEqual(self.audit()['status'], 'session_unavailable')

    def test_explicit_resume_keeps_session_argument_unique(self):
        self.session()
        self.env['VR_JSON_RECOVERY_ATTEMPTS'] = '1'
        self.run_recovery(self.malformed, command=['dsh', '--session-id', 'session-test', 'task'])
        self.assertEqual(self.calls[1][0].count('--session-id'), 1)
        self.assertEqual(self.calls[1][0][-2], 'session-test')

    def test_answer_runner_recovers_without_consuming_evidence_repairs(self):
        from evidence_repair import run_repair_loop
        (self.work/'clip.mp4').write_bytes(b'test source')
        commands = []
        def popen(argv, **kwargs):
            commands.append(argv)
            if len(commands) == 1:
                self.session()
                kwargs['stderr'].write('dsh: MALFORMED_RESPONSE: '+TOOL_JSON_ERROR+'\n')
                return Mock(returncode=1, communicate=lambda: ('partial', None))
            return Mock(returncode=0, communicate=lambda: ('ANSWER: 4', None))
        check = dict(status='accepted', answer='4', recovery_requested=False, hard_errors=[])
        with patch('evidence_repair.subprocess.Popen', side_effect=popen), \
                patch('evidence_repair.threading.Timer'), \
                patch('evidence_repair.check_evidence', return_value=check) as gate, \
                patch('logic_review.review_candidate', return_value=dict(status='off', mode='off')), \
                patch('logic_review.apply_review', side_effect=lambda check, review: check), \
                patch('second_opinion.run', return_value={}):
            raw, meta = run_repair_loop(['dsh'], 'Count the events', self.work, self.trace,
                self.env, 60, 'clip.mp4', Mock(), Mock(), max_repairs=0)
        self.assertEqual(raw, 'ANSWER: 4')
        self.assertEqual(len(commands), 2)
        self.assertEqual(commands[1][-2], 'session-test')
        self.assertEqual(meta['evidence_repair_count'], 0)
        self.assertEqual(meta['evidence_gate']['status'], 'accepted')
        gate.assert_called_once()
        self.assertEqual((self.trace/'json_recovery_00/attempt_00.stdout.txt').read_text(), 'partial')


@unittest.skipUnless(os.environ.get('DSH_TEST_CLI'), 'Set DSH_TEST_CLI for local CLI integration')
class PublishedRecoveryTest(unittest.TestCase):
    def test_exhausted_provider_retries_resume_without_repeating_completed_tool(self):
        fixture_path = Path(__file__).parents[1]/'video_mcp_optional_tracking/test_provider_retry.py'
        spec = importlib.util.spec_from_file_location('provider_fixture', fixture_path)
        fixture = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(fixture)
        calls, session_ids = [], []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                if 'Generate the session title from this JSON array' in json.dumps(body.get('messages', [])):
                    blocks = [('text', 'Recovery test')]
                else:
                    calls.append(body)
                    session_ids.append(self.headers.get('x-deepseek-harness-session-id'))
                    if len(calls) == 1:
                        blocks = [('bash', json.dumps(dict(command='printf x >> completed.txt', description='Complete once')))]
                    elif len(calls) <= 7:
                        blocks = [('bash', '{"command":"true"}]}'),
                                  ('bash', json.dumps(dict(command='printf bad > must_not_exist.txt', description='Invalid batch')))]
                    else:
                        blocks = [('text', 'RECOVERED')]
                payload = fixture.sse(blocks)
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.send_header('Content-Length', str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory(prefix='dsh-json-recovery-cli-') as temporary:
                root = Path(temporary); work = root/'work'; trace = root/'trace'
                work.mkdir(); trace.mkdir()
                entries = yaml.load(Path(__file__).with_name('deepseek.patch.yml').read_text(), Loader=fixture.PatchLoader)
                entry = copy.deepcopy(next(e for e in entries if e.get('id') == 'llm-deepseek'))
                entry['config']['baseURL'] = f'http://127.0.0.1:{server.server_port}/anthropic'
                entry['config']['retryPolicy']['backoff'] = dict(initialDelayMs=1, maxDelayMs=1, jitterRatio=0)
                config = root/'retry.yml'; config.write_text(yaml.safe_dump([entry]))
                node = os.environ.get('DSH_TEST_NODE', 'node')
                env = dict(PATH=str(Path(node).parent)+os.pathsep+os.environ.get('PATH', ''),
                    DSH_HOME=str(root/'dsh'), DEEPSEEK_API_KEY='local-test-placeholder',
                    DEEPSEEK_BASE_URL=entry['config']['baseURL'],
                    NO_PROXY='127.0.0.1,localhost', no_proxy='127.0.0.1,localhost')
                with (trace/'stdout.txt').open('w') as stdout, (trace/'stderr.txt').open('w') as stderr:
                    def launch(argv, remaining):
                        return subprocess.run(argv, cwd=work, env=env, stdout=stdout, stderr=stderr,
                                              timeout=remaining).returncode
                    code = run_with_json_recovery([node, os.environ['DSH_TEST_CLI'], '--profile', 'headless',
                        '--patch', str(config), 'Run the local fixture and finish.'], workspace=work,
                        trace_dir=trace, env=env, deadline=time.monotonic()+60,
                        launch=launch, stdout=stdout, stderr=stderr)
                self.assertEqual(code, 0, (trace/'stderr.txt').read_text()[-3000:])
                self.assertEqual(len(calls), 8)
                self.assertEqual((work/'completed.txt').read_text(), 'x')
                self.assertFalse((work/'must_not_exist.txt').exists())
                self.assertIn('RECOVERED', (trace/'stdout.txt').read_text())
                self.assertTrue(session_ids[0])
                self.assertEqual(len(set(session_ids)), 1)
                retry_events = []
                for path in (root/'dsh/sessions').glob('*/*/session.v*.jsonl.zstd'):
                    with zstd.open(path, 'rt') as stream:
                        retry_events.extend(row['data'] for line in stream if (row := json.loads(line)).get('type') == 'llm/retry')
                self.assertIn('Parser diagnostics:', json.dumps(calls[-1]['messages']),
                    (trace/'json_recovery.json').read_text()+'\n'+json.dumps(retry_events))
                self.assertEqual(len(retry_events), 5)
                self.assertIn('completed.txt', json.dumps(calls[-1]['messages']))
                for retry in calls[2:7]:
                    self.assertEqual(retry['messages'], calls[1]['messages'])
                audit = json.loads((trace/'json_recovery.json').read_text())
                self.assertEqual(len(audit['attempts']), 2)
                self.assertEqual(audit['status'], 'complete')
        finally:
            server.shutdown(); server.server_close(); thread.join(timeout=5)


if __name__ == '__main__':
    unittest.main()
