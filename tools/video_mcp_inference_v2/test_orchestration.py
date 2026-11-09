"""Offline runner lifecycle tests: no API or scheduler calls."""
import json
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import bootstrap
from orchestration import drive


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.workspace = Path(self.tmp.name)
        self.states = []
        self.waits = 0
        self.stopping = Mock()
        self.stopping.is_set.return_value = False
        self.stopping.wait.side_effect = self.wait
        self.report = Mock(return_value={'status': 'complete'})

    def wait(self, seconds):
        self.waits += 1
        if len(self.states) > 1:
            self.states.pop(0)

    def factory(self, workspace):
        # Each factory invocation represents a fresh read of persisted requests.
        requests = {'existing': {}} if self.states else {}
        return SimpleNamespace(jobs=SimpleNamespace(requests=requests,
            status=lambda key: {'request_id': key, 'status': self.states[0]}), report=self.report)

    def finish(self, turn, remaining):
        (self.workspace / 'inference_report.json').write_text('{}')
        return 0

    def run_driver(self, launch, **kwargs):
        return drive(self.workspace, self.factory, launch, self.stopping,
                     kwargs.pop('deadline', time.monotonic() + 60),
                     kwargs.pop('max_turns', 8), notify=lambda s: None, **kwargs)

    def test_resume_waits_without_agent_calls_then_validates(self):
        self.states = ['queued', 'running', 'complete']
        def launch(turn, remaining):
            self.assertEqual(self.waits, 2)
            return self.finish(turn, remaining)
        agent = Mock(side_effect=launch)
        self.assertEqual(self.run_driver(agent)['status'], 'complete')
        agent.assert_called_once()
        self.report.assert_called_once()

    def test_early_exit_after_submission_yields_then_restarts(self):
        def launch(turn, remaining):
            if turn == 1:
                self.states = ['queued', 'running', 'complete']
                (self.workspace / 'model_builder_requests.json').write_text('{"request":"existing"}')
                return 0
            self.assertEqual(self.waits, 2)
            return self.finish(turn, remaining)
        agent = Mock(side_effect=launch)
        self.run_driver(agent)
        self.assertEqual(agent.call_count, 2)

    def test_failed_job_returns_to_agent_for_diagnosis(self):
        self.states = ['queued', 'failed']
        agent = Mock(side_effect=self.finish)
        self.run_driver(agent)
        agent.assert_called_once()
        self.assertEqual(self.waits, 1)

    def test_provider_failure_is_not_retried(self):
        agent = Mock(return_value=1)
        with self.assertRaisesRegex(ValueError, 'DSH exited 1'):
            self.run_driver(agent)
        agent.assert_called_once()

    def test_no_progress_is_bounded(self):
        agent = Mock(return_value=0)
        with self.assertRaisesRegex(ValueError, 'exited twice'):
            self.run_driver(agent)
        self.assertEqual(agent.call_count, 2)

    def test_deadline_retains_requests_without_launching_agent(self):
        self.states = ['queued']
        path = self.workspace / 'model_builder_requests.json'
        path.write_text('retained job IDs')
        agent = Mock()
        with self.assertRaisesRegex(TimeoutError, 'SAME tag'):
            self.run_driver(agent, deadline=time.monotonic() - 1)
        agent.assert_not_called()
        self.assertEqual(path.read_text(), 'retained job IDs')
        self.assertEqual(json.loads((self.workspace / 'runner_state.json').read_text())['status'], 'waiting_for_resume')

    def test_interrupt_stops_wait_without_launching_agent(self):
        self.states = ['queued']
        self.stopping.wait.side_effect = lambda seconds: setattr(self.stopping.is_set, 'return_value', True)
        agent = Mock()
        with self.assertRaises(InterruptedError):
            self.run_driver(agent)
        agent.assert_not_called()

    def test_existing_report_is_revalidated_without_agent(self):
        self.finish(1, 1)
        agent = Mock()
        self.report.side_effect = ValueError('Predictions changed')
        with self.assertRaisesRegex(ValueError, 'Predictions changed'):
            self.run_driver(agent)
        agent.assert_not_called()


if __name__ == '__main__':
    unittest.main()
