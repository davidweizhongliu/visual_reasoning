"""Own queue waits outside the language-model process, retaining request IDs."""
import json
import time

from storage import atomic_json


def drive(workspace, stage_factory, launch, stopping, deadline, max_turns,
          notify=print, poll_seconds=30):
    """launch(turn, remaining_seconds) returns the agent's exit code.

    Refresh the stage after each agent exit: its MCP process writes request and
    validation files independently. Never poll/mutate that state concurrently.
    """
    state_path = workspace / 'runner_state.json'
    turns = 0
    stalled = 0
    last_status = None

    def state(status, **fields):
        nonlocal last_status
        value = dict(status=status, agent_turns=turns, **fields)
        atomic_json(state_path, value)
        signature = json.dumps(value, sort_keys=True)
        if signature != last_status:
            notify(signature)
            last_status = signature

    def remaining():
        if stopping.is_set():
            raise InterruptedError('Runner stopped; Slurm jobs retained. Resume the SAME tag.')
        seconds = deadline - time.monotonic()
        if seconds <= 0:
            state('waiting_for_resume', reason='wall_time_limit')
            raise TimeoutError('Inference wall-time allowance exhausted. Slurm jobs retained; resume the SAME tag.')
        return seconds

    def progress():
        return tuple((workspace / name).read_bytes() if (workspace / name).exists() else b''
                     for name in ('model_builder_requests.json', 'inference_state.json'))

    while True:
        remaining()
        stage = stage_factory(workspace)
        requests = [stage.jobs.status(key) for key in list(stage.jobs.requests)]
        active = [r for r in requests if r['status'] not in {'complete', 'failed', 'submission_failed'}]
        if active:
            state('waiting_for_jobs', requests=active)
            stopping.wait(min(poll_seconds, remaining()))
            continue
        if (workspace / 'inference_report.json').is_file():
            # Revalidate hashes/observations; a JSON file alone is not success.
            report = stage.report()
            state('report_ready')
            return report
        if turns >= max_turns:
            raise ValueError('Agent continuation limit reached without a validated report; resume the SAME tag.')
        before = progress()
        turns += 1
        state('agent_running', requests=requests)
        code = launch(turns, remaining())
        if code:
            raise ValueError(f'DSH exited {code}; inspect the latest attempt stderr.txt. Resume the SAME tag.')
        if (workspace / 'inference_report.json').is_file():
            continue
        stalled = stalled + 1 if progress() == before else 0
        if stalled >= 2:
            raise ValueError('Agent exited twice without a report or saved inference progress; inspect the latest attempts.')
        # A clean exit is a yield, not a failed integration. The next iteration
        # polls persisted requests without paid calls, then starts a fresh agent.
