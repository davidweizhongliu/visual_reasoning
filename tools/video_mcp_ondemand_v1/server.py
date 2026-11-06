"""ondemand_v1 answering tools: the v5 answering tools (viewing, SAM3/D4RT, prepared models, built tools) plus
on-demand capabilities. There is no research/download/build stage before answering: the agent calls
capability_request when it needs a measurement it cannot make, and the broker (capability_broker_v1.py, outside
this sandbox) researches, acquires and prepares it. Design: capabilities.py."""
import argparse
import importlib.util
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
V5 = HERE.parent / 'video_mcp_expanded_v5'
for path in (V5, HERE):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import capabilities as cap  # noqa: E402

_spec = importlib.util.spec_from_file_location('_ondemand_v5_server', V5 / 'server.py')
v5_server = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(v5_server)

from built_tools import BuiltTools  # noqa: E402
from reruns import ExternalReruns  # noqa: E402

def create_server(workspace, timeout=None, max_duration=None):
    workspace = Path(workspace).resolve()
    server = v5_server.create_server(workspace, timeout, max_duration)
    reruns = ExternalReruns(workspace)
    built = BuiltTools(workspace)

    def queue():
        return cap.queue_dir()

    @server.tool()
    def capability_request(video_path: str, need: str, start_seconds: float | None = None,
                           end_seconds: float | None = None) -> dict:
        """Ask for a capability you lack. `need`: the measurement you need, in your own words - what to detect,
        track or measure, of which objects, with what precision, on which span (start/end seconds; omit for the whole
        video). Do NOT include the question or its options: research runs with web access and sees only `need`; a
        request carrying the question's wording or an option is refused. Research checks the shared cache, then the
        web, and returns OPTIONS (a model to download and prepare, or a measurement tool to build and validate), each
        with what it would measure and its licence. Runs in the background: poll capability_status (minutes).
        Capabilities are optional. Ask only when the deciding fact is a measurement you cannot make reliably by
        viewing frames or with your own shell (numpy/OpenCV on frames) and your current tools - for example a trained
        detector, tracker, pose, depth, optical-flow or camera-pose model, or a validated measurement script.
        """
        if not (workspace / video_path).resolve().is_file() or not (workspace / video_path).resolve().is_relative_to(workspace):
            raise ValueError('video_path must be the video in your working directory')
        need = (need or '').strip()
        if not 20 <= len(need) <= 4000:
            raise ValueError('Describe the needed measurement in 20-4000 characters')
        for value in (start_seconds, end_seconds):
            if value is not None and (type(value) not in (int, float) or value < 0):
                raise ValueError('start_seconds/end_seconds must be non-negative seconds')
        if start_seconds is not None and end_seconds is not None and end_seconds <= start_seconds:
            raise ValueError('end_seconds must be after start_seconds')
        request_id = cap.submit(queue(), 'research', dict(workspace=str(workspace), video_path=video_path, need=need,
                                                          start_seconds=start_seconds, end_seconds=end_seconds))
        return dict(request_id=request_id, status='queued',
                    next='Poll capability_status(request_id). Keep working on the question meanwhile.')

    @server.tool()
    def capability_status(request_id: str, wait_seconds: int = 0) -> dict:
        """State of a capability request or acquisition: queued, researching, options (pick one with
        capability_acquire), rejected (rephrase the need), acquiring, ready (run it with capability_run) or failed
        (with the reason). wait_seconds (0-20) waits for a change."""
        return cap.status(queue(), request_id, wait_seconds)

    @server.tool()
    def capability_acquire(request_id: str, option_id: str) -> dict:
        """Acquire one option from a request's options: a model is downloaded (licence and documentation checked),
        installed and run once on the span with a sampled check against frames; a tool is written and validated
        (frame checks and transformation tests). Runs in the background; returns a capability_id to poll with
        capability_status. This can take from minutes to hours: keep working meanwhile."""
        research = cap.status(queue(), request_id)
        if research.get('status') != 'options':
            raise ValueError('That request has no options to acquire (status: ' + research.get('status', '?') + ')')
        option = next((o for o in research.get('options', []) if o['option_id'] == option_id), None)
        if option is None or option.get('kind') not in {'model', 'build'}:
            raise ValueError('Unknown or non-acquirable option_id')
        capability_id = f'{request_id}-{option_id}'
        cap.submit(queue(), 'acquire', dict(workspace=str(workspace), research_id=request_id, option_id=option_id),
                   request_id=capability_id)
        return dict(capability_id=capability_id, status='queued', option=option,
                    next='Poll capability_status(capability_id); when ready, call capability_run.')

    @server.tool()
    def capability_run(capability_id: str, video_path: str, start_frame: int, end_frame: int, frame_step: int = 1,
                       params: dict | None = None, reason: str = '') -> dict:
        """Run a READY capability on a source-frame span. A model starts a GPU job: poll external_model_status, then
        read and check its output with external_model_query / external_model_inspect. A built tool runs now: read
        and check it with built_tool_query / built_tool_inspect (params: the tool's parameters; see built_tool_list).
        Outputs are hypotheses: inspect them against the frames before relying on them."""
        state = cap.status(queue(), capability_id)
        if state.get('status') != 'ready':
            raise ValueError('Capability is not ready (status: ' + state.get('status', '?') + ')')
        if state['kind'] == 'model':
            model_id = (params or {}).get('model_id') or state['model_ids'][0]
            if model_id not in state['model_ids']:
                raise ValueError('model_id is not part of this capability')
            return dict(kind='model', model_id=model_id,
                        job=reruns.submit(video_path, model_id, start_frame, end_frame, frame_step,
                                          reason or 'capability_run'))
        tool_id = (params or {}).pop('tool_id', None) if params else None
        tool_id = tool_id or state['tool_ids'][0]
        if tool_id not in state['tool_ids']:
            raise ValueError('tool_id is not part of this capability')
        return dict(kind='build', tool_id=tool_id,
                    run=built.run(video_path, tool_id, start_frame, end_frame, params or None))

    return server


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workspace', type=Path, default=Path.cwd())
    args = parser.parse_args()
    create_server(args.workspace).run(transport='stdio')
