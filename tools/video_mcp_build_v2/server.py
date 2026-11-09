"""Build-stage tools (v5): build TOOLS for the answering agent from the specs research requested. A tool is a
script with named parameters that runs on a span of a video, optionally reading specialist outputs (SAM3, D4RT,
acquired models). The build agent has the answering stage's viewing and specialist tools, but no shell: code runs
only through measure_run, in a sandbox with no network that sees only the video, the script, the given specialist
outputs and its output folder."""
import argparse
import importlib.util
import io
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ANSWER_TOOLS = HERE.parent / 'video_mcp_expanded_v5'
sys.path[:0] = [str(HERE), str(ANSWER_TOOLS), str(HERE.parent / 'video_mcp_v2')]
from mcp.server.fastmcp import Image  # noqa: E402
from PIL import Image as PILImage, ImageDraw  # noqa: E402
from prediction_overlay import render_predictions  # noqa: E402
import measure  # noqa: E402
import recipes  # noqa: E402

# Answering-only tools the build agent does not get: it never records answers or reviews answer evidence.
ANSWER_ONLY = ('question_contract', 'record_observation', 'resolve_event_candidate', 'submit_evidence_answer',
               'entity_ledger', 'evidence_timeline', 'video_event_review', 'video_contact_sheet_review',
               'video_settled_steps_review', 'external_model_actor_review', 'built_tool_list', 'built_tool_run',
               'built_tool_query', 'built_tool_inspect', 'built_tool_dismiss')

GUIDANCE = f'''BUILD STAGE: you build TOOLS for the answering agent, one per spec in build_brief. A tool is a
script with named parameters that the answering agent will call on spans of the video it chooses; it may read
outputs of the specialist tools (SAM3 tracks, D4RT tracks, acquired models). You never answer the question.

1. build_brief: each spec says what the tool computes, its inputs, what the caller sets, the output and how to
   validate it, and lists matching cached recipes (tools validated on other videos): prefer adapting one
   (recipe_load) to writing from scratch, and name it in measure_submit (reused_recipe_id).
2. Look at the video first (video_info, video_frames and the other viewing tools) so the tool fits this footage.
   The specialist tools are available as in answering: sam3_submit/sam3_tracks, d4rt_submit, external_model_*,
   and video_segment to cut a span of at most 600 s (SAM3 and D4RT refuse longer videos).
3. measure_run(spec_id, code, params, start_frame, end_frame, video_path, inputs): the script runs with
   python3 script.py --video V --out DIR --params P.json [--start-frame S --end-frame E] [--inputs I]
   under the agent python3 (NumPy, OpenCV, SciPy, scikit-image, Pillow), with no network and no other files.
   inputs lists specialist outputs to read: {{"kind": "sam3"|"d4rt"|"results", "results_path": ...}} or
   {{"kind": "external", "model_id": ...}}; they appear read-only under I (I/inputs.json lists them).
   It must write DIR/measurement.json: {{"output_description", "records": [{{"frame_index", "status": "ok",
   "data": {{...}}}}], "series": {{name: [[frame_index, value], ...]}}, "events": [{{"frame_index", "label"}}],
   "summary": {{...}}}}; an event covering a span (a located moment, a shot, a period of activity) also has
   "end_frame". In data use box/bbox [x1,y1,x2,y2], point/xy [x,y], keypoints [[x,y],...] or
   line [[x,y],...] so outputs can be drawn. Frame indices are those of the video it runs on. Put every value
   tuned to the footage (thresholds, colour ranges, sizes, regions) in params, not in the code. One run covers
   at most 600 s of video; on a longer video choose the span(s) the spec needs.
4. Validate: measure_inspect draws the output on frames beside the clean frames; check frames spread over the
   span, including hard moments; for span events, check frames just inside and just outside each boundary.
   measure_plot shows series and events. For a tool without specialist inputs,
   measure_transform_test reruns it on a transformed copy of the run's span whose effect on a correct output is
   known: mirror_horizontal (x_mirrored for point fields, event_count_equal), drop_alternate_frames
   (event_frames_halved, event_count_equal, summary_equal); a failed test means the script is wrong or the
   relation does not apply - explain which.
5. measure_submit per spec: useful needs agreeing frame checks on at least {measure.MIN_FRAME_CHECKS} frames and a
   passed transformation test, or for a tool taking specialist inputs agreeing checks on at least
   {measure.MIN_FRAME_CHECKS_CHAINED} frames; uncertain needs at least one frame check; otherwise unusable. Give
   tool_description (what it computes, from which inputs) and parameters_description (what each param and the
   span mean) for the answering agent, and limitations honestly. A useful or uncertain tool is saved to the
   research cache as a reusable recipe. If a spec cannot be built, call measure_give_up with the reason.
'''


def _answer_server():
    spec = importlib.util.spec_from_file_location('_v5_answer_server', ANSWER_TOOLS / 'server.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def create_server(workspace):
    workspace = Path(workspace).resolve()
    brief = json.loads((workspace / 'build_brief.json').read_text())
    video_name = brief['video']
    server = _answer_server().create_server(workspace)
    for name in ANSWER_ONLY:
        try:
            server.remove_tool(name)
        except Exception:
            pass
    server._mcp_server.instructions = GUIDANCE
    from video import VideoInspector
    from video_evidence import EvidenceLedger
    inspector = VideoInspector(workspace)
    evidence = EvidenceLedger(inspector)
    builder = measure.Builder(workspace, video_name, deadline_epoch=brief.get('deadline_epoch'))
    cache = recipes.root_dir()

    @server.tool()
    def build_brief() -> dict:
        """The tool specs to build, with matching cached recipes and earlier failed attempts."""
        specs = []
        for s in brief['specs']:
            text = recipes.spec_text(s)
            specs.append(dict(s, cached_recipes=recipes.search(cache, text), earlier_failed_attempts=recipes.attempts(cache, text)))
        state = builder.state()
        return dict(video=video_name, specs=specs, submitted={k: v['verdict'] for k, v in state['verdicts'].items()},
                    guidance=GUIDANCE)

    @server.tool()
    def recipe_load(recipe_id: str) -> dict:
        """Code, spec, tool interface, default params and validation history of a cached recipe."""
        value = recipes.load(cache, recipe_id)
        return {k: value.get(k) for k in ('recipe_id', 'spec', 'tool', 'code', 'default_params', 'ratings')}

    @server.tool()
    def measure_run(spec_id: str, code: str, params: dict | None = None, start_frame: int | None = None,
                    end_frame: int | None = None, video_path: str | None = None, inputs: list[dict] | None = None) -> dict:
        """Run a tool script in the no-network sandbox on a span (at most 600 s) of the question video or of a
        segment (video_path), optionally reading specialist outputs (inputs). Returns run_id, status, output
        summary and the tail of stderr."""
        return builder.run(spec_id, code, params, start_frame, end_frame, video_path, inputs)

    @server.tool(structured_output=False)
    def measure_inspect(run_id: str, frame_indices: list[int], roi: list[int] | None = None, zoom: float = 2) -> list:
        """1..8 frames clean beside the same frames with this run's records drawn. Returns an inspection_id for
        measure_submit frame_checks."""
        run, value = builder.output(run_id)
        records = {r['frame_index']: r for r in value.get('records', [])}
        missing = [i for i in frame_indices if i not in records]
        if missing:
            raise ValueError(f'No record at frames {missing}; inspect frames the run covers')
        metadata, jpeg = render_predictions(inspector, run['video_path'], records, frame_indices, roi, zoom)
        metadata = evidence.register(run['video_path'], 'measure_inspect', dict(metadata, run_id=run_id), jpeg)
        builder.record_check(run_id, metadata['inspection_id'], frame_indices)
        return [json.dumps(dict(inspection_id=metadata['inspection_id'], run_id=run_id, frames=sorted(frame_indices),
                                records=[records[i] for i in sorted(frame_indices)])), Image(data=jpeg, format='jpeg')]

    @server.tool(structured_output=False)
    def measure_plot(run_id: str) -> list:
        """Plot of the run's series over frame index, with events marked."""
        run, value = builder.output(run_id)
        n = builder.info(run['video_path'])['frame_count']
        series = value.get('series', {})
        img = PILImage.new('RGB', (900, 120 + 160 * max(1, len(series))), 'white'); d = ImageDraw.Draw(img)
        for row, (name, points) in enumerate(sorted(series.items())):
            top = 20 + 160 * row
            d.text((10, top), name, fill='black'); d.rectangle([60, top, 880, top + 140], outline='#999')
            if points:
                vals = [v for _, v in points]; lo, hi = min(vals), max(vals); span = (hi - lo) or 1
                xy = [(60 + 820 * f / max(1, n - 1), top + 140 - 140 * (v - lo) / span) for f, v in points]
                d.line(xy, fill='#1f5fbf', width=2)
                d.text((10, top + 20), f'{hi:.3g}', fill='black'); d.text((10, top + 125), f'{lo:.3g}', fill='black')
        base = 20 + 160 * max(1, len(series))
        for e in value.get('events', []):
            x = 60 + 820 * e['frame_index'] / max(1, n - 1)
            d.line([(x, 20), (x, base)], fill='#c03030'); d.text((x + 2, base + 5), str(e.get('label', ''))[:12], fill='#c03030')
        d.text((60, base + 40), f'frames 0..{n - 1}; {len(value.get("events", []))} events', fill='black')
        buf = io.BytesIO(); img.save(buf, format='PNG')
        return [json.dumps(dict(run_id=run_id, series=sorted(series), events=len(value.get('events', [])))),
                Image(data=buf.getvalue(), format='png')]

    @server.tool()
    def measure_transform_test(run_id: str, transform: str, relation: str, field: str | None = None,
                               tolerance: float | None = None) -> dict:
        """For a run without specialist inputs: rerun its script on a transformed copy of its span
        (mirror_horizontal, drop_alternate_frames) and check a relation a correct output must satisfy
        (event_count_equal, x_mirrored, event_frames_halved, summary_equal)."""
        return builder.transform_test(run_id, transform, relation, field, tolerance)

    @server.tool()
    def measure_submit(spec_id: str, run_id: str, verdict: str, frame_checks: list[dict], test_ids: list[str],
                       tool_description: str = '', parameters_description: str = '', limitations: str = '',
                       reused_recipe_id: str | None = None) -> dict:
        """Final verdict for a spec's tool: frame_checks [{inspection_id, observation, agrees}], test_ids of
        transformation tests of this run, tool_description and parameters_description for the answering agent.
        useful/uncertain tools are saved to the research cache as recipes."""
        record = builder.submit(spec_id, run_id, verdict, frame_checks, test_ids, limitations, tool_description,
                                parameters_description)
        spec = builder.state()['specs'][spec_id]
        code = (builder.root / 'runs' / run_id / 'script.py').read_text()
        if cache is not None:
            info = builder.info(record['validated_on']['video_path'])
            if verdict in {'useful', 'uncertain'}:
                record['recipe_id'] = recipes.publish(cache, spec, code, record['params'], record, info,
                                                      reused_from=reused_recipe_id)
            else:
                recipes.publish_attempt(cache, spec, 'unusable: ' + limitations, info)
            state = builder.state(); state['verdicts'][spec_id] = record; builder.save(state)
        return dict(spec_id=spec_id, verdict=verdict, recipe_id=record.get('recipe_id'))

    @server.tool()
    def measure_give_up(spec_id: str, reason: str) -> dict:
        """Record that a spec's tool could not be built (kept as an attempt; nothing reaches the answering stage)."""
        state = builder.state()
        if spec_id not in state['specs']:
            raise ValueError('Unknown spec_id')
        state['verdicts'][spec_id] = dict(spec_id=spec_id, verdict='failed', limitations=str(reason))
        builder.save(state)
        if cache is not None:
            recipes.publish_attempt(cache, state['specs'][spec_id], 'gave up: ' + str(reason), builder.info())
        return dict(spec_id=spec_id, verdict='failed')

    return server


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workspace', type=Path, required=True)
    create_server(parser.parse_args().workspace).run(transport='stdio')
