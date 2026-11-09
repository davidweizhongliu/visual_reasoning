"""Final answering tools: v2 source/SAM3/D4RT tools plus acquired model predictions."""
import argparse
import json
from pathlib import Path
import shared
from mcp.server.fastmcp import Image
from external_results import (ExternalModels, model_tool_names, prepared_models_prompt, read_json,
                              usable_models)
from video_evidence import artifact_path
from reruns import ExternalReruns


def create_server(workspace, timeout=30, max_duration=None):
    server = shared.load('server').create_server(workspace, timeout, max_duration)
    # Model selection/setup is upstream; prepared adapters can rerun during QA.
    for name in ('specialist_search','specialist_card','specialist_download','specialist_submit',
                 'specialist_status','specialist_results','model_repository_search','model_repository_files',
                 'model_repository_read','model_repository_follow','model_builder_submit',
                 'model_builder_status','model_builder_results'):
        server.remove_tool(name)
    external = ExternalModels(workspace)
    reruns = ExternalReruns(workspace)

    @server.tool()
    def external_model_catalog(video_path: str) -> dict:
        """List selected external models, exact checkpoints, coverage, validation and blockers.
        Each usable prepared model also has dedicated model_<name>_query/_inspect tools (see prepared_models)."""
        return external.catalog(video_path)

    @server.tool()
    def external_model_query(video_path: str, model_id: str, start_frame: int = 0,
        end_frame: int | None = None, offset: int = 0, limit: int = 30) -> dict:
        """Read up to 100 predictions for a source-frame interval; follow next_offset.
        Predictions are hypotheses. This does not create evidence or interpolate missing frames.
        """
        return external.query(video_path, model_id, start_frame, end_frame, offset, limit)

    @server.tool(structured_output=False)
    def external_model_inspect(video_path: str, model_id: str, frame_indices: list[int],
        roi: list[int] | None = None, zoom: float = 2) -> list:
        """Show 1..8 frames clean beside the same frames with the model's predictions drawn,
        plus the prediction JSON. roi crops (source pixels); zoom magnifies. Returns
        inspection_ids usable in record_observation and the existing event/evidence ledger.
        Judge each drawn prediction against the clean panel: explain visible support,
        disagreement, occlusion and model limitations; proximity alone is not a contact.
        """
        return [item for metadata,jpeg in external.inspect(video_path, model_id, frame_indices, roi, zoom)
                for item in (json.dumps(metadata), Image(data=jpeg, format='jpeg'))]
    from events import EventLedger
    import actor_actions
    events = EventLedger(external.inspector, external.evidence)

    @server.tool(structured_output=False)
    def external_model_actor_series(video_path: str, model_id: str, point_xy: list[float] | None = None,
                                    point_frame: int | None = None, results_path: str | None = None,
                                    track_id: str | None = None, start_frame: int | None = None,
                                    end_frame: int | None = None) -> list:
        """START HERE to count actions by ONE person (strikes, throws, touches, steps) when a
        pose model (COCO skeletons) is available. Identify the person by a point on their body
        (point_xy [x,y] in source pixels at point_frame, where they are clearly separate from
        others); SAM3 then tracks them (about 1-2 minutes) - or pass an existing SAM3
        results_path and track_id. Each frame's skeleton is bound to that person's mask, so the
        pose model's own ids (which switch between bodies), merged boxes and left/right swaps
        do not matter; frames where the model missed the person's wrists become gap candidates
        instead of silent omissions. Returns a plot of wrist reach toward the nearest other
        person over the interval and candidates: peaks (a window can hold several quick
        actions, or none) and gaps. Review every candidate with external_model_actor_sheet and
        external_model_actor_review; use frame inspection to check candidates, not to replace them.
        """
        if (point_xy is None) == (results_path is None):
            raise ValueError('Give point_xy with point_frame (SAM3 is run for you), or results_path with track_id')
        if point_xy is not None:
            if point_frame is None:
                raise ValueError('point_xy needs point_frame')
            job = server.sam3_jobs.submit(video_path, None, point_xy, point_frame, 'actor', None, 0.5)
            if job['status'] in {'queued', 'running', 'unknown', 'building'}:
                job = server.sam3_jobs.wait_for_result(job['request_id'], max(server.sam3_wait_seconds, 1800))
            if job['status'] != 'complete' or not job.get('results_path'):
                return [json.dumps(dict(sam3=job, next_action='SAM3 has not completed. Wait with sam3_status, then call '
                                        'this tool with its results_path and track_id.'))]
            results_path = job['results_path']
            manifest = json.loads((Path(workspace) / results_path / 'manifest.json').read_text())
            tracks = [t['track_id'] for t in manifest.get('tracks', []) if t.get('track_id')]
            if not tracks:
                raise ValueError('SAM3 found no object at that point; choose a point on the person\'s torso')
            track_id = tracks[0]
        elif not track_id:
            raise ValueError('results_path needs track_id (from sam3_tracks)')
        summary, metadata, png = actor_actions.series(external.inspector, video_path, model_id,
            external.skeletons(video_path, model_id), results_path, track_id, start_frame, end_frame)
        metadata = external.evidence.register(video_path, 'external_model_actor_series', metadata, png)
        summary.update(inspection_id=metadata['inspection_id'], results_path=results_path)
        return [json.dumps(summary), Image(data=png, format='png')]

    @server.tool(structured_output=False)
    def external_model_actor_sheet(video_path: str, model_id: str, analysis_id: str, candidate_id: str,
                                   other_tracks: list[dict] | None = None) -> list:
        """One candidate from external_model_actor_series as dense tiles (~20 fps) in the identity
        view: the person tinted orange, other people you have SAM3 tracks for tinted in cool
        colours (other_tracks: [{results_path, track_id, label}], e.g. the opponent), every pose
        skeleton white, reach peaks marked. Returns a registered inspection_id for the review.
        """
        summary, metadata, jpeg = actor_actions.sheet(external.inspector, video_path, analysis_id, candidate_id,
                                                      external.skeletons(video_path, model_id), other_tracks)
        metadata = external.evidence.register(video_path, 'external_model_actor_sheet', metadata, jpeg)
        summary['inspection_id'] = metadata['inspection_id']
        return [json.dumps(summary), Image(data=jpeg, format='jpeg')]

    @server.tool(structured_output=False)
    def external_model_identity_view(video_path: str, model_id: str, tracks: list[dict], start_frame: int,
                                     end_frame: int, fps: float = 15) -> list:
        """Who moves which limb: frames of a window (up to 24 tiles, fps 2..30) with each SAM3 track
        tinted and labelled (tracks: 1..4 of {results_path, track_id, label}; the first is orange,
        the rest blue/green/purple/yellow) and the pose model's skeletons drawn in white on top.
        Use it wherever people overlap or act at the same moment. Registered inspection_id.
        """
        summary, metadata, jpeg = actor_actions.identity_view(external.inspector, video_path, tracks,
            external.skeletons(video_path, model_id), start_frame, end_frame, fps)
        metadata = external.evidence.register(video_path, 'external_model_identity_view', metadata, jpeg)
        summary['inspection_id'] = metadata['inspection_id']
        return [json.dumps(summary), Image(data=jpeg, format='jpeg')]

    @server.tool()
    def external_model_actor_review(video_path: str, analysis_id: str, inspection_id: str, verdicts: list[dict],
                                    actor: str, action: str, revision_reason: str = '') -> dict:
        """Verdicts for candidates shown on an external_model_actor_sheet inspection:
        {candidate_id, verdict: actions (with count 1..10) | none | other_person | unclear, note}.
        Each becomes an observation plus event rows (actor, action) in the event ledger; returns
        the running count and unreviewed candidates. Revisions need revision_reason.
        """
        return actor_actions.review(events, video_path, analysis_id, inspection_id, verdicts, actor, action,
                                    revision_reason)

    @server.tool()
    def external_model_submit(video_path: str, model_id: str, start_frame: int, end_frame: int,
        frame_step: int = 1, span_reason: str = '') -> dict:
        """Rerun a prepared specialized model on a source-frame interval (host GPU first, else Slurm).
        start_frame/end_frame are required: run the span this question needs, not the whole video by
        default. A run of more than 300 processed frames needs span_reason
        (why that much is needed). Reuses its checkpoint, adapter and environment; no downloads or installation.
        Select a model with rerun_available in the catalog. Identical requests reuse
        saved jobs/results. Poll external_model_status; completed runs return a new
        model_id for external_model_query/inspect. No ROI or adapter changes here.
        """
        return reruns.submit(video_path,model_id,start_frame,end_frame,frame_step,span_reason)

    @server.tool()
    def external_model_status(video_path: str, request_id: str, wait_seconds: float | None = None) -> dict:
        """Wait for a specialized-model rerun; never resubmits. Use 0 for a snapshot
        or omit for the configured blocking wait (six hours in the full pipeline).
        Explicit waits may not exceed VR_EXTERNAL_WAIT_SECONDS. Complete
        results return a model_id for query/inspect; queued jobs are not failures.
        """
        return reruns.status(video_path,request_id,wait_seconds)

    @server.tool()
    def external_model_logs(video_path: str, request_id: str, tail_bytes: int = 8000) -> dict:
        """Read bounded local-GPU/Slurm logs for this question's specialized-model rerun."""
        return reruns.logs(video_path,request_id,tail_bytes)

    register_prepared_model_tools(server, workspace, external)
    return server


def _video_for(workspace, source_sha256, cache={}):
    """The staged source video in the workspace (the one the manifest's hash names)."""
    from sam3_stage import file_sha256
    key = (str(workspace), source_sha256)
    if key not in cache:
        for path in sorted(Path(workspace).iterdir()):
            if (path.is_file() and not path.is_symlink() and path.suffix.lower() in {'.mp4', '.mov', '.mkv', '.avi', '.webm', '.m4v'}
                    and file_sha256(path) == source_sha256):
                cache[key] = path.name
                break
        else:
            raise ValueError('Staged source video not found; pass video_path')
    return cache[key]


def register_prepared_model_tools(server, workspace, external):
    """v2: one query and one inspect tool per usable prepared model (model_id bound), plus prepared_models.
    Registered at server start from the staged external_models.json; rerun results stay on the generic tools."""
    workspace = Path(workspace)
    path = artifact_path(workspace, 'external_models.json')
    manifest = read_json(path) if path.exists() else {'models': []}
    usable = usable_models(manifest)
    names = model_tool_names(usable)

    @server.tool()
    def prepared_models() -> dict:
        """List the prepared external models for this video: name, capability, what the outputs measure,
        covered frames, validation verdict, a summary of measured outputs and each model's dedicated tools."""
        listed = [dict(model_id=m['model_id'], model=m['model'], tools=[names[m['model_id']] + '_query',
                       names[m['model_id']] + '_inspect']) for m in usable]
        return dict(models=listed, summary=prepared_models_prompt(workspace) or 'No prepared external models.')

    for model in usable:
        stem, model_id = names[model['model_id']], model['model_id']
        capability = (model.get('repository') or {}).get('capability', 'unknown')
        measures = ' '.join(str(model.get('output_description', '')).split())[:400]
        span = f"frames {model['start_frame']}-{model['end_frame']} every {model['frame_step']}"
        verdict = (model.get('validation') or {}).get('verdict')

        def make(model_id=model_id, source=manifest['source_sha256']):
            def query(start_frame: int = 0, end_frame: int | None = None, offset: int = 0, limit: int = 30,
                      video_path: str | None = None) -> dict:
                return external.query(video_path or _video_for(workspace, source), model_id, start_frame,
                                      end_frame, offset, limit)

            def inspect(frame_indices: list[int], roi: list[int] | None = None, zoom: float = 2,
                        video_path: str | None = None) -> list:
                return [item for metadata, jpeg in external.inspect(video_path or _video_for(workspace, source),
                                                                     model_id, frame_indices, roi, zoom)
                        for item in (json.dumps(metadata), Image(data=jpeg, format='jpeg'))]
            return query, inspect

        query, inspect = make()
        about = (f"Prepared model {model['model']} (model_id {model_id}; capability {capability}; validation {verdict}; "
                 f"covered {span}). Its outputs measure: {measures}")
        server.add_tool(query, name=stem + '_query', description=(
            about + '\nRead up to 100 of its frame-indexed predictions in a source-frame interval; follow '
            'next_offset. Predictions are hypotheses, not source observations; no interpolation.'))
        server.add_tool(inspect, name=stem + '_inspect', structured_output=False, description=(
            about + '\nShow 1..8 of its processed frames clean beside the same frames with its predictions drawn, '
            'plus the JSON (roi crops in source pixels, zoom magnifies). Returns inspection_ids for '
            'record_observation and the event ledger. Judge each drawn prediction against the clean panel.'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workspace', type=Path, default=Path.cwd())
    args = parser.parse_args()
    create_server(args.workspace).run(transport='stdio')
