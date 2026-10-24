"""Final answering tools: v2 source/SAM3/D4RT tools plus acquired model predictions."""
import argparse
import json
from pathlib import Path
import shared
from mcp.server.fastmcp import Image
from external_results import ExternalModels
from reruns import ExternalReruns


def create_server(workspace, timeout=30, max_duration=600):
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
        """List selected external models, exact checkpoints, coverage, validation and blockers."""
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
        roi: list[int] | None = None) -> list:
        """Compare 1..8 predictions with clean source images. Returns inspection_ids usable
        in record_observation and the existing event/evidence ledger. Explain visible support,
        disagreement, occlusion and model limitations; proximity alone is not a contact.
        """
        return [item for metadata,jpeg in external.inspect(video_path, model_id, frame_indices, roi)
                for item in (json.dumps(metadata), Image(data=jpeg, format='jpeg'))]
    @server.tool()
    def external_model_submit(video_path: str, model_id: str, start_frame: int = 0,
        end_frame: int | None = None, frame_step: int = 1) -> dict:
        """Rerun a prepared specialized model on a source-frame interval via Slurm.
        Reuses its checkpoint, adapter and environment; no downloads or installation.
        Select a model with rerun_available in the catalog. Identical requests reuse
        saved jobs/results. Poll external_model_status; completed runs return a new
        model_id for external_model_query/inspect. No ROI or adapter changes here.
        """
        return reruns.submit(video_path,model_id,start_frame,end_frame,frame_step)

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
        """Read bounded Slurm logs for this question's specialized-model rerun."""
        return reruns.logs(video_path,request_id,tail_bytes)

    return server


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workspace', type=Path, default=Path.cwd())
    args = parser.parse_args()
    create_server(args.workspace).run(transport='stdio')
