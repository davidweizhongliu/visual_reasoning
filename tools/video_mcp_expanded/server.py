"""Final answering tools: v2 source/SAM3/D4RT tools plus acquired model predictions."""
import argparse
import json
from pathlib import Path
import shared
from mcp.server.fastmcp import Image
from external_results import ExternalModels


def create_server(workspace, timeout=30, max_duration=600):
    server = shared.load('server').create_server(workspace, timeout, max_duration)
    # Research/acquisition/inference are completed upstream in this pipeline.
    for name in ('specialist_search','specialist_card','specialist_download','specialist_submit',
                 'specialist_status','specialist_results','model_repository_search','model_repository_files',
                 'model_repository_read','model_repository_follow','model_builder_submit',
                 'model_builder_status','model_builder_results'):
        server.remove_tool(name)
    external = ExternalModels(workspace)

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
    return server


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workspace', type=Path, default=Path.cwd())
    args = parser.parse_args()
    create_server(args.workspace).run(transport='stdio')
