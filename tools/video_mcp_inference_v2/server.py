"""Post-download MCP: repository instructions, source video and Slurm inference."""
import argparse
import json
from pathlib import Path

import bootstrap
from mcp.server.fastmcp import FastMCP, Image
from pydantic import BaseModel, ConfigDict, Field
from inference_stage import InferenceStage, GUIDANCE


class Citation(BaseModel):
    model_config = ConfigDict(extra='forbid')
    document_id: str
    quote: str = Field(min_length=8, max_length=3000)


from model_library import register_selected_library, configured


def create_server(workspace):
    stage = InferenceStage(workspace)
    research = stage.research
    server = FastMCP('video', instructions=GUIDANCE + (
        '\nFor already selected models, call model_library_recipes before repeating setup research. '
        'Cached documents and adapter recipes are dated references; verify the exact checkpoint and current input fit. '
        'An integration_attempt entry is an earlier UNFINISHED recipe with its last error: start from it and fix that error.'
        if configured() else ''))
    register_selected_library(server, research, stage.models)

    @server.tool()
    def inference_catalog() -> dict:
        """Read selected checkpoints, requirements, documents, configured interval and existing requests."""
        return stage.catalog()

    @server.tool()
    def video_info() -> dict:
        """Read provided input.mp4 dimensions, time conventions and frame count."""
        return stage.inspector.info('input.mp4')

    @server.tool(structured_output=False)
    def video_frames(frame_indices: list[int] | None = None, mode: str = 'overview', roi: list[int] | None = None) -> list:
        """Inspect clean source frames to understand input quality and integration requirements."""
        return [item for metadata, jpeg in stage.frames(frame_indices, mode, roi)
                for item in (json.dumps(metadata), Image(data=jpeg, format='jpeg'))]

    @server.tool()
    def model_repository_files(repository_id: str, path: str = '', recursive: bool = False) -> dict:
        """List pinned selected repository or documented dependency files."""
        return research.files(repository_id, path, recursive)

    @server.tool()
    def model_repository_read(repository_id: str, path: str) -> dict:
        """Read inference/setup implementation, README or model configuration at the pinned revision."""
        return research.read(repository_id, path)

    @server.tool()
    def model_repository_follow(document_id: str, url: str) -> dict:
        """Pin a GitHub/HF dependency explicitly linked from read documentation."""
        return research.follow(document_id, url)

    @server.tool()
    def documentation_read(document_id: str, url: str) -> dict:
        """Read a linked technical page; dataset and VSTAT restrictions remain enforced."""
        return research.documentation_read(document_id, url)

    @server.tool()
    def document_read(document_id: str, offset: int = 0, length: int = 4000) -> dict:
        """Read a bounded saved-document page; use next_offset for more."""
        return research.document_read(document_id, offset, length)

    @server.tool()
    def document_search(document_id: str, query: str, offset: int = 0, limit: int = 6) -> dict:
        """Search saved text for preprocessing, checkpoint loading or inference instructions."""
        return research.document_search(document_id, query, offset, limit)

    @server.tool()
    def document_links(document_id: str, offset: int = 0, limit: int = 10) -> dict:
        """List documented links without downloading more weights."""
        return research.document_links(document_id, offset, limit)

    @server.tool()
    def model_inference_submit(repository_id: str, adapter_code: str, integration_notes: str,
        citations: list[Citation], dependency_repository_ids: list[str] | None = None,
        packages: list[str] | None = None, editable_repositories: list[str] | None = None,
        requirement_files: list[dict] | None = None, requires_cuda: bool = False,
        environment: dict | None = None, input_requests: list[str] | None = None,
        start_frame: int | None = None, frame_step: int | None = None) -> dict:
        """Submit an adapter for ONE selected model using its verified cached weights.
        The adapter measures and describes; adapter_code that contains an answer option's
        text or asks a model which option/caption/answer is correct is rejected.
        See inference_catalog for the CLI, predictions.json contract and frame interval.
        With validation_frames > 0 the run covers a validation window of at most that many
        frames from start_frame (default: interval start) every frame_step frames; the
        answering agent reruns the prepared adapter on the spans it needs.
        Explain checkpoint compatibility, preprocessing, temporal alignment and output
        transforms, citing read instructions. Dependencies must be documentation-linked
        repositories; packages are PyPI names/version constraints, no URLs. Requirements
        are {repository_id,path}. No direct sbatch/bash commands or new checkpoint URLs.
        The adapter is smoke-tested locally on the first frames, and short full runs
        also finish locally; set requires_cuda only when the model cannot run on CPU
        (e.g. custom CUDA kernels).
        environment selects manager (uv/conda), python (e.g. "3.10"), optional
        conda_packages, channels, cuda_version, pip_indexes, and a conda YAML file
        {repository_id,path}. See inference_catalog for available environment backends.
        New environments are isolated; explicitly declare torch/numpy and other dependencies.
        input_requests lists completed request IDs from this workspace whose predictions
        this model consumes (e.g. a tracker's output): each is mounted read-only at
        /inputs/<request_id>/predictions.json and the adapter receives --inputs /inputs.
        """
        return stage.submit(repository_id, adapter_code, integration_notes,
            [c.model_dump() for c in citations], dependency_repository_ids, packages,
            editable_repositories, requirement_files, requires_cuda, environment=environment,
            input_requests=input_requests, start_frame=start_frame, frame_step=frame_step)

    @server.tool()
    def model_inference_status(request_id: str, wait_seconds: float = 30) -> dict:
        """Poll an existing Slurm request, waiting at most 30 seconds. Never resubmits."""
        return stage.jobs.status(request_id, wait_seconds)

    @server.tool()
    def model_inference_logs(request_id: str, tail_bytes: int = 8000) -> dict:
        """Read bounded build/inference logs for this workspace's submitted request."""
        return stage.logs(request_id, tail_bytes)

    @server.tool()
    def model_inference_results(request_id: str, offset: int = 0, limit: int = 20) -> dict:
        """Read paginated frame-indexed predictions after completion and hash checks."""
        return stage.results(request_id, offset, limit)

    @server.tool(structured_output=False)
    def model_inference_inspect(request_id: str, frame_indices: list[int], roi: list[int] | None = None,
                                zoom: float = 2) -> list:
        """Show 1..8 processed frames clean beside the same frames with the predictions drawn
        (boxes, points, skeletons, lines; colour per model track id), plus the JSON.
        roi crops (source pixels) and zoom magnifies. Inspect easy and difficult samples
        across the interval. Returned inspection IDs support validation; a drawn
        prediction is still a hypothesis, judge it against the clean panel.
        """
        return [item for metadata, jpeg in stage.inspect(request_id, frame_indices, roi, zoom)
                for item in (json.dumps(metadata), Image(data=jpeg, format='jpeg'))]

    @server.tool()
    def model_inference_validate(request_id: str, verdict: str, observations: str,
        limitations: str, inspection_ids: list[str]) -> dict:
        """Save useful/uncertain/unusable assessment after inspecting at least three frames.
        Describe concrete visible agreement/errors and remaining limitations. This is
        a sampled agent assessment, never a ground-truth accuracy measurement.
        """
        return stage.validation(request_id, verdict, observations, limitations, inspection_ids)

    @server.tool()
    def model_inference_blocked(repository_id: str, reason: str, next_action: str) -> dict:
        """Record a concrete integration blocker. Pending GPU jobs must still be awaited."""
        return stage.blocked(repository_id, reason, next_action)

    @server.tool()
    def submit_inference_report() -> dict:
        """Validate every selected model's result/blocker and write human-readable JSON."""
        return stage.report()

    return server


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workspace', type=Path, required=True)
    create_server(parser.parse_args().workspace).run(transport='stdio')
