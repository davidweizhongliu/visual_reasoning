"""Separate MCP allowlist for requirements research. No inference/build tools."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'video_mcp_v2'))
from mcp.server.fastmcp import FastMCP, Image
from video import VideoInspector
from video_evidence import EvidenceLedger
from sam3_jobs import write_json
from research import ProbeResearch, CAPABILITIES, DOMAINS, DOMAIN_SEARCH
from web_research import register_web_tools, RESEARCH_POLICY_VERSION
from report import GUIDANCE, CATALOG, ProbeReport, save_report
from report_draft import ReportDraft, register_draft_tools
from model_quality import QUALITY_POLICY_VERSION
from research_workflow import ResearchWorkflow, register_workflow_tools, WORKFLOW_VERSION
from candidate_queue import register_candidate_tools
from model_library import register_probe_library, configured, training_evidence, GUIDANCE as CACHE_GUIDANCE


def create_server(workspace):
    workspace = Path(workspace).resolve()
    inspector = VideoInspector(workspace)
    evidence = EvidenceLedger(inspector)
    research = ProbeResearch(workspace)
    research.workflow = ResearchWorkflow(workspace)
    server = FastMCP('video', instructions=GUIDANCE + (CACHE_GUIDANCE if configured() else ''))
    register_web_tools(server, research)
    register_workflow_tools(server, workspace)
    register_candidate_tools(server, workspace)
    register_probe_library(server, workspace, research)
    draft = ReportDraft(workspace, ProbeReport, save_report)
    register_draft_tools(server, draft)

    @server.tool()
    def probe_catalog() -> dict:
        """Read the capability inventory and free-text domain search policy."""
        return {'report_schema_version': 4, 'workflow_version': WORKFLOW_VERSION, 'max_shortlisted_models': 3, 'quality_policy_version': QUALITY_POLICY_VERSION, 'research_policy_version': RESEARCH_POLICY_VERSION, 'current_tools': CATALOG, 'capabilities': CAPABILITIES, 'domains': DOMAINS, 'domain_search': DOMAIN_SEARCH,
                'policy': 'Only source inspection and documentation research execute in this mode. No model downloads/install/inference/answer tools.',
                'training_evidence': training_evidence()}

    @server.tool()
    def video_info() -> dict:
        """Read provided input.mp4 metadata; only this video is accessible."""
        return inspector.info('input.mp4')

    @server.tool(structured_output=False)
    def video_frames(mode: str = 'overview', start_seconds: float = 0,
                     end_seconds: float | None = None, count: int | None = None,
                     frame_indices: list[int] | None = None, roi: list[int] | None = None,
                     tile_width: int = 640) -> list:
        """Inspect input.mp4 overview/sequence frames or exact indices (max 48), with native-pixel ROI.
        Use a full overview then a representative difficult sequence or crop. Diagnose
        visibility and information needs; do not enumerate the answer's events.
        """
        pages = inspector.inspect_frames('input.mp4', mode=mode, start_seconds=start_seconds,
            end_seconds=end_seconds, count=count, frame_indices=frame_indices, roi=roi, tile_width=tile_width)
        content = []; frames = []
        for metadata, jpeg in pages:
            metadata = evidence.register('input.mp4', 'video_frames', metadata, jpeg)
            frames.extend(f['frame_index'] for f in metadata['frames'])
            content.extend([json.dumps(metadata), Image(data=jpeg, format='jpeg')])
        path = workspace / 'probe_inspections.json'
        audit = json.loads(path.read_text()) if path.exists() else {'overview': False, 'detail': False}
        n = inspector.info('input.mp4')['frame_count']
        bins = {min(2, i * 3 // n) for i in frames}
        audit['overview'] |= mode == 'overview' and roi is None and bins == {0, 1, 2}
        audit['detail'] |= roi is not None or (mode == 'sequence' and len(frames) >= min(n, 3))
        write_json(path, audit)
        return content

    @server.tool()
    def model_repository_search(capability: str, domain: str = '', source: str = 'both', limit: int = 4) -> dict:
        """Search GitHub/HF using a catalog capability and optional free-text domain (max 200 chars).
        domain is a catalog domains preset key or free text from source inspection.
        Dataset, question, video-ID, answer and blocked-URL lookups remain prohibited.
        Search results establish neither suitability nor training domain.
        Use web_search for task-specific queries beyond the catalog; broaden if sparse.
        """
        return research.search(capability, domain, source, limit)

    @server.tool()
    def model_repository_files(repository_id: str, path: str = '', recursive: bool = False) -> dict:
        """List pinned repository paths without downloading models or tools."""
        return research.files(repository_id, path, recursive)

    @server.tool()
    def model_repository_read(repository_id: str, path: str) -> dict:
        """Read bounded pinned technical text and retain it for citation verification. No weights or archives."""
        return research.read(repository_id, path)

    @server.tool()
    def model_repository_follow(document_id: str, url: str) -> dict:
        """Discover a GitHub/HF model repository explicitly linked from a previously read document."""
        return research.follow(document_id, url)

    @server.tool()
    def submit_probe_report(report: ProbeReport | None = None) -> dict:
        """Save the requirements/tool-suitability report without an answer. All fields required;
        use explicit unknowns, not fabricated suitability. Cite inspected video and exact
        repository text. Uncertain/missing capabilities require attempted research.
        This enforces structure, provenance and documented quality requirements.
        Omit report to validate the saved draft. Failed validation retains the draft;
        use probe_report_patch for small corrections instead of resending everything.
        It cannot certify semantic judgments or performance on this video.
        """
        return draft.submit(report)

    return server


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--workspace', type=Path, required=True)
    create_server(parser.parse_args().workspace).run(transport='stdio')
