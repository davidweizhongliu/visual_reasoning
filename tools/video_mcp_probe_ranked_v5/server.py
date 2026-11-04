"""Isolated ranked probe server; documentation and inspection only."""
import argparse
import json
from pathlib import Path

from ranked_report import GUIDANCE, CATALOG, ProbeReport, save_report
# The staged research checks (research_workflow -> report.validate_assessment) validate current_tools against the
# base inventory; extend it in this server's process with the answering agent's own capabilities (the ranked_report
# CATALOG), so a draft that lists them is not rejected. Process-local: other runs are unaffected.
import report as _base_report  # noqa: E402
_base_report.CATALOG.update({k: v for k, v in CATALOG.items() if k not in _base_report.CATALOG})
from mcp.server.fastmcp import FastMCP, Image
from video import VideoInspector
from video_evidence import EvidenceLedger
from sam3_jobs import write_json
from research import ProbeResearch, CAPABILITIES
from ranked_report import DOMAIN_SEARCH   # v5: free-text domains (presets not shown)
import footage as _footage  # noqa: E402
from web_research import register_web_tools, RESEARCH_POLICY_VERSION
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
        """Read the current capability inventory and free-text domain search policy."""
        return {'current_tools': CATALOG, 'capabilities': CAPABILITIES, 'domain_search': DOMAIN_SEARCH,
                'footage_types': _footage.all_types(),
                'report_schema_version': 4, 'workflow_version': WORKFLOW_VERSION, 'max_shortlisted_models': 3, 'quality_policy_version': QUALITY_POLICY_VERSION, 'research_policy_version': RESEARCH_POLICY_VERSION,
                'policy': 'Rank future tests per requirement. Only inspection/documentation research executes. No downloads/install/inference/answers.',
                'training_evidence': training_evidence()}

    @server.tool()
    def footage_type_create(name: str, definition: str, why_no_existing_fits: str) -> dict:
        """Create a footage type when none in probe_catalog.footage_types fits this video: name in snake_case
        (how the footage is filmed or produced, e.g. dashcam_driving), a definition of such footage, and which
        existing types come closest and why they do not fit. Kept in the research cache for later research."""
        return _footage.create_type(name, definition, why_no_existing_fits)

    import sys as _sys
    _sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'video_mcp_build_v2'))
    import recipes as _recipes

    @server.tool()
    def custom_recipe_search(query: str) -> dict:
        """Cached measurement scripts (built and validated on earlier videos) whose spec matches the query,
        with validation counts and footage, plus earlier failed build attempts. For build_custom_measurement:
        name a matching recipe in measurement_spec.recipe_hint; the build stage reruns and revalidates it."""
        root = _recipes.root_dir()
        return dict(recipes=_recipes.search(root, query), failed_attempts=_recipes.attempts(root, query),
                    note='Recipes are approaches that validated on other footage, not results for this video.')

    @server.tool()
    def video_info() -> dict:
        """Read provided input.mp4 metadata; only this video is accessible."""
        return inspector.info('input.mp4')

    @server.tool(structured_output=False)
    def video_frames(mode: str = 'overview', start_seconds: float = 0,
                     end_seconds: float | None = None, count: int | None = None,
                     frame_indices: list[int] | None = None, roi: list[int] | None = None,
                     tile_width: int = 640) -> list:
        """Inspect overview/sequence frames or exact indices (max 48), with native-pixel ROI.
        Inspect a full overview and difficult sequence/crop without counting answer events.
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
        Discovery order is not a suitability ranking.
        """
        return research.search(capability, domain, source, limit)

    @server.tool()
    def model_repository_files(repository_id: str, path: str = '', recursive: bool = False) -> dict:
        """List pinned repository paths without downloading models or tools."""
        return research.files(repository_id, path, recursive)

    @server.tool()
    def model_repository_read(repository_id: str, path: str) -> dict:
        """Read bounded pinned technical text for citations. No weights or archives."""
        return research.read(repository_id, path)

    @server.tool()
    def model_repository_follow(document_id: str, url: str) -> dict:
        """Discover a GitHub/HF repository explicitly linked by a previously read document."""
        return research.follow(document_id, url)

    @server.tool()
    def submit_probe_report(report: ProbeReport | None = None) -> dict:
        """Submit evidence-backed assessments and one ranked testing plan per requirement.
        Choose a first candidate, ordered fallbacks and separate complements, or explicitly
        use current tools/report no suitable candidate. No answer fields are allowed.
        Enforces cited quality evidence for all external selections, including complements.
        Omit report to validate the saved draft. On rejection, use probe_report_patch
        for small corrections and resubmit without the full report.
        Published performance is not validation on this video.
        """
        return draft.submit(report)

    return server


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workspace', type=Path, required=True)
    create_server(parser.parse_args().workspace).run(transport='stdio')
