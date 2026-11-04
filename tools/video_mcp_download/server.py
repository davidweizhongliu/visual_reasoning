"""Isolated post-probe MCP: read model instructions and acquire weights only."""
import argparse
from pathlib import Path

import bootstrap  # noqa: F401
from mcp.server.fastmcp import FastMCP
from acquisition import Artifact, Downloads, GUIDANCE, License


from model_library import register_selected_library, configured


def create_server(workspace):
    downloads = Downloads(Path(workspace).resolve())
    research = downloads.research
    server = FastMCP('video', instructions=GUIDANCE + (
        '\nFor already selected models, call model_library_recipes before repeating setup research. '
        'Cached documents and adapter recipes are dated references; verify the exact checkpoint and current input fit.'
        if configured() else ''))
    register_selected_library(server, research, downloads.selected)

    @server.tool()
    def download_catalog() -> dict:
        """Read selected model names/requirements, saved documents and shared storage capacity."""
        return downloads.catalog()

    @server.tool()
    def model_repository_files(repository_id: str, path: str = '', recursive: bool = False) -> dict:
        """List files in a pinned selected repository or its documented dependency."""
        return research.files(repository_id, path, recursive)

    @server.tool()
    def model_repository_read(repository_id: str, path: str) -> dict:
        """Read pinned README, model zoo, config or download script as documentation."""
        return research.read(repository_id, path)

    @server.tool()
    def model_repository_follow(document_id: str, url: str) -> dict:
        """Pin a GitHub/HF dependency explicitly linked by selected model documentation."""
        return research.follow(document_id, url)

    @server.tool()
    def model_repository_follow_id(document_id: str, model_id: str) -> dict:
        """Pin a Hugging Face model that selected code/docs load by id rather than link (e.g. a
        text encoder in from_pretrained("bert-base-uncased")). The id must appear quoted, or be
        composed from a quoted owner-prefix template and quoted model name in that same document.
        The Hub must confirm it exists. Then plan its files at the pinned revision for offline use."""
        return research.follow_model_id(document_id, model_id)

    @server.tool()
    def documentation_read(document_id: str, url: str) -> dict:
        """Follow a documented technical-page link; datasets and arbitrary URLs stay blocked."""
        return research.documentation_read(document_id, url)

    @server.tool()
    def document_read(document_id: str, offset: int = 0, length: int = 4000) -> dict:
        """Read a bounded portion of saved documentation. Follow next_offset for more."""
        return research.document_read(document_id, offset, length)

    @server.tool()
    def document_search(document_id: str, query: str, offset: int = 0, limit: int = 6) -> dict:
        """Search saved documentation for checkpoint names, download instructions or table rows."""
        return research.document_search(document_id, query, offset, limit)

    @server.tool()
    def document_links(document_id: str, offset: int = 0, limit: int = 10) -> dict:
        """List documented links including weights; no network request or download occurs."""
        return research.document_links(document_id, offset, limit)

    @server.tool()
    def model_repository_releases(repository_id: str = '', document_id: str = '', url: str = '') -> dict:
        """List GitHub release assets (exact URLs, sizes, SHA-256) as citable documentation.
        Pass a selected repository_id, or a document_id plus any github.com link into a
        repository that occurs in that document (e.g. a separate assets repository)."""
        return research.releases(repository_id, document_id, url)

    @server.tool()
    def documentation_drive_folder(document_id: str, url: str) -> dict:
        """List file-level links of a public Google Drive folder linked by a read document."""
        return research.drive_folder(document_id, url)

    @server.tool()
    def model_download_code_only(repository_id: str, document_id: str, quote: str, explanation: str) -> dict:
        """Record a selected method that needs no downloaded weights, quoting its documentation verbatim.
        Use only when the documentation says so; missing required weights are a blocker instead."""
        return downloads.code_only(repository_id, document_id, quote, explanation)

    @server.tool()
    def model_download_plan(repository_id: str, checkpoint: str, rationale: str,
                            artifacts: list[Artifact], licenses: list[License]) -> dict:
        """Save a documented checkpoint plan before downloading.
        Choose the exact variant matching the probe's requirements. Each file needs
        its documented basename, role, purpose and a verbatim source quote. Use an
        exact document URL, a URL composed from a directory link, checkpoint name and extension
        in that same document, OR source_repository_id/path for pinned repository files.
        Composed URLs must pass an existence check; pieces from different documents are refused.
        Expected SHA-256 is optional; never invent a checksum. No shell commands.
        licenses: the license(s) permitting use of these files, each quoted verbatim
        from a read document, with what it covers (code, weights, which files).
        """
        return downloads.plan(repository_id, checkpoint, rationale,
                              [a.model_dump() for a in artifacts], [x.model_dump() for x in licenses])

    @server.tool()
    def model_download_start(plan_id: str) -> dict:
        """Start a saved plan asynchronously. Reuses verified cache; polls required."""
        return downloads.start(plan_id)

    @server.tool()
    def model_download_status(plan_id: str, wait_seconds: float = 20) -> dict:
        """Wait up to 20 seconds and return progress, errors or verified local files."""
        return downloads.status(plan_id, wait_seconds)

    @server.tool()
    def model_download_blocked(repository_id: str, reason: str, next_action: str) -> dict:
        """Record an unresolved access/quota/documentation blocker without claiming success."""
        return downloads.blocked(repository_id, reason, next_action)

    @server.tool()
    def submit_download_report() -> dict:
        """Validate every selected model's downloaded files or explicit blocker and save JSON."""
        result = downloads.submit()
        return dict(status=result['status'], report='download_report.json',
                    models=[dict(model=m['model'], status=m['status']) for m in result['models']],
                    note=result['note'])

    return server


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workspace', type=Path, required=True)
    create_server(parser.parse_args().workspace).run(transport='stdio')
