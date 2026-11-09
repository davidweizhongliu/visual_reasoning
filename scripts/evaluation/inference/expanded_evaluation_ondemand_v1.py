"""ondemand_v1 answering stage: the v5 answering stage (expanded_evaluation_v5.py, agent_evaluation_v5.py: same prompt,
audit, sandbox) with the ondemand_v1 tool server (v5 tools + capability_request/status/acquire/run). The handoff is
empty (no research before answering); capabilities arrive during the session through the broker."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import expanded_evaluation_v5 as base  # noqa: E402

base.TOOL = base.ROOT / 'tools/video_mcp_ondemand_v1'
(base.TOOL / 'dsh_home' / 'sessions').mkdir(parents=True, exist_ok=True)   # gitignored; created per checkout

if __name__ == '__main__':
    base.main()
