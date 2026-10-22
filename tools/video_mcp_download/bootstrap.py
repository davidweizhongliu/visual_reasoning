"""Use the existing video-tool environment without modifying probe imports."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
for directory in ('video_mcp_v2', 'video_mcp_probe'):
    sys.path.append(str(ROOT / 'tools' / directory))
