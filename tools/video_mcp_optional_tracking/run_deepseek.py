"""Launch the published harness with external video tools in the current workdir."""

import os
import shutil
import sys
from pathlib import Path


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    local_python = root / ".venv/bin/python"
    default_python = local_python if local_python.is_file() else root.parent / "video_mcp_d4rt/.venv/bin/python"
    python = Path(os.environ.get("VR_VIDEO_PYTHON", str(default_python)))
    if not python.is_file():
        raise SystemExit("Set VR_VIDEO_PYTHON to a Python with the MCP dependencies; see README.md")
    if not all(shutil.which(binary) for binary in ("ffmpeg", "ffprobe", "npx")):
        raise SystemExit("ffmpeg, ffprobe, and npx must be on PATH")
    env = dict(os.environ, VR_VIDEO_TOOL_DIR=str(root), VR_VIDEO_PYTHON=str(python))
    env.setdefault("DSH_HOME", str(root / ".dsh"))
    package = env.get("DSH_PACKAGE", "@deepseek-ai/dsh@0.1.5-rc.2")
    args = ["npx", "-y", package, "--profile", "headless",
            "--patch", str(root / "noweb.patch.yml"),
            "--patch", str(root / "deepseek.patch.yml"), *sys.argv[1:]]
    os.execvpe(args[0], args, env)
