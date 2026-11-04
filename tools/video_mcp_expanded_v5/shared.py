"""Load existing v2 components without editing the running inference implementation."""
import importlib.util
from pathlib import Path
import sys

V2 = Path(__file__).resolve().parents[1] / 'video_mcp_v2'
if str(V2) not in sys.path: sys.path.append(str(V2))


def load(name):
    key = '_expanded_shared_' + name
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, V2 / (name + '.py'))
        module = importlib.util.module_from_spec(spec)
        sys.modules[key] = module
        spec.loader.exec_module(module)
    return sys.modules[key]
