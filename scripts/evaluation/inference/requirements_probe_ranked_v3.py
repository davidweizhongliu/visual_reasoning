"""Schema-v4 staged research entry point (v3: v2 research by the observations that decide the answer,
plus the hairline-evidence guidance; uses tools/video_mcp_probe_ranked_v3 and requirements_probe_v3),
sharing the probe execution lifecycle."""
from datetime import datetime
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
RANKED = ROOT / 'tools/video_mcp_probe_ranked_v3'
sys.path.insert(0, str(RANKED))
from ranked_report import GUIDANCE, validate_report, plans_markdown
import requirements_probe_v3 as base

_base_markdown = base.report_markdown
_base_run = base.run


def report_markdown(row, result):
    original = _base_markdown(row, result)
    return original.replace('## Video assessment',
        plans_markdown(result['report']) + '\n## Video assessment', 1)


def run(rows, dataset, out, workers, timeout):
    output = out / 'reports.jsonl'
    if output.exists():
        for line in output.read_text().splitlines():
            record = json.loads(line)
            if record['status'] == 'complete' and (record.get('schema_version') != 4 or record.get('probe_variant') != 'ranked'):
                raise ValueError('This TAG contains unranked/incompatible reports. Use a new TAG for the ranked probe.')
    return _base_run(rows, dataset, out, workers, timeout)


# Configure this process only. Original runner/server files and active jobs are unchanged.
base.PROBE = RANKED
base.GUIDANCE = GUIDANCE
base.validate_report = validate_report
base.report_markdown = report_markdown
base.run = run


if __name__ == '__main__':
    os.environ.setdefault('TAG', 'requirements_probe_ranked_v3_' + datetime.now().strftime('%Y%m%d_%H%M%S') + f'_{os.getpid()}')
    base.main()
