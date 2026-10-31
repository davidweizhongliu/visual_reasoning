"""Combine per-question expanded pipeline runs (<base>_q<index>) into one graded run.

With --root DIR (a run folder from a launcher using expanded_pipeline.py --root), the questions
are DIR/q<index>/ and the combined predictions and grades are written in DIR itself.

Writes results/expanded/agent_traces/deepseek_<base>/agent_predictions_deepseek_<base>.jsonl
with one row per answered question, plus sources.json naming each row's run, then
runs the strict and MRA graders on it. Traces stay in the per-question run folders.
Missing or unfinished questions are listed, never filled in.
"""
import argparse
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[3]
EVAL = ROOT / 'scripts/evaluation'
TRACES = EVAL / 'results/expanded/agent_traces'
PYTHON = ROOT / 'tools/video_mcp_v2/.venv/bin/python'


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--base', help='Base tag used by the per-question launcher')
    parser.add_argument('--root', type=Path, help='Run folder holding q<index>/ pipelines')
    args = parser.parse_args()
    if bool(args.base) == bool(args.root):
        parser.error('Give exactly one of --base or --root')
    if args.root:
        args.root = args.root.resolve()
        args.base = args.root.name
        parent, pattern = args.root, re.compile(r'q(\d+)$')
    else:
        parent, pattern = TRACES, re.compile(re.escape('deepseek_' + args.base) + r'_q(\d+)$')
    rows, sources, missing = [], {}, []
    for folder in sorted(parent.iterdir(), key=lambda p: p.name):
        match = pattern.fullmatch(folder.name)
        if not match: continue
        index = int(match.group(1))
        found_files = sorted((folder / 'answer').glob('agent_predictions_*.jsonl')) if args.root else []
        path = next((f for f in found_files if 'graded' not in f.name), None) or folder / f'agent_predictions_{folder.name}.jsonl'
        found = [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []
        found = [r for r in found if r.get('index') == index]
        if not found:
            missing.append(index); continue
        rows.append(found[-1])
        sources[index] = folder.name
    if not rows:
        raise SystemExit(f'No answered questions found for base {args.base!r}')
    out = args.root or TRACES / f'deepseek_{args.base}'
    out.mkdir(exist_ok=True)
    predictions = out / f'agent_predictions_deepseek_{args.base}.jsonl'
    rows.sort(key=lambda r: r['index'])
    predictions.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    (out / 'sources.json').write_text(json.dumps(dict(base=args.base, runs=sources, unanswered=sorted(missing)), indent=2) + '\n')
    print(f'Combined {len(rows)} answered questions into {predictions}')
    if missing:
        print('Not answered yet (resume the launcher):', ', '.join(f'q{i}' for i in sorted(missing)))
    for script in ('grade.py', 'grade_lmms_eval.py'):
        subprocess.run([str(PYTHON), str(EVAL / 'grading' / script), str(predictions)], cwd=ROOT, check=True)


if __name__ == '__main__':
    main()
