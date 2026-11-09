"""Ask / get / use report for an expanding-harness run (v4/v5 per-question folders).

For each question folder results/expanded/agent_traces/<base>/q<N>/ it reads what the stages wrote and answers three
questions, then the result:
  ASK  what research asked for: deciding observations left to the eye vs needing a specialised measurement, and the
       plan per requirement (models to test, tools to build, current tools, nothing).
  GET  what the pipeline delivered: models downloaded, models run and rated (useful/uncertain/unusable), tools built
       and validated.
  USE  what the answering agent did with them: built tools run/inspected/dismissed, acquired models queried/inspected,
       reruns submitted/withdrawn, SAM3/D4RT use, frame viewing, shell calls.
  RESULT  prediction, gold, correct (from the graded predictions), or the error when no answer was accepted.

"first gap" is a heuristic for wrong or unanswered questions - the earliest link that did not hold - to direct the
trace review, not a verdict:
  ask: research left every deciding observation to the eye and prepared nothing
  get: something was asked for but nothing usable arrived (no useful/uncertain model or tool)
  use: something usable arrived but the answering agent neither ran/inspected nor dismissed it
  answer: the pipeline produced no accepted answer
  after use: everything prepared was used; the error is in the tool output or the reasoning (review the trace)
Operator-side only: reads gold from graded files; agents never see this script's output.

  python scripts/evaluation/ask_get_use.py results/expanded/agent_traces/<base> [--json out.json]
"""
import argparse
import collections
import glob
import json
from pathlib import Path
import re


def rows(path):
    """A JSON list, a JSON object or JSON lines; returns a list."""
    path = Path(path)
    if not path.exists():
        return []
    text = path.read_text()
    try:
        value = json.loads(text)
        return value if isinstance(value, list) else [value]
    except ValueError:
        return [json.loads(line) for line in text.splitlines() if line.strip()]


def last(path):
    found = rows(path)
    return found[-1] if found else {}


def answer_dir(q):
    found = sorted(Path(q, 'answer').glob('[0-9][0-9][0-9][0-9]_*'))
    return found[-1] if found else None


def tool_calls(trace):
    counts = collections.Counter()
    path = trace / 'transcript.txt' if trace else None
    if path and path.exists():
        for line in path.read_text(errors='replace').splitlines():
            m = re.match(r'^--- tool/call: (\S+)', line)
            if m:
                counts[m.group(1).replace('mcp__video__', '')] += 1
    return counts


def repo(candidate):
    return candidate.get('repository_id') if isinstance(candidate, dict) else candidate


def question(q):
    q = Path(q)
    out = dict(question=q.name)
    report = last(q / 'research/reports.jsonl').get('report') or {}
    observations = report.get('deciding_observations') or []
    plans = report.get('requirement_plans') or []
    out['ask'] = dict(
        observations=len(observations),
        eye_only=sum(o.get('measured_best_by') == 'answering_agent_frames' for o in observations),
        specialised=sum(o.get('measured_best_by') == 'specialised_model' for o in observations),
        plans=dict(collections.Counter(p.get('status') for p in plans)),
        models_requested=len({repo(c) for p in plans for c in [p.get('first_candidate'), *(p.get('fallback_candidates') or [])] if c}
                             | {t.get('repository_id') for p in plans for t in (p.get('complementary_tools') or []) if t.get('repository_id')}),
        tools_requested=sum(p.get('status') == 'build_custom_measurement' for p in plans))
    downloads = last(q / 'downloads/downloads.json')
    inference = last(q / 'inference/inference.json')
    builds = last(q / 'builds/builds.json')
    verdicts = collections.Counter((m.get('validation') or {}).get('verdict') or m.get('status')
                                   for m in inference.get('models') or [])
    tools = collections.Counter(t.get('verdict') or t.get('status') for t in builds.get('tools') or [])
    out['get'] = dict(
        downloaded=sum(m.get('status') == 'complete' for m in downloads.get('models') or []),
        download_status=downloads.get('status'),
        models=dict(verdicts), inference_status=inference.get('status'),
        tools=dict(tools), build_status=builds.get('status'))
    trace = answer_dir(q)
    calls = tool_calls(trace)
    evidence = json.loads((trace / 'video_evidence.json').read_text()) if trace and (trace / 'video_evidence.json').exists() else {}
    inspected = collections.Counter(i.get('tool') for i in (evidence.get('inspections') or {}).values())
    out['use'] = dict(
        built_tool_runs=calls['built_tool_run'], built_tool_inspections=inspected['built_tool_inspect'],
        built_tool_dismissals=calls['built_tool_dismiss'],
        model_queries=calls['external_model_query'], model_inspections=inspected['external_model_inspect'],
        reruns=calls['external_model_submit'], reruns_withdrawn=calls['external_model_withdraw'],
        sam3=sum(n for k, n in calls.items() if k.startswith('sam3_')),
        d4rt=sum(n for k, n in calls.items() if k.startswith('d4rt_')),
        frame_views=sum(n for k, n in calls.items() if k.startswith('video_')) + calls['read_image'],
        shell=calls['bash'])
    strict = [f for f in glob.glob(str(q / 'answer/*_graded.jsonl')) if 'lmms' not in Path(f).name]
    raw = [f for f in glob.glob(str(q / 'answer/agent_predictions_*.jsonl')) if 'graded' not in Path(f).name]
    record = last(strict[0]) if strict else (last(raw[0]) if raw else {})
    stages = (last(q / 'pipeline.json').get('stages') or {})
    running = next((s for s, v in stages.items() if v.get('status') == 'running'), None)
    out['result'] = dict(prediction=record.get('prediction'), gold=record.get('answer'), correct=record.get('correct'),
                         error=(record.get('error') or '')[:160] or None, running=running)
    out['first_gap'] = first_gap(out)
    return out


def first_gap(o):
    if o['result']['correct'] in (True, 'True') or o['result']['running']:
        return ''
    if o['result']['prediction'] in (None, ''):
        return 'answer'
    ask, get, use = o['ask'], o['get'], o['use']
    if not ask['specialised'] and not ask['models_requested'] and not ask['tools_requested']:
        return 'ask'
    usable_models = sum(n for v, n in get['models'].items() if v in ('useful', 'uncertain'))
    usable_tools = sum(n for v, n in get['tools'].items() if v in ('useful', 'uncertain'))
    if not usable_models and not usable_tools:
        return 'get'
    used = (use['built_tool_inspections'] or use['built_tool_dismissals'] if usable_tools else True) and \
           (use['model_inspections'] or use['model_queries'] if usable_models else True)
    return 'use' if not used else 'after use'


def table(results):
    lines = ['| Q | ask (eye/specialised; plans) | get (models; tools) | use (tools run/inspected/dismissed; models '
             'queried/inspected; reruns; SAM3/D4RT; frames; shell) | result | first gap |',
             '|---|---|---|---|---|---|']
    for o in results:
        a, g, u, r = o['ask'], o['get'], o['use'], o['result']
        plans = ', '.join(f'{k} {v}' for k, v in sorted(a['plans'].items(), key=lambda kv: str(kv[0]))) or 'none'
        got = (f"models {g['models'] or '-'}; tools {g['tools'] or '-'}")
        withdrawn = f" ({u['reruns_withdrawn']} withdrawn)" if u['reruns_withdrawn'] else ''
        used = (f"{u['built_tool_runs']}/{u['built_tool_inspections']}/{u['built_tool_dismissals']}; "
                f"{u['model_queries']}/{u['model_inspections']}; {u['reruns']}{withdrawn}; "
                f"{u['sam3']}/{u['d4rt']}; {u['frame_views']}; {u['shell']}")
        if r['running']:
            res = f"running ({r['running']})"
        elif r['correct'] in (True, 'True'):
            res = f"{r['prediction']} ✓"
        elif r['prediction'] in (None, ''):
            res = 'no answer'
        else:
            res = f"{r['prediction']} ✗ (gold {r['gold']})"
        lines.append(f"| {o['question']} | {a['eye_only']}/{a['specialised']}; {plans} | {got} | {used} | {res} | "
                     f"{o['first_gap']} |")
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('run', type=Path, help='results/expanded/agent_traces/<base>')
    parser.add_argument('--json', type=Path)
    args = parser.parse_args()
    folders = sorted((p for p in args.run.glob('q[0-9]*') if p.is_dir()), key=lambda p: int(p.name[1:]))
    results = [question(q) for q in folders]
    print(table(results))
    gaps = collections.Counter(o['first_gap'] for o in results if o['first_gap'])
    print('\nfirst gaps: ' + (', '.join(f'{k} {v}' for k, v in gaps.most_common()) or 'none'))
    if args.json:
        args.json.write_text(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
