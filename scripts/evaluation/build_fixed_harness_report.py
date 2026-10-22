"""Regrade saved runs locally and build a portable HTML/Markdown question audit.

No model calls. Runs the repository's two graders on temporary copies, preserving
the original predictions and grading artifacts. The HTML has no external assets.
"""
import argparse
from collections import Counter
import csv
from datetime import datetime
from hashlib import sha256
from html import escape
import json
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
from zoneinfo import ZoneInfo

EVAL = Path(__file__).resolve().parent
ASTRA = EVAL / 'results/astra_results/agent_predictions_astra.jsonl'
BASELINE = EVAL / 'results/deepseek_results/agent_predictions_deepseek.jsonl'
CURRENT = EVAL / ('results/fable_all_optional_tracking/'
    'agent_predictions_deepseek_fable_all_optional_tracking_20261019_021137_2734604.jsonl')


def load(path):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    keyed = {r['key']: r for r in rows}
    if len(keyed) != len(rows):
        raise ValueError(f'Duplicate question keys in {path}; resolve attempts explicitly first')
    return keyed


def grade(rows, directory, name):
    path = directory / (name + '.jsonl')
    path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    for grader in ('grade.py', 'grade_lmms_eval.py'):
        subprocess.run([sys.executable, str(EVAL / 'grading' / grader), str(path)],
                       check=True, capture_output=True, text=True)
    strict = load(directory / (name + '_graded.jsonl'))
    mra = load(directory / (name + '_lmms_eval_graded.jsonl'))
    return {k: {'correct': r['correct'], 'score': mra[k]['score']} for k, r in strict.items()}


def aggregate(rows):
    n = len(rows)
    return dict(n=n, baseline_correct=sum(r['baseline_correct'] for r in rows),
        current_correct=sum(r['current_correct'] for r in rows),
        astra_correct=sum(r['astra_correct'] for r in rows),
        astra_score=statistics.mean(r['astra_score'] for r in rows) if n else 0,
        gains_vs_astra=sum(r['astra_transition'] == 'gain' for r in rows),
        losses_vs_astra=sum(r['astra_transition'] == 'loss' for r in rows),
        baseline_score=statistics.mean(r['baseline_score'] for r in rows) if n else 0,
        current_score=statistics.mean(r['current_score'] for r in rows) if n else 0,
        gains=sum(r['transition'] == 'gain' for r in rows),
        losses=sum(r['transition'] == 'loss' for r in rows))


def diagnostics(rows):
    def mean(field):
        values = [r[field] for r in rows if isinstance(r.get(field), (int, float))]
        return statistics.mean(values) if values else None
    def cost(field):
        values = [r[field] for r in rows if isinstance(r.get(field), (int, float))]
        return sum(values) if len(values) == len(rows) else None
    return dict(n=len(rows), image_count_rows=sum(isinstance(r.get('images_viewed'), (int, float)) for r in rows),
        estimated_recorded_usd=cost('cost_usd_estimated'), errors=sum(bool(r.get('error')) for r in rows),
        no_recorded_images=sum(not r.get('images_viewed') for r in rows),
        no_answer_contract=sum(not r.get('answer_line_found') for r in rows),
        mean_images=mean('images_viewed'), mean_wall_seconds=mean('wall_seconds'),
        median_wall_seconds=statistics.median(r['wall_seconds'] for r in rows),
        summed_question_hours=sum(r['wall_seconds'] for r in rows)/3600,
        estimated_offpeak_usd=cost('cost_usd_offpeak'), estimated_peak_usd=cost('cost_usd_peak'),
        evidence_ratings=dict(Counter(r.get('evidence_rating', 'not_recorded') for r in rows)),
        repair_counts=dict(Counter(r.get('evidence_repair_count', 0) for r in rows)),
        sam3_questions=sum(bool(r.get('sam3_requests')) for r in rows),
        d4rt_questions=sum(bool(r.get('d4rt_requests')) or bool(r.get('evidence_gate', {}).get('d4rt_attempts', {}).get('count')) for r in rows))


CASE_NOTES = {
    6: 'The final response counts seven confirmed hand contacts and leaves possible foot contacts unresolved. The question asks for hand OR foot touches (gold 16); the trace describes a narrower confirmed-event count. This is evidence of scope/coverage loss, not proof of the exact missed events.',
    15: 'The final response tracks which cup forms the bottom of the constructed stack, rather than reading the visible top cup. Correct before repair; no repair attempt recorded.',
    16: 'The final response reconstructs the left/right sub-stack sizes and the final merge. A was already the initial candidate and remained A after one repair.',
    20: 'The final response explicitly counts four eating cycles: three finished and a fourth still being eaten at clip end. The gold is three. The error is consistent with counting started rather than completed eating; it was already present in the initial candidate.',
    28: 'The final response ties rider #4 to starting stall 4 without resolving the saddlecloth digit. It reports continuous SAM3 masks but an unresolved identity premise, and says D4RT drifted onto the dirt. Stable tracks do not validate the initial identity. The wrong answer 3 preceded repairs.',
    34: 'The answer improves from 6 to 10 and was correct initially. The saved final response is only ANSWER: 10, so that response alone does not establish which tool caused the improvement.',
    46: 'The final response infers three cookies per box from packing/layout evidence, then multiplies by six. A hypothetical hidden second layer remains uncertain; the correct 18 was retained through three repairs.',
    48: 'The response describes checking the containing-cup mask through crossings and hand occlusions, ending on the right-hand cup. This is a plausible tracking-assisted gain, but no tool ablation establishes causality. C was correct before repair.',
    58: 'The total-serve count is 1 from the initial candidate through three repairs, versus gold 2 and baseline 2. The response discusses an unresolved opening serve and rules out another serve in selected gaps. This is a persistent event-detection/coverage error, not a correct answer retracted during repair.',
    62: 'The response explicitly computes the forehand percentage using only clearly resolvable near-court returns and excludes the far-court segment. That changes the denominator relative to the full-video question.',
    63: 'This independently answered question uses four resolvable returns (1/4 = 25%), whereas question 62 uses five (4/5 = 80%). The complementary percentages sum to 105%, exposing inconsistent event inventories across questions on the same clip.',
    64: 'The response counts only one verified white-shirt forehand and leaves the far-court interval unresolved; the full-video gold is five. Inspection uncertainty has become a restricted count.',
    69: 'The final response admits neither decisive contact is resolved, retains B as a weak preference, and has an unsupported evidence rating. This is a correct option with weak supporting evidence; it should not be presented as verified perception.',
    73: 'The candidate sequence is 14 → 14 → 10 → 7, versus gold 4. The final derivation still mixes visible poses with rule-required inferred contacts. This full-dataset run did not stage the earlier volleyball-specific WASB artifacts.',
}


def build(baseline, current, astra_path=ASTRA):
    base, fixed, astra = load(baseline), load(current), load(astra_path)
    shared = sorted(base.keys() & fixed.keys() & astra.keys(), key=lambda k: fixed[k]['index'])
    if not shared:
        raise ValueError('No matched question keys')
    for key in shared:
        if any(str(run[key][f]) != str(fixed[key][f])
               for run in (base, astra) for f in ('answer', 'answer_type', 'video_path')):
            raise ValueError('Mismatched gold/type/video for ' + key)
    with tempfile.TemporaryDirectory(prefix='fixed-harness-grading-') as folder:
        directory = Path(folder)
        bscore = grade([base[k] for k in shared], directory, 'baseline')
        ascore = grade([astra[k] for k in shared], directory, 'astra')
        fscore = grade([fixed[k] for k in shared], directory, 'fixed')
        initial = [{**fixed[k], 'prediction': str(fixed[k].get('initial_prediction')
                   or (fixed[k].get('candidate_predictions') or [{}])[0].get('prediction')
                   or fixed[k]['prediction'])} for k in shared]
        iscore = grade(initial, directory, 'initial')
    rows = []
    for key in shared:
        b, f, a = base[key], fixed[key], astra[key]
        ac = ascore[key]['correct']
        bc, fc = bscore[key]['correct'], fscore[key]['correct']
        rows.append(dict(index=f['index'], key=key, video=f['video_path'], task=f['source_task'],
            answer_type=f['answer_type'], question=key.split('::', 1)[-1], gold=f['answer'],
            baseline_prediction=b['prediction'], current_prediction=f['prediction'],
            astra_prediction=a['prediction'], astra_correct=ac, astra_score=ascore[key]['score'],
            astra_transition='gain' if fc and not ac else 'loss' if ac and not fc else 'both_correct' if fc else 'both_wrong',
            baseline_correct=bc, current_correct=fc,
            baseline_score=bscore[key]['score'], current_score=fscore[key]['score'],
            transition='gain' if fc and not bc else 'loss' if bc and not fc else 'both_correct' if fc else 'both_wrong',
            initial_prediction=next(r['prediction'] for r in initial if r['key'] == key),
            initial_correct=iscore[key]['correct'], initial_score=iscore[key]['score'],
            candidates=f.get('candidate_predictions', []), repair_count=f.get('evidence_repair_count', 0),
            evidence_rating=f.get('evidence_rating'),
            sam3_requests=len(f.get('sam3_requests', [])),
            d4rt_requested=bool(f.get('d4rt_requests')) or bool(f.get('evidence_gate', {}).get('d4rt_attempts', {}).get('count')),
            baseline_response=b.get('raw_response', ''), current_response=f.get('raw_response', ''),
            astra_response=a.get('raw_response', ''), astra_trace=a.get('trace_txt'),
            baseline_trace=b.get('trace_txt'), current_trace=f.get('trace_txt'),
            analysis=CASE_NOTES.get(f['index'], '')))
    # Case notes are specific to this completed run, never silently reused for another.
    if current.resolve() != CURRENT.resolve() or baseline.resolve() != BASELINE.resolve():
        for row in rows:
            row['analysis'] = ''
    sources = [baseline, astra_path, current, EVAL/'grading/grade.py', EVAL/'grading/grade_lmms_eval.py']
    return dict(generated_at=datetime.now(ZoneInfo('America/New_York')).isoformat(),
        run_labels={'baseline': 'Original DeepSeek', 'astra': 'Original Astra',
                    'current': 'Improved DeepSeek Harness'},
        scope='Completed Improved DeepSeek Harness run, not a run of the new probe quality gate.',
        provenance=[dict(path=str(p.resolve()), sha256=sha256(p.read_bytes()).hexdigest()) for p in sources],
        baseline_only=len(base.keys()-set(shared)), current_only=len(fixed.keys()-set(shared)),
        astra_only=len(astra.keys()-set(shared)),
        astra_source='Original 77-question agent_predictions_astra.jsonl; the separate 1488-question astra_full run is not used.',
        overall=aggregate(rows),
        by_type={kind: aggregate([r for r in rows if r['answer_type']==kind]) for kind in sorted({r['answer_type'] for r in rows})},
        by_task={task: aggregate([r for r in rows if r['task']==task]) for task in sorted({r['task'] for r in rows})},
        baseline_diagnostics=diagnostics([base[k] for k in shared]),
        astra_diagnostics=diagnostics([astra[k] for k in shared]),
        current_diagnostics=diagnostics([fixed[k] for k in shared]),
        repair_transitions=dict(Counter(('correct' if r['initial_correct'] else 'wrong')+' → '+('correct' if r['current_correct'] else 'wrong') for r in rows)),
        questions=rows)


def table(headers, rows):
    return '<table><thead><tr>'+''.join('<th>'+escape(str(h))+'</th>' for h in headers)+'</tr></thead><tbody>'+''.join(
        '<tr>'+''.join('<td>'+escape(str(c))+'</td>' for c in row)+'</tr>' for row in rows)+'</tbody></table>'


def metrics_rows(report):
    for label, a in [('Overall', report['overall']), *report['by_type'].items()]:
        yield [label, a['n'],
               *[f"{a[run+'_correct']}/{a['n']} ({a[run+'_correct']/a['n']:.1%})"
                 for run in ('baseline', 'astra', 'current')],
               *[f"{a[run+'_score']:.1%}" for run in ('baseline', 'astra', 'current')]]


def pairwise_rows(report):
    for label, a in [('Overall', report['overall']), *report['by_type'].items()]:
        for run, name, gains, losses in [('baseline', 'DeepSeek', 'gains', 'losses'),
                                        ('astra', 'Astra', 'gains_vs_astra', 'losses_vs_astra')]:
            yield [label, 'Improved DeepSeek Harness vs '+name, a[gains], a[losses],
                   f"{100*(a['current_correct']-a[run+'_correct'])/a['n']:+.1f} pp",
                   f"{100*(a['current_score']-a[run+'_score']):+.1f} pp"]


def task_rows(report):
    for task, a in report['by_task'].items():
        yield [task, a['n'], *[a[run+'_correct'] for run in ('baseline', 'astra', 'current')],
               *[f"{a[run+'_score']:.1%}" for run in ('baseline', 'astra', 'current')]]


def narrative(report):
    o=report['overall']; b=report['baseline_diagnostics']; c=report['current_diagnostics']
    return [
        f"On {o['n']} matched questions, original Astra answers {o['astra_correct']} correctly, the Improved DeepSeek Harness {o['current_correct']}, and original DeepSeek {o['baseline_correct']}. The Improved DeepSeek Harness has {o['gains']} strict gains/{o['losses']} losses versus DeepSeek and {o['gains_vs_astra']} gains/{o['losses_vs_astra']} losses versus Astra.",
        f"Astra comparison: MCQ accuracy is {report['by_type']['mcq']['astra_correct']}/29 for Astra versus {report['by_type']['mcq']['current_correct']}/29 for the Improved DeepSeek Harness; numeric exact accuracy is {report['by_type']['numeric']['astra_correct']}/48 versus {report['by_type']['numeric']['current_correct']}/48. Numeric MRA is {report['by_type']['numeric']['astra_score']:.1%} versus {report['by_type']['numeric']['current_score']:.1%}. The Improved DeepSeek Harness leads on MCQ but trails Astra on numerical reasoning and overall accuracy.",
        'Scope: this compares the completed October Improved DeepSeek Harness (source tools, optional SAM3/D4RT, evidence ledger and logic review) with the saved original DeepSeek and original 77-question Astra runs. The separate 1488-question astra_full run is not used. It is not an evaluation of the new model-discovery quality gate or evidence that the latest code edits improve accuracy. WASB supplemental artifacts were excluded by the full-dataset launcher.',
        'Scoring: all three saved prediction files were regraded locally with grade.py (strict) and grade_lmms_eval.py (MCQ accuracy plus numeric mean relative accuracy). The mixed overall MRA score is not exact accuracy. The MRA grader uses its implemented numpy.linspace threshold schedule; no alternative rounding or threshold definition was substituted. Questions are matched by their saved video/question key, with gold/type/video equality checked.',
        'Experiment name: Improved DeepSeek Harness means the DeepSeek run with access to optional SAM3 and D4RT tools plus evidence-led review/repair. Tool availability does not mean both tools were used for every question.',
        'Relative to original DeepSeek, MCQ gains occur in cup stacking (first and sixth cup), shell game, and tennis scoring order, with no MCQ losses. The first three responses describe object identity or order reasoning. The tennis answer is correct but explicitly weakly supported. Correctness and evidence quality must be reported separately.',
        'Relative to original DeepSeek, numeric exact gains occur in matryoshka and order packing; losses occur in eating contest, horse racing and tennis serves. All three lost questions already have the wrong answer in their initial Improved DeepSeek Harness candidate. These regressions are not examples of a correct initial answer being retracted by the recorded repair loop.',
        'Recorded initial-to-final transitions are 43 correct→correct, 33 wrong→wrong, one wrong→correct and zero correct→wrong. Sixty-three questions have repair attempts, and 43 reach three repairs. This does not isolate the effect of review: the initial answer was already produced under the evidence policy, and wrong→wrong transitions can still change numerical error.',
        'Failure patterns visible in saved responses include counting started rather than completed events, inferring identity from an unresolved starting assumption, counting only confirmed/visible events instead of estimating the full requested quantity, and using inconsistent event inventories across questions on the same clip. These are trace-supported interpretations, not independently verified frame annotations.',
        'SAM3 masks and D4RT trajectories can support identity and geometry, but they do not themselves determine a serve, completed eating action, contact, or scoring event. A continuous track can preserve a wrongly initialized identity. The horse-racing trace explicitly reports that D4RT drifted onto the dirt and was not used as support.',
        f"Runtime: mean per-question wall time rises from {b['mean_wall_seconds']:.1f}s to {c['mean_wall_seconds']:.1f}s ({c['mean_wall_seconds']/b['mean_wall_seconds']:.2f}×); mean image views rise from {b['mean_images']:.1f} to {c['mean_images']:.1f}. Summed question time is not elapsed run time under concurrency. These records do not establish GPU compute cost or complete billed spend.",
        'Causal limits: Astra uses a different underlying model, so its comparison is a reference baseline, not an isolated harness ablation. One run per harness, shared videos across questions, changed prompting/review/tool policies, and some baseline rows with no recorded image-view count prevent attributing gains or losses to SAM3, D4RT or review alone. Small task groups are descriptive. No held-out generalization claim or statistical significance claim is made.',
        'Next experiments: freeze the event definitions and reuse one video-level inventory across related questions; distinguish observed lower bounds from full-video estimates; validate seed identity separately from track continuity; repair only when a new discriminating check is available; compare source-only, source+tracking and source+tracking+review under matched budgets and repeated seeds. The probe quality gate should require published evidence and domain fit before selecting a specialist, followed later by an on-video validation test.'
    ]


def render(report, out):
    out.mkdir(parents=True, exist_ok=True)
    headers=['Group','N','DeepSeek strict','Astra strict','Improved DeepSeek Harness strict','DeepSeek MRA/mixed','Astra MRA/mixed','Improved DeepSeek Harness MRA/mixed']
    pair_headers=['Group','Comparison','Strict gains','Strict losses','Strict Δ','Score Δ']
    pairs=list(pairwise_rows(report))
    task_headers=['Task','N','DeepSeek exact','Astra exact','Improved DeepSeek Harness exact','DeepSeek score','Astra score','Improved DeepSeek Harness score']
    mr=list(metrics_rows(report)); notes=narrative(report)
    changed=[r for r in report['questions'] if r['transition'] in {'gain','loss'} or r['astra_transition'] in {'gain','loss'}]
    change_headers=['Question','Task','Type','Gold','DeepSeek','Astra','Improved DeepSeek Harness','Improved DeepSeek Harness vs DeepSeek','Improved DeepSeek Harness vs Astra']
    change_rows=[[r['index'],r['task'],r['answer_type'],r['gold'],r['baseline_prediction'],r['astra_prediction'],r['current_prediction'],r['transition'],r['astra_transition']] for r in changed]
    diag_headers=['Diagnostic','DeepSeek','Astra','Improved DeepSeek Harness']
    b=report['baseline_diagnostics']; c=report['current_diagnostics']
    diag_rows=[[key,*[d[key] if d[key] is not None else 'incomplete / unavailable' for d in (b,report['astra_diagnostics'],c)]] for key in ('errors','no_recorded_images','no_answer_contract','mean_images','mean_wall_seconds','median_wall_seconds','summed_question_hours','image_count_rows','estimated_recorded_usd','estimated_offpeak_usd','estimated_peak_usd')]
    def md_table(h, rows):
        return '\n'.join(['| '+' | '.join(map(str,h))+' |','| '+' | '.join(['---']*len(h))+' |']+
                         ['| '+' | '.join(str(x).replace('|','/').replace('\n',' ') for x in row)+' |' for row in rows])
    md=['# Improved DeepSeek Harness vs original DeepSeek and Astra', '', report['generated_at'], '', *[x+'\n' for x in notes],
        '## Matched scores','',md_table(headers,mr),'','## Pairwise changes','',md_table(pair_headers,pairs),'','## Every strict gain and loss','',md_table(change_headers,change_rows),
        '', '## Diagnostics', '', md_table(diag_headers,diag_rows), '',
        'Cost fields are saved pricing-scenario estimates, not measured billing; coverage of reviewer calls/GPU cost is not established. Mean image counts exclude missing values; image_count_rows reports coverage for each run. Astra recorded cost estimates and DeepSeek pricing scenarios are distinct fields, not directly comparable billing totals.', '',
        'Repair transitions (initial candidate → final): '+json.dumps(report['repair_transitions'],ensure_ascii=False), '',
        'Final evidence ratings: '+json.dumps(c['evidence_ratings']), '',
        f"Questions with SAM3 requests: {c['sam3_questions']}; with D4RT requests/attempts: {c['d4rt_questions']}. Requests are not proof of successful use.", '',
        '## Case studies','']
    for r in report['questions']:
        if r['analysis']:
            md += [f"### Question {r['index']}: {r['task']}", '', r['question'], '',
                   f"Gold: {r['gold']}; DeepSeek: {r['baseline_prediction']}; Astra: {r['astra_prediction']}; Improved DeepSeek Harness: {r['current_prediction']}.", '',r['analysis'],'']
    md += ['## Per-task scores','',md_table(task_headers,list(task_rows(report))),'',
        '## Source provenance','', 'Source files and graders are SHA-256 pinned below. The HTML contains all questions and saved final responses; questions.csv contains every numeric comparison.', '',
        '```json',json.dumps(report['provenance'],indent=2),'```','']
    (out/'report.md').write_text('\n'.join(md))
    (out/'analysis.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    csv_fields=['current_run','index','video','task','answer_type','question','gold','baseline_prediction','current_prediction',
        'baseline_correct','current_correct','baseline_score','current_score','transition',
        'astra_prediction','astra_correct','astra_score','astra_transition','initial_prediction','initial_correct',
        'initial_score','repair_count','evidence_rating','sam3_requests','d4rt_requested','analysis']
    with (out/'questions.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=csv_fields,extrasaction='ignore');writer.writeheader();writer.writerows({**row, 'current_run': report['run_labels']['current']} for row in report['questions'])
    cards=[]
    for r in report['questions']:
        h=escape
        cards.append(f'''<details class="question" data-type="{h(r['answer_type'])}" data-change="{h(r['transition'])}" data-astra-change="{h(r['astra_transition'])}">
<summary>Q{r['index']} · {h(r['task'])} · {h(r['transition'])} · {h(str(r['baseline_prediction']))} → {h(str(r['current_prediction']))} · Astra {h(str(r['astra_prediction']))} · gold {h(str(r['gold']))}</summary>
<p><b>{h(r['question'])}</b></p><p>Video: {h(r['video'])}. Evidence: {h(str(r['evidence_rating']))}; repairs: {r['repair_count']}; initial answer: {h(r['initial_prediction'])}.</p>
<p>Score: DeepSeek {r['baseline_score']:.1%}; Astra {r['astra_score']:.1%}; Improved DeepSeek Harness {r['current_score']:.1%}. Improved DeepSeek Harness vs Astra: {h(r['astra_transition'])}.</p><p>{h(r['analysis'])}</p>
<h3>Original DeepSeek saved response</h3><pre>{h(r['baseline_response'])}</pre><h3>Original Astra saved response</h3><pre>{h(r['astra_response'])}</pre><h3>Improved DeepSeek Harness saved response</h3><pre>{h(r['current_response'])}</pre>
<h3>Recorded candidate sequence</h3><pre>{h(json.dumps(r['candidates'],indent=2))}</pre>
<p class="source">Trace paths (local provenance): {h(str(r['baseline_trace']))}<br>{h(str(r['astra_trace']))}<br>{h(str(r['current_trace']))}</p></details>''')
    css='''body{font:16px/1.55 system-ui,sans-serif;margin:0;color:#172b3a;background:#f3f6f8}main{max-width:1200px;margin:32px auto;background:white;padding:32px;border-radius:12px}h1{font-size:32px;line-height:1.2}h2{margin-top:32px;color:#174b66}table{border-collapse:collapse;width:100%;font-size:14px;margin:16px 0}td,th{border-bottom:1px solid #dce4e9;padding:9px;text-align:left}th{background:#eaf1f5}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f5f7f9;padding:16px;font-size:13px}.question{border:1px solid #cbd8df;padding:14px;margin:10px 0;border-radius:6px}.question summary{cursor:pointer;font-weight:600}.source{font-size:12px;overflow-wrap:anywhere;color:#526675}input,select{padding:10px;margin:4px;border:1px solid #aabcc7;border-radius:4px}.scroll{overflow-x:auto}.meta{color:#526675}.banner{padding:18px;background:#eaf4ee;border-left:4px solid #34714e}@media print{main{margin:0;padding:0}.controls{display:none}details{break-inside:avoid}body{background:white}}'''
    task_table=table(task_headers,list(task_rows(report)))
    html='<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Improved DeepSeek Harness results: 77-question audit</title><style>'+css+'</style><main>'
    html+='<h1>Improved DeepSeek Harness vs original DeepSeek and Astra</h1><p class="meta">'+escape(report['generated_at'])+' · Saved-run audit · No model calls</p>'
    html+='<p class="banner">'+escape(notes[0])+'</p><h2>Matched scores</h2><div class="scroll">'+table(headers,mr)+'</div>'
    html+='<h2>Interpretation and limitations</h2>'+''.join('<p>'+escape(x)+'</p>' for x in notes[1:])
    html+='<h2>Pairwise changes</h2>'+table(pair_headers,pairs)
    html+='<h2>Every strict gain and loss</h2>'+table(change_headers,change_rows)
    html+='<h2>Runtime and diagnostics</h2>'+table(diag_headers,diag_rows)
    html+='<p>Cost fields are saved pricing-scenario estimates, not measured billing; reviewer/GPU cost coverage is not established. Mean image counts exclude missing values; image_count_rows reports coverage for each run. Astra recorded cost estimates and DeepSeek pricing scenarios are distinct fields, not directly comparable billing totals.</p>'
    html+='<p>Repair transitions: '+escape(json.dumps(report['repair_transitions'],ensure_ascii=False))+'. Final evidence ratings: '+escape(json.dumps(c['evidence_ratings']))+'.</p>'
    html+=f"<p>SAM3 requested on {c['sam3_questions']} questions; D4RT requested/attempted on {c['d4rt_questions']}. These counts do not establish successful tool use.</p>"
    html+='<h2>Per-task scores</h2>'+task_table+'<h2>All questions and supporting responses</h2>'
    html+='''<div class="controls"><input id="search" type="search" placeholder="Search question, task, response…" aria-label="Search questions"><select id="type" aria-label="Answer type"><option value="">All types</option><option>mcq</option><option>numeric</option></select><select id="reference" aria-label="Comparison baseline"><option value="change">Improved DeepSeek Harness vs DeepSeek</option><option value="astraChange">Improved DeepSeek Harness vs Astra</option></select><select id="change" aria-label="Outcome"><option value="">All outcomes</option><option>gain</option><option>loss</option><option>both_correct</option><option>both_wrong</option></select><span id="count"></span></div>'''+''.join(cards)
    html+='<h2>Reproducibility</h2><p>All question keys were unique. Unmatched questions: original '+str(report['baseline_only'])+', Astra '+str(report['astra_only'])+', Improved DeepSeek Harness '+str(report['current_only'])+'. Original data were preserved; both graders ran on temporary copies.</p><pre>'+escape(json.dumps(report['provenance'],indent=2))+'</pre></main>'
    html+='''<script>const search=document.querySelector('#search'),type=document.querySelector('#type'),change=document.querySelector('#change'),reference=document.querySelector('#reference');function filter(){let n=0;for(const q of document.querySelectorAll('.question')){q.hidden=!!((type.value&&q.dataset.type!==type.value)||(change.value&&q.dataset[reference.value]!==change.value)||!q.textContent.toLowerCase().includes(search.value.toLowerCase()));if(!q.hidden)n++;}document.querySelector('#count').textContent=n+' questions';}for(const e of [search,type,change,reference])e.addEventListener('input',filter);filter();</script></html>'''
    (out/'report.html').write_text(html)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=EVAL/'docs/fixed_harness_analysis_20261021')
    args=parser.parse_args()
    report=build(BASELINE,CURRENT)
    render(report,args.output)
    print(json.dumps(report['overall'],indent=2))
    print('Report: '+str((args.output/'report.html').resolve()))


if __name__=='__main__':
    main()
