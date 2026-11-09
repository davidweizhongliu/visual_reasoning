"""Resumable staged evaluation with external models and ordinary strict/MRA graders.

v4: the v2 research (expanded_probe_v5.py, tools/video_mcp_probe_ranked_v5) may also plan
build_custom_measurement; after download/inference a build stage (custom_build_v5.py, tools/video_mcp_build_v2)
writes and validates those measurement scripts, and the answer stage (expanded_evaluation_v5.py,
tools/video_mcp_expanded_v5) receives the validated measurements beside the external models.
Design: scripts/evaluation/results/analysis/v4_custom_measurements_design.md."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import yaml

ROOT = Path(__file__).resolve().parents[3]
EVAL = ROOT / 'scripts/evaluation'
PYTHON = ROOT / 'tools/video_mcp_v2/.venv/bin/python'
sys.path.insert(0, str(ROOT / 'tools/video_mcp_expanded'))
from external_results import question_key
from sam3_jobs import write_json


def report_path(value, name):
    path=Path(value).resolve()
    return path/name if path.is_dir() else path


def read_rows(path):
    if not path.is_file(): raise ValueError('Stage has not produced its report yet: ' + str(path))
    rows=json.loads(path.read_text())
    if not isinstance(rows,list): raise ValueError('Expected a question-organized JSON array: '+str(path))
    return rows


def probe_results(rows, selected):
    """Match probe resume semantics: a completed attempt supersedes failed attempts."""
    attempts = {}
    for row in rows:
        previous = attempts.get(row['key'])
        if previous is None or previous.get('status') != 'complete':
            attempts[row['key']] = row
    selected_keys = {question['key'] for question in selected}
    # Preserve report order so existing frozen pipeline projections remain valid.
    completed = [row for key, row in attempts.items()
                 if key in selected_keys and row.get('status') == 'complete']
    problems = []
    for question in selected:
        row = attempts.get(question['key'])
        if row is not None and row.get('status') == 'complete':
            continue
        detail = 'missing report' if row is None else row.get('error') or row.get('status', 'unknown status')
        if row and row.get('trace_dir'):
            detail += '; trace: ' + row['trace_dir']
        problems.append(f"[{question['index']}] {detail}")
    return completed, problems


def settings(path):
    path=Path(path).resolve(); raw=yaml.safe_load(path.read_text())
    if not isinstance(raw,dict): raise ValueError('Pipeline configuration must be a mapping')
    def relative(value):return str((path.parent/Path(value).expanduser()).resolve())
    workers=raw.get('workers',3)
    if type(workers) is not int or workers<1: raise ValueError('workers must be positive')
    timeouts=raw.get('timeouts',{})
    for stage,default in (('probe',3600),('download',3600),('inference',90000),('build',90000),('answer',90000)):
        timeouts.setdefault(stage,default)
        if type(timeouts[stage]) is not int or timeouts[stage]<1: raise ValueError('Stage timeouts must be positive')
    grading=raw.get('grading',{'strict':True,'mra':True})
    if any(type(v) is not bool for v in grading.values()): raise ValueError('Grading settings must be booleans')
    return dict(dataset=relative(raw.get('dataset','../../datasets/fable_test_data')),workers=workers,
        download_config=relative(raw.get('download_config','model_downloads.yaml')),
        inference_config=relative(raw.get('inference_config','model_inference.yaml')),
        timeouts=timeouts,grading=grading)


def questions(dataset,indices=None):
    raw=json.loads((dataset/'vstat_qa_clean.json').read_text()); rows=[]
    for index,q in enumerate((q for group in raw['data'].values() for q in group),1):
        if indices and index not in indices:continue
        source=(dataset/q['video_path']).resolve()
        if not source.is_relative_to(dataset) or not source.is_file():continue
        rows.append(dict(index=index,key=question_key(q),question=q['question'],video_path=q['video_path']))
    if not rows or set(indices or [])-{r['index'] for r in rows}:raise ValueError('Selected questions/videos are unavailable')
    return rows


def inference_inputs(downloads, expected_keys):
    """Project only successfully acquired models; preserve blockers separately in handoff."""
    result=[]
    for row in downloads:
        if row['key'] not in expected_keys:continue
        if row.get('status') not in {'complete','blocked'}:raise ValueError('Acquisition failed or is unfinished; resume it before answering')
        models=[m for m in row['models'] if m.get('status')=='complete']
        if any(m.get('status') not in {'complete','blocked'} for m in row['models']):
            raise ValueError('Some model downloads are unfinished')
        if models:result.append(dict(row,status='complete',models=models,
            projection_note='Only completed downloads; original blockers retained in final pipeline handoff.'))
    return result


def make_handoff(probes,downloads,inferences,expected_models,builds=(),require_builds=True):
    acquisitions={r['key']:r for r in downloads}; inferred={r['key']:r for r in inferences}
    built={r['key']:r for r in builds}
    result=[]
    for probe in probes:
        key=probe['key']; models=[]; acquisition=acquisitions.get(key)
        if key in expected_models:
            if not acquisition:raise ValueError('Missing selected model acquisitions for question '+str(probe['index']))
            actual={m['repository_id'] for m in acquisition['models']}
            if actual != expected_models[key]:raise ValueError('Acquisition model selection differs from the probe')
        completed={m['repository_id'] for m in (acquisition or {}).get('models',[]) if m['status']=='complete'}
        inference=inferred.get(key)
        if completed:
            if not inference or inference.get('status') not in {'complete','blocked'}:
                raise ValueError('Inference is pending/failed; resume the existing stage before answering')
            if {m['repository_id'] for m in inference['models']} != completed:
                raise ValueError('Inference does not cover every acquired model')
            if inference['source_sha256'] != probe['source_sha256']:raise ValueError('Inference video differs from probe')
            models.extend(inference['models'])
        for model in (acquisition or {}).get('models',[]):
            if model['status']=='blocked':
                models.append(dict(model=model['model'],repository_id=model['repository_id'],status='blocked',
                    reason=model['reason'],next_action=model.get('next_action','')))
        # Research may want an external model that no stage could supply; never call that unneeded.
        wanted=any(p.get('status')!='use_current_tools' for p in probe['report'].get('requirement_plans',[]))
        status=('blocked' if any(m['status']=='blocked' for m in models) else 'complete' if models
                else 'no_model_selected' if wanted else 'not_needed')
        if require_builds and any(p.get('status')=='build_custom_measurement' for p in probe['report'].get('requirement_plans',[])):
            build=built.get(key)
            if not build or build.get('status')!='complete':raise ValueError('Build stage is pending/failed for question '+str(probe['index']))
            if build['source_sha256']!=probe['source_sha256']:raise ValueError('Build video differs from probe')
        result.append(dict(index=probe['index'],key=key,status=status,models=models,
            source_sha256=probe['source_sha256'],trace_dir=(inference or {}).get('trace_dir'),
            requirements=probe['report']['requirements'],remaining_gaps=probe['report'].get('remaining_gaps',[]),
            built_tools=(built.get(key) or {}).get('tools',[]),
            research_brief=research_brief(probe['report'])))
    return result


# Research never sees gold, but its own guess about the answer must not steer answering: brief text that states a
# likely or correct option/value is withheld (the same rule research's routes and tool specs follow).
LIKELY = re.compile(r'\b(correct (option|answer|choice)|likely (answer|option|choice|value)|the answer (is|should be|would be)|'
                    r'answer key|gold|ground truth|expected (value|count|result) is|most likely (option|answer))\b', re.I)


def _withhold(value):
    if isinstance(value, str):
        return '[withheld: this text stated a likely answer]' if LIKELY.search(value) else value
    if isinstance(value, list):
        return [_withhold(v) for v in value]
    if isinstance(value, dict):
        return {k: _withhold(v) for k, v in value.items()}
    return value


def research_brief(report):
    """What research concluded the answering agent needs (v4): deciding observations with every route, the plan per
    requirement, the suggested workflow, the question's interpretation and open gaps. Research never sees gold."""
    keep = ('id', 'fact_or_event_needed', 'operational_definition', 'required_precision', 'failure_modes',
            'validation_test', 'adequacy')
    brief = dict(question_semantics=report.get('question_semantics', ''), ambiguities=report.get('ambiguities', []),
                deciding_observations=report.get('deciding_observations', []),
                requirements=[{k: r.get(k) for k in keep} for r in report.get('requirements', [])],
                plans=[{k: p.get(k) for k in ('requirement_id', 'status', 'current_tools', 'comparison_summary',
                                              'unresolved_gaps', 'measurement_spec')} for p in report.get('requirement_plans', [])],
                proposed_workflow=report.get('proposed_workflow', []), remaining_gaps=report.get('remaining_gaps', []))
    return _withhold(brief)


def execute(args, cfg, selected, out):
    out.mkdir(parents=True,exist_ok=True)
    # Execution time/workers may change on resume; task inputs and model choices may not.
    identity=dict(dataset=cfg['dataset'],selected=selected,
        probe=str(args.probe.resolve()) if args.probe else None,
        downloads=str(args.downloads.resolve()) if args.downloads else None,
        inference=str(args.inference.resolve()) if args.inference else None,
        download_config_sha256=hashlib.sha256(Path(cfg['download_config']).read_bytes()).hexdigest(),
        inference_config_sha256=hashlib.sha256(Path(cfg['inference_config']).read_bytes()).hexdigest())
    if cfg.get('research_cache'):
        identity['research_cache'] = cfg['research_cache']
    if cfg.get('prepare', 'full') != 'full':
        identity['prepare'] = cfg['prepare']   # an arm's folder can never be resumed as another arm
    fingerprint=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    run_path=out/'pipeline.json'
    state=json.loads(run_path.read_text()) if run_path.exists() else dict(fingerprint=fingerprint,stages={})
    if state['fingerprint']!=fingerprint:raise ValueError('Pipeline TAG belongs to different inputs; use a new TAG')
    state.update(settings=cfg,selection=selected);write_json(run_path,state)
    env=dict(os.environ)
    env.pop('VR_RESEARCH_CACHE', None)
    if cfg.get('research_cache'):
        env['VR_RESEARCH_CACHE'] = cfg['research_cache']
    for key in ('VIDEO','TASKS','QGREP','LIMIT','RECOVER_TRACE','EVAL_INDICES','VR_EXTERNAL_REPORT','DRY_RUN','VR_STAGE_OUT'):
        env.pop(key,None)
    env.update(DATASET=cfg['dataset'],WORKERS=str(cfg['workers']),
               EXPANDED_INDICES=','.join(str(r['index']) for r in selected))

    # --root keeps every stage in one folder: research/, downloads/, inference/, answer/.
    root=getattr(args,'root',None)
    stage_dir=lambda name:out/name if root else None

    def command(name,argv,extra_env=None):
        folder=dict(probe='research',download='downloads',inference='inference',build='builds',answer='answer').get(name)
        if root and folder:extra_env=dict(extra_env or {},VR_STAGE_OUT=str(stage_dir(folder)))
        state['stages'][name]=dict(status='running',command=[str(s) for s in argv],started_at=datetime.now(timezone.utc).isoformat())
        write_json(run_path,state);print(name+': running',flush=True)
        log=out/(name+'.log')
        with log.open('a') as stream:
            code=subprocess.run([str(s) for s in argv],cwd=ROOT,env=dict(env,**(extra_env or {})),
                stdout=stream,stderr=subprocess.STDOUT).returncode
        state['stages'][name].update(status='complete' if code==0 else 'needs_attention',returncode=code,log=str(log))
        write_json(run_path,state)
        return code

    keys={r['key'] for r in selected}

    def answer_and_grade(handoff):
        if command('answer',[PYTHON,EVAL/'inference/expanded_evaluation_v5.py','--inference',handoff,
            '--dataset',cfg['dataset'],'--workers',cfg['workers'],'--timeout',cfg['timeouts']['answer'],'--tag',args.tag]):
            raise ValueError('Answering needs attention; see answer.log and saved traces')
        predictions=(stage_dir('answer') or EVAL/'results/expanded/agent_traces'/f'deepseek_{args.tag}')/f'agent_predictions_deepseek_{args.tag}.jsonl'
        # Free-form answers (answer_type "open", e.g. HSS) are graded by a rubric judge afterwards (grade_hss.py),
        # not by the strict/MRA string and number matchers.
        open_ended = '"answer_type": "open"' in (Path(cfg['dataset'])/'vstat_qa_clean.json').read_text()
        for label,script in [('strict','grade.py'),('mra','grade_lmms_eval.py')]:
            if cfg['grading'].get(label,False) and not open_ended:
                if command('grade_'+label,[PYTHON,EVAL/'grading'/script,predictions]):raise ValueError('Grading failed: '+label)
        state['status']='complete';state['predictions']=str(predictions);write_json(run_path,state)
        print('Pipeline complete: '+str(predictions),flush=True)

    # Arm B (--prepare none): no research, downloads or builds. The answering stage is the same (prompt, tools incl.
    # SAM3/D4RT, audit, sandbox) with an empty handoff: no models, no built tools, no research brief.
    if cfg.get('prepare')=='none':
        handoff=out/'handoff.json'
        write_json(handoff,[dict(index=q['index'],key=q['key'],status='not_needed',models=[],
            source_sha256=hashlib.sha256((Path(cfg['dataset'])/q['video_path']).read_bytes()).hexdigest(),
            trace_dir=None,requirements=[],remaining_gaps=[],built_tools=[],research_brief={}) for q in selected])
        answer_and_grade(handoff)
        return
    probe=report_path(args.probe,'reports.json') if args.probe else (stage_dir('research') or EVAL/'results/requirements_probe'/f'{args.tag}_probe')/'reports.json'
    if not args.probe:
        if command('probe',[PYTHON,EVAL/'inference/expanded_probe_v5.py'],
                   dict(TAG=f'{args.tag}_probe',TIMEOUT=str(cfg['timeouts']['probe']))):
            raise ValueError('Probe failed; see probe.log and resume the same pipeline tag')
    probe_rows, problems = probe_results(read_rows(probe), selected)
    if problems:
        state['stages'].setdefault('probe', {}).update(status='needs_attention', errors=problems)
        write_json(run_path, state)
        raise ValueError('Probe incomplete. Resume the same command and TAG; completed questions are preserved.\n'
                         + '\n'.join(problems))
    # Frozen projection makes downstream source-report hashes stable on resume.
    projection=out/'probe_inputs.json'
    if projection.exists() and read_rows(projection)!=probe_rows:raise ValueError('Probe results changed; use a new pipeline tag')
    write_json(projection,probe_rows)

    import model_downloads
    download_settings=model_downloads.config(cfg['download_config'])
    try:
        chosen=model_downloads.select(projection,include_conditional=download_settings['include_conditional'])
    except ValueError as exc:
        if str(exc).startswith('No selected shortlisted models.'):chosen=[]
        else:raise
    # Arm C (--prepare build): research is unchanged, but no model is downloaded or run; only built tools are added.
    if cfg.get('prepare')=='build':
        chosen=[]
    # Arm D (--prepare research): research is unchanged (its viewing pass and brief), but its model and build choices
    # are not acted on: no downloads, inference or builds. v5's reliable gains came from the brief's plan, not models.
    if cfg.get('prepare')=='research':
        chosen=[]
    expected={r['key']:{c['repository_id'] for c in r['candidates']} for r in chosen}
    download=report_path(args.downloads,'downloads.json') if args.downloads else (stage_dir('downloads') or EVAL/'results/model_downloads'/f'{args.tag}_downloads')/'downloads.json'
    if chosen and not args.downloads:
        command('download',[PYTHON,EVAL/'inference/model_downloads_v5.py','--probe',projection,
            '--config',cfg['download_config'],'--workers',cfg['workers'],'--timeout',cfg['timeouts']['download'],
            '--tag',f'{args.tag}_downloads'])
    download_rows=[r for r in read_rows(download) if r['key'] in keys] if chosen or args.downloads else []
    prepared=inference_inputs(download_rows,keys)
    if {r['key'] for r in download_rows}!=set(expected):raise ValueError('Acquisition coverage differs from selected probe models')
    inputs=out/'inference_inputs.json'
    if inputs.exists() and read_rows(inputs)!=prepared:raise ValueError('Acquisition results changed; use a new pipeline tag')
    write_json(inputs,prepared)
    inference=report_path(args.inference,'inference.json') if args.inference else (stage_dir('inference') or EVAL/'results/model_inference'/f'{args.tag}_inference')/'inference.json'
    if prepared and not args.inference:
        # Resolve configuration paths before writing a per-run snapshot.
        original=Path(cfg['inference_config']); raw=yaml.safe_load(original.read_text())
        raw['dataset']=cfg['dataset'];raw['download_config']=cfg['download_config']
        raw.setdefault('slurm',{})['job_directory']=str((original.parent/raw.get('slurm',{}).get('job_directory','../../tools/video_mcp_inference/jobs')).resolve())
        raw['agent']=dict(workers=cfg['workers'],timeout_seconds=cfg['timeouts']['inference'])
        local_config=out/'model_inference.yaml';local_config.write_text(yaml.safe_dump(raw,sort_keys=False))
        command('inference',[PYTHON,EVAL/'inference/model_inference_v5.py','--downloads',inputs,
            '--config',local_config,'--workers',cfg['workers'],'--timeout',cfg['timeouts']['inference'],
            '--tag',f'{args.tag}_inference'])
    inference_rows=[r for r in read_rows(inference) if r['key'] in keys] if prepared or args.inference else []
    # v4 build stage: only questions whose research planned build_custom_measurement.
    wanted_builds=[r for r in probe_rows if any(p.get('status')=='build_custom_measurement'
                                                for p in r['report'].get('requirement_plans',[]))]
    if cfg.get('prepare')=='research':
        wanted_builds=[]
    builds_path=(stage_dir('builds') or out/'builds')/'builds.json'
    if wanted_builds:
        # The build agent can use the acquired models too: stage them from a handoff without built tools yet.
        prebuild=out/'handoff_prebuild.json'
        write_json(prebuild,make_handoff(probe_rows,download_rows,inference_rows,expected,require_builds=False))
        if command('build',[PYTHON,EVAL/'inference/custom_build_v5.py','--probe',projection,'--dataset',cfg['dataset'],
                '--workers',cfg['workers'],'--timeout',cfg['timeouts']['build'],'--handoff',prebuild],
                None if root else dict(VR_STAGE_OUT=str(out/'builds'))):
            raise ValueError('Build stage needs attention; see build.log and resume the same pipeline tag')
    build_rows=[r for r in read_rows(builds_path) if r['key'] in keys] if wanted_builds else []
    handoff=out/'handoff.json'
    write_json(handoff,make_handoff(probe_rows,download_rows,inference_rows,expected,build_rows,
                                    require_builds=cfg.get('prepare')!='research'))
    answer_and_grade(handoff)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=EVAL/'expanded_pipeline.yaml')
    p.add_argument('--dataset',type=Path)
    p.add_argument('--research-cache',type=Path, help='Shared model research/recipe cache; lookup only after independent discovery')
    p.add_argument('--index',type=int,action='append')
    p.add_argument('--workers',type=int)
    p.add_argument('--probe',type=Path,help='Reuse completed ranked probe directory/report')
    p.add_argument('--downloads',type=Path,help='Reuse completed download directory/report')
    p.add_argument('--inference',type=Path,help='Reuse completed inference directory/report')
    p.add_argument('--tag',default=os.environ.get('TAG'))
    p.add_argument('--root',type=Path,help='Keep the run state and every stage in this folder (default: results/<stage>/<TAG> per stage)')
    p.add_argument('--prepare',choices=('full','build','research','none'),default='full',
        help='full: research, model downloads/inference and built tools (v5); build: research and built tools, no model '
             'downloads; research: research and its brief only, no models or builds; none: answer with the fixed '
             'toolset only (SAM3/D4RT and the viewing tools), no research brief')
    p.add_argument('--dry-run',action='store_true')
    args=p.parse_args();cfg=settings(args.config);cfg['prepare']=args.prepare
    if args.research_cache: cfg['research_cache']=str(args.research_cache.expanduser().resolve())
    if args.dataset:cfg['dataset']=str(args.dataset.resolve())
    cfg['workers']=args.workers if args.workers is not None else int(os.environ.get('WORKERS',cfg['workers']))
    if cfg['workers']<1:raise ValueError('workers must be positive')
    args.tag=args.tag or 'expanded_'+datetime.now().strftime('%Y%m%d_%H%M%S')
    if not re.fullmatch('[A-Za-z0-9][A-Za-z0-9_.-]*',args.tag):raise ValueError('TAG must be a safe name')
    if args.prepare=='none' and (args.probe or args.downloads or args.inference):
        raise ValueError('--prepare none uses no research or model stages; do not pass --probe/--downloads/--inference')
    if (args.downloads or args.inference) and not args.probe:
        raise ValueError('Supply --probe when reusing downstream stages, to preserve question coverage and model selection')
    if args.inference and not args.downloads:raise ValueError('Supply --downloads with --inference')
    selected=questions(Path(cfg['dataset']),args.index)
    if args.probe and not args.index:
        covered={r['key'] for r in read_rows(report_path(args.probe,'reports.json'))}
        selected=[r for r in selected if r['key'] in covered]
    if not selected:raise ValueError('No matching questions')
    out=args.root.expanduser().resolve() if args.root else EVAL/'results/expanded_pipeline'/args.tag
    print(json.dumps(dict(tag=args.tag,questions=len(selected),indices=[r['index'] for r in selected],
        workers=cfg['workers'],research_cache=cfg.get('research_cache'),prepare=cfg['prepare'],stages=dict(full=['probe','download','inference','build','answer','grading'],
        build=['probe','build','answer','grading'],research=['probe','answer','grading'],
        none=['answer','grading'])[cfg['prepare']],
        reused=[k for k in ('probe','downloads','inference') if getattr(args,k)],output=str(out)),indent=2),flush=True)
    if args.dry_run:return
    out.mkdir(parents=True,exist_ok=True)
    with (out/'run.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise SystemExit('This pipeline TAG is already running')
        execute(args,cfg,selected,out)


if __name__=='__main__':main()
