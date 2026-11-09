"""Workflow variant of expanded_evaluation_protocol.py: the MCP server is tools/video_mcp_workflow
(the expanded tools plus required workflow_* steps), the evaluator is agent_evaluation_v2_workflow_volleyball_contact_v4b.py,
and the answer gate resumes the session until the final ANSWER equals workflow_answer
(VR_WORKFLOW_MAX_REPAIRS turns, default 3).

Final answering stage using validated external-model measurements and v2 tools."""
import argparse
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parents[3]
EXPANDED = ROOT / 'tools/video_mcp_expanded'
TOOL = ROOT / 'tools/video_mcp_workflow_volleyball_contact_v4b'
sys.path.insert(0, str(EXPANDED))
from external_results import ExternalResultsIndex, question_key
from sam3_jobs import write_json


def prepare(report, dataset, indices=None):
    external = ExternalResultsIndex(report)
    raw = json.loads((dataset / 'vstat_qa_clean.json').read_text())
    selected = []
    for index, q in enumerate((q for group in raw['data'].values() for q in group), 1):
        if indices and index not in indices: continue
        key = question_key(q)
        if key not in external.rows:
            if indices: raise ValueError(f'Question {index} has no completed inference/handoff record')
            continue
        row = external.rows[key]
        if row['index'] != index: raise ValueError('Report question index differs from the configured dataset')
        source = (dataset / q['video_path']).resolve()
        if not source.is_relative_to(dataset): raise ValueError('Video escapes dataset directory')
        external.validate(q, source)
        selected.append(dict(index=index,key=key))
    missing = set(indices or []) - {r['index'] for r in selected}
    if missing or not selected: raise ValueError('No report-backed selection for indices: ' + str(sorted(missing)))
    return external, selected


def archive_failed(predictions, selected, trace_root):
    """Retry failed rows while preserving their records and complete old traces."""
    if not predictions.exists():return
    records=[json.loads(line) for line in predictions.read_text().splitlines() if line.strip()]
    keys={r['key'] for r in selected}
    failed=[r for r in records if r.get('error') and hashlib.sha256(r['key'].encode()).hexdigest() in keys]
    if not failed:return
    archive=predictions.parent/'retries'/predictions.stem/uuid.uuid4().hex
    archive.mkdir(parents=True)
    shutil.copy2(predictions,archive/'predictions_before_retry.jsonl')
    mapping=[]
    for record in failed:
        source=Path(record['trace_txt']).parent.resolve()
        if not source.is_relative_to(trace_root.resolve()) or source==trace_root.resolve():
            raise ValueError('Failed trace is outside this answering run')
        destination=archive/source.name
        if source.exists():shutil.move(str(source),destination)
        mapping.append(dict(index=record['index'],original_trace=str(source),archived_trace=str(destination)))
    write_json(archive/'retry.json',dict(failed_rows=failed,traces=mapping))
    temporary=predictions.with_suffix('.retry.tmp')
    temporary.write_text(''.join(json.dumps(r)+'\n' for r in records if r not in failed))
    temporary.replace(predictions)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inference',type=Path,required=True,help='Completed inference directory/JSON or pipeline handoff.json')
    p.add_argument('--dataset',type=Path,default=ROOT/'datasets/fable_test_data')
    p.add_argument('--index',type=int,action='append')
    p.add_argument('--workers',type=int,default=int(os.environ.get('WORKERS','3')))
    p.add_argument('--timeout',type=int,default=int(os.environ.get('TIMEOUT','90000')))
    p.add_argument('--tag',default=os.environ.get('TAG'))
    p.add_argument('--dry-run',action='store_true',default=os.environ.get('DRY_RUN')=='1')
    args=p.parse_args(); dataset=args.dataset.resolve()
    tag=args.tag or 'expanded_'+datetime.now().strftime('%Y%m%d_%H%M%S')
    if not re.fullmatch('[A-Za-z0-9][A-Za-z0-9_.-]*',tag): raise ValueError('TAG must be a safe name')
    if args.workers<1 or args.timeout<1: raise ValueError('Workers and timeout must be positive')
    external, selected=prepare(args.inference,dataset,args.index)
    # Each run keeps its predictions, grades and run state in its own trace folder.
    # VR_STAGE_OUT: an orchestrator's folder for this run (default results/expanded/agent_traces/deepseek_<TAG>).
    out=Path(os.environ['VR_STAGE_OUT']) if os.environ.get('VR_STAGE_OUT') else ROOT/'scripts/evaluation/results/expanded/agent_traces'/f'deepseek_{tag}'
    predictions=out/f'agent_predictions_deepseek_{tag}.jsonl'
    fingerprint=hashlib.sha256(json.dumps(dict(report=external.report_sha256,dataset=str(dataset),selected=selected),sort_keys=True).encode()).hexdigest()
    metadata=out/f'{tag}.run.json'
    if metadata.exists() and json.loads(metadata.read_text())['fingerprint']!=fingerprint:
        raise ValueError('TAG belongs to different source results or questions; use a new TAG')
    print(json.dumps(dict(questions=len(selected),indices=[r['index'] for r in selected],workers=args.workers,
        predictions=str(predictions),inference_report=str(external.path)),indent=2),flush=True)
    if args.dry_run:return
    if not os.environ.get('DEEPSEEK_API_KEY'): raise ValueError('Export DEEPSEEK_API_KEY before answering')
    out.mkdir(parents=True,exist_ok=True)
    with (out/f'{tag}.run.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise SystemExit('This answering TAG is already running')
        write_json(metadata,dict(fingerprint=fingerprint,selected=selected,report=str(external.path)))
        env=dict(os.environ)
        # This report defines the selection; unrelated shell filters must not change it.
        for key in ('VIDEO','TASKS','QGREP','LIMIT','RECOVER_TRACE','DEEPSEEK_WASB_SOURCE_VIDEO','DEEPSEEK_WASB_CSV','DEEPSEEK_WASB_VIDEO'):
            env.pop(key,None)
        env.update(AGENT='deepseek',DEEPSEEK_VIDEO_TOOLS='1',DEEPSEEK_STAGE_SAM3='0',
            DEEPSEEK_VIDEO_TOOL_DIR=str(TOOL),DEEPSEEK_VIDEO_PATCH=os.environ.get('VR_DEEPSEEK_PATCH') or str(ROOT/'tools/video_mcp_v2/deepseek.patch.yml'),
            VR_VIDEO_TOOL_DIR=str(TOOL),VR_VIDEO_PYTHON=str(ROOT/'tools/video_mcp_v2/.venv/bin/python'),
            DSH_HOME=str(EXPANDED/'dsh_home'),VR_EXTERNAL_REPORT=str(external.path),
            DATASET=str(dataset),WORKERS=str(args.workers),TIMEOUT=str(args.timeout),TAG=tag,
            RESULTS_SUBDIR='expanded',PREDICTIONS_IN_TRACE_DIR='1',
            EVAL_INDICES=','.join(str(r['index']) for r in selected))
        # SAM3/D4RT run on the login-node GPU (2 slots), waiting up to 6 h for a slot and memory;
        # Slurm is a last resort. The 2 h run cap only guards against hung jobs (local runs past
        # 600 s finished normally; the earlier ~10 min kill was not reproduced).
        for key,value in dict(VR_LOCAL_GPU_MAX_SECONDS='7200',VR_LOCAL_GPU_WAIT_SECONDS='21600',VR_LOCAL_GPU_SLOTS='2',
            VR_SAM3_QUEUE_MODE='triple',VR_D4RT_QUEUE_MODE='triple',
            VR_EXTERNAL_WAIT_SECONDS='21600',VR_SAM3_WAIT_SECONDS='21600',VR_D4RT_WAIT_SECONDS='21600',VR_EVIDENCE_MAX_REPAIRS='1',
            VR_LOGIC_REVIEW='enforce',VR_SECOND_OPINIONS='off').items(): env.setdefault(key,value)
        # The workflow gate is the repair driver: it overrides --minimal's zero repairs.
        env['VR_EVIDENCE_MAX_REPAIRS']=os.environ.get('VR_WORKFLOW_MAX_REPAIRS','3')
        subprocess.run([env['VR_VIDEO_PYTHON'],str(ROOT/'tools/video_mcp_v2/verify_profile.py'),
            '--package',env.get('DSH_PACKAGE','@deepseek-ai/dsh@0.2.1-rc.2')],env=env,check=True)
        archive_failed(predictions,selected,out)
        subprocess.run([env['VR_VIDEO_PYTHON'],'-u',str(ROOT/'scripts/evaluation/inference/agent_evaluation_v2_workflow_volleyball_contact_v4b.py')],
            cwd=ROOT,env=env,check=True)
        records=[json.loads(line) for line in predictions.read_text().splitlines() if line.strip()]
        write_json(predictions.with_suffix('.json'),sorted(records,key=lambda r:r['index']))
        keys={r['key'] for r in selected}
        matched={hashlib.sha256(r['key'].encode()).hexdigest():r for r in records}
        if keys-set(matched) or any(matched[k].get('error') for k in keys if k in matched):
            raise SystemExit('Some answers failed; inspect predictions and traces. Resume the same tag to retry failed answers; old traces are archived.')


if __name__=='__main__':main()
