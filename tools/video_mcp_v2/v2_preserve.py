"""Preserve v2 provenance before the evaluator removes the session directory."""
import json
from pathlib import Path
import shutil
from video_evidence import artifact_path


def preserve_v2(workspace,trace_dir):
    workspace=Path(workspace); trace_dir=Path(trace_dir)
    names=['model_broker.json','model_repositories.json','specialist_requests.json',
           'model_builder_requests.json','second_opinions.json']
    saved=[]
    for name in names:
        src=artifact_path(workspace,name)
        if src.exists(): shutil.copy2(src,trace_dir/name); saved.append(name)
    for folder in ('audio_proposals','specialist_results','model_builder_results'):
        root=artifact_path(workspace,folder)
        if not root.exists(): continue
        for src in root.rglob('*.json'):
            src=artifact_path(workspace,src)
            dest=trace_dir/src.relative_to(workspace); dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(src,dest); saved.append(str(dest.relative_to(trace_dir)))
    ledger=artifact_path(workspace,'video_evidence.json')
    states=json.loads(ledger.read_text()).get('event_harness',{}) if ledger.exists() else {}
    summaries={digest:dict(contract=s['contract'],events=len(s['events']),submissions=len(s['submissions'])) for digest,s in states.items()}
    return dict(version=2,preserved=saved,event_summary=summaries)
