"""Specialist GPU requests using the existing pli / gpu-test / pli-lc queue race."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import threading

from sam3_jobs import Sam3Jobs, write_json
from sam3_queue import QueueRace, TERMINAL
from sam3_stage import file_sha256
from video_evidence import artifact_path
from model_broker import ModelBroker


class SpecialistJobs(Sam3Jobs):
    slurm_script='run_specialist.sbatch'
    model_name='Specialist'

    def __init__(self,workspace,inspector):
        self.workspace=workspace.resolve(); self.inspector=inspector
        self.tool_dir=Path(__file__).resolve().parent
        self.root=Path(os.environ.get('VR_SPECIALIST_JOB_ROOT',str(self.tool_dir/'specialist_jobs'))).resolve()
        self.queue_mode=os.environ.get('VR_SPECIALIST_QUEUE_MODE','triple')
        if self.queue_mode not in {'pli','dual','triple'}: raise ValueError('Invalid specialist queue mode')
        self.lock=threading.RLock()
        path=artifact_path(workspace,'specialist_requests.json')
        self.requests={r['request_id']:r for r in json.loads(path.read_text())['requests']} if path.exists() else {}

    def _audit(self):
        write_json(artifact_path(self.workspace,'specialist_requests.json'),dict(requests=list(self.requests.values())))

    def submit(self,video_path,model_id,start_frame,end_frame,frame_step=1,boxes=None):
        video=self.inspector._load(video_path)
        if any(type(x) is not int for x in (start_frame,end_frame,frame_step)) or not 0<=start_frame<end_frame<video['frame_count'] or frame_step<1:
            raise ValueError('Use a valid source interval and positive frame_step')
        frames=list(range(start_frame,end_frame+1,frame_step))
        start,end=video['elapsed'][start_frame],video['elapsed'][end_frame]
        model=ModelBroker(self.workspace).resolve(model_id)
        if model['capability'] in {'audio_events','action_recognition'}:
            if end-start>30: raise ValueError('Specialist audio/video windows are at most 30 seconds')
        elif len(frames)>48: raise ValueError('At most 48 sampled frames')
        if model['capability']=='pose':
            import math
            if not isinstance(boxes,list) or not 1<=len(boxes)<=8: raise ValueError('Pose requires 1..8 inspected person boxes')
            for box in boxes:
                if len(box)!=4 or not all(isinstance(x,(int,float)) and math.isfinite(x) for x in box): raise ValueError('Invalid pose box')
                x,y,w,h=box
                if not 0<=x<x+w<=video['width'] or not 0<=y<y+h<=video['height']: raise ValueError('Pose boxes must be original xywh pixels')
        python=Path(os.environ.get('VR_SPECIALIST_PYTHON',str(self.tool_dir/'.specialist-venv/bin/python')))
        if not python.is_file(): raise ValueError('Run tools/video_mcp_v2/setup.sh --specialists or set VR_SPECIALIST_PYTHON')
        request=dict(source_sha256=file_sha256(Path(video['path'])),model=model,frame_indices=frames,
                     interval_seconds=[start,end],boxes=boxes)
        identity=dict(request=request,runner=file_sha256(self.tool_dir/'specialist_inference.py'),python=str(python))
        key=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
        with self.lock:
            if key not in self.requests:
                self.requests[key]=dict(request_id=key,video_path=video_path,parameters=request,status='preparing')
            entry=self.root/key; entry.mkdir(parents=True,exist_ok=True)
            with (entry/'submit.lock').open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                if not (entry/'job.json').exists():
                    source=entry/'input.mp4'; shutil.copy2(video['path'],source)
                    if file_sha256(source)!=request['source_sha256']: raise ValueError('Video changed')
                    write_json(entry/'request.json',request)
                    record=dict(status='submitting',identity=identity,job_id=None); write_json(entry/'job.json',record)
                    args=['sbatch','--parsable','--export=ALL','--chdir',str(entry),'--output',str(entry/'slurm.out'),
                        '--error',str(entry/'slurm.err'),str(self.tool_dir/self.slurm_script),
                        '--video',str(source),'--request',str(entry/'request.json'),'--output',str(entry/'results')]
                    # Inference is offline and does not need the API or HF credentials.
                    env={k:v for k,v in os.environ.items() if not any(s in k.upper() for s in ('TOKEN','SECRET','API_KEY'))}
                    env.update(VR_SPECIALIST_TOOL_DIR=str(self.tool_dir),VR_SPECIALIST_PYTHON=str(python))
                    if self.queue_mode in {'dual','triple'}: QueueRace(self,write_json).submit(entry,record,args,env)
                    else: self._submit_one(entry,record,args,env)
                    write_json(entry/'job.json',record)
            self._audit()
        return self.status(key)

    def _status(self,request_id):
        request=self.requests[request_id]; entry=self.root/request_id
        with (entry/'submit.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            record=json.loads((entry/'job.json').read_text())
            if 'candidates' in record: QueueRace(self,write_json).select(entry,record)
        root=entry/record.get('results_relative','results')
        try: manifest=json.loads((root/'manifest.json').read_text())
        except (FileNotFoundError,json.JSONDecodeError): manifest={}
        response=dict(request_id=request_id,job_id=record.get('job_id'),selected_profile=record.get('selected_profile'))
        if manifest.get('status')=='complete':
            if (manifest.get('source_sha256')!=request['parameters']['source_sha256'] or manifest.get('request')!=request['parameters']
                    or file_sha256(root/'predictions.json')!=manifest['results_sha256']):
                raise ValueError('Specialist result/provenance mismatch')
            relative='specialist_results/'+request_id; dest=artifact_path(self.workspace,relative); dest.mkdir(parents=True,exist_ok=True)
            for name in ('manifest.json','predictions.json'):
                source=root/name
                if source.is_symlink(): raise ValueError('Invalid specialist artifact')
                shutil.copy2(source,artifact_path(self.workspace,dest/name))
            response.update(status='complete',results_path=relative,note=manifest['note'])
        elif manifest.get('status')=='failed': response.update(status='failed',error='Inference failed; inspect operator logs')
        elif not record.get('job_id'): response.update(status=record['status'])
        else:
            state,code=self._slurm_state(record['job_id'])
            response.update(status='failed' if state in TERMINAL else 'running' if state in {'RUNNING','COMPLETING'} else 'queued',slurm_state=state)
        request.update(response); self._audit(); return response

    def result(self,results_path):
        root=artifact_path(self.workspace,results_path)
        manifest=json.loads(artifact_path(self.workspace,root/'manifest.json').read_text())
        path=artifact_path(self.workspace,root/'predictions.json')
        if manifest.get('status')!='complete' or file_sha256(path)!=manifest['results_sha256']: raise ValueError('Invalid result')
        records=json.loads(path.read_text())
        return dict(source_sha256=manifest['source_sha256'],model={k:v for k,v in manifest['request']['model'].items() if k!='local_path'},
                    predictions=records,note=manifest['note'])
