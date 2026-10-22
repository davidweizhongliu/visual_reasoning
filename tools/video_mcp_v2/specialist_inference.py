"""Offline Transformers adapters. Outputs are fallible candidate signals."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile
import traceback

from sam3_stage import file_sha256
from sam3_jobs import write_json


def run(video, request, output):
    import numpy as np
    import torch
    from PIL import Image
    from transformers import pipeline
    model=request['model']; root=model['local_path']
    for name,digest in model['files_sha256'].items():
        if file_sha256(Path(root)/name)!=digest: raise ValueError('Model checksum mismatch')
    if file_sha256(Path(video))!=request['source_sha256']: raise ValueError('Source changed')
    device=0 if torch.cuda.is_available() else -1
    cap=model['capability']; records=[]
    common=dict(model=root,trust_remote_code=False,device=device)
    with tempfile.TemporaryDirectory(prefix='specialist-') as tmp:
        if cap=='audio_events':
            runner=pipeline('audio-classification',**common)
            rate=int(runner.feature_extractor.sampling_rate)
            start,end=request['interval_seconds']
            proc=subprocess.run(['ffmpeg','-v','error','-nostdin','-threads','1','-i',video,'-ss',str(start),
                '-t',str(end-start),'-vn','-ac','1','-ar',str(rate),'-f','f32le','pipe:1'],
                capture_output=True,timeout=120,check=True)
            audio=np.frombuffer(proc.stdout,dtype='<f4')
            for offset in range(0,len(audio),rate//2):
                part=audio[offset:offset+rate]
                if len(part)<rate//4: break
                result=runner(dict(raw=part,sampling_rate=rate),top_k=5)
                records.append(dict(start_seconds=start+offset/rate,end_seconds=start+(offset+len(part))/rate,predictions=result))
        elif cap=='action_recognition':
            start,end=request['interval_seconds']; clip=str(Path(tmp)/'clip.mp4')
            subprocess.run(['ffmpeg','-v','error','-nostdin','-threads','1','-i',video,'-ss',str(start),'-t',str(end-start),
                '-an','-c:v','libx264','-threads','1',clip],capture_output=True,timeout=120,check=True)
            result=pipeline('video-classification',**common)(clip,top_k=5)
            records.append(dict(start_seconds=start,end_seconds=end,predictions=result))
        else:
            frames=request['frame_indices']; select='+'.join('eq(n\\,'+str(i)+')' for i in frames)
            subprocess.run(['ffmpeg','-v','error','-nostdin','-threads','1','-noautorotate','-i',video,
                '-vf','select='+select,'-vsync','0','-threads','1',str(Path(tmp)/'%04d.png')],
                capture_output=True,timeout=120,check=True)
            paths=sorted(Path(tmp).glob('*.png'))
            if len(paths)!=len(frames): raise ValueError('Frame decode mismatch')
            if cap=='pose':
                from transformers import AutoProcessor, VitPoseForPoseEstimation
                processor=AutoProcessor.from_pretrained(root,local_files_only=True,trust_remote_code=False)
                network=VitPoseForPoseEstimation.from_pretrained(root,local_files_only=True,trust_remote_code=False,use_safetensors=True)
                network.to('cuda' if device==0 else 'cpu').eval()
                boxes=request.get('boxes')
                if not boxes: raise ValueError('Pose requires inspected person boxes in original xywh pixels')
                runner=None
            else: runner=pipeline(model['pipeline'],**common)
            for idx,path in zip(frames,paths):
                with Image.open(path) as img:
                    image=img.convert('RGB')
                    if runner: result=runner(image)
                    else:
                        batch=processor(image,boxes=[boxes],return_tensors='pt').to(network.device)
                        with torch.no_grad(): predictions=network(**batch)
                        result=processor.post_process_pose_estimation(predictions,boxes=[boxes])[0]
                    records.append(dict(frame_index=idx,predictions=result))
    def plain(x):
        if hasattr(x,'tolist'): return x.tolist()
        if isinstance(x,dict): return {str(k):plain(v) for k,v in x.items()}
        if isinstance(x,(list,tuple)): return [plain(v) for v in x]
        return x
    write_json(output/'predictions.json',plain(records))
    write_json(output/'manifest.json',dict(status='complete',kind='specialist',source_sha256=request['source_sha256'],
        request=request,results_sha256=file_sha256(output/'predictions.json'),
        note='Model predictions only. Confirm event semantics and object identities in source frames.'))


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--video',required=True); p.add_argument('--request',required=True); p.add_argument('--output',required=True)
    a=p.parse_args(); out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
    try: run(a.video,json.loads(Path(a.request).read_text()),out)
    except Exception:
        write_json(out/'manifest.json',dict(status='failed',error='Specialist inference failed; see operator stderr'))
        traceback.print_exc(); raise SystemExit(1)
