"""CPU audio transient proposals. Audio peaks are not semantic impact labels."""
import json
import math
import subprocess
from pathlib import Path
import numpy as np
from sam3_stage import file_sha256
from video_evidence import artifact_path


def audio_candidates(inspector,video_path,start_seconds=0,end_seconds=None,
                     min_separation_seconds=0.15,max_candidates=30):
    video=inspector._load(video_path)
    duration=video['elapsed'][-1]
    end_seconds=duration if end_seconds is None else end_seconds
    if not all(math.isfinite(x) for x in (start_seconds,end_seconds,min_separation_seconds)) or not 0<=start_seconds<end_seconds<=duration+1:
        raise ValueError('Invalid audio interval')
    if end_seconds-start_seconds>120 or not 0.02<=min_separation_seconds<=10 or not 1<=max_candidates<=100:
        raise ValueError('Use <=120 seconds, separation .02..10 seconds, and <=100 candidates')
    probe=subprocess.run(['ffprobe','-v','error','-select_streams','a:0','-show_entries','stream=index',
        '-of','json',video['path']],capture_output=True,text=True,timeout=30,check=True)
    if not json.loads(probe.stdout).get('streams'):
        return dict(status='no_audio',candidates=[],note='Source has no audio track; no absence inference.')
    proc=subprocess.run(['ffmpeg','-v','error','-nostdin','-threads','1','-protocol_whitelist','file,pipe',
        '-i',video['path'],'-ss',str(start_seconds),'-t',str(end_seconds-start_seconds),'-vn',
        '-ac','1','-ar','16000','-f','f32le','pipe:1'],capture_output=True,timeout=60,check=True)
    samples=np.frombuffer(proc.stdout,dtype='<f4'); step=160
    blocks=len(samples)//step
    if blocks<2: return dict(status='too_short',candidates=[])
    rms=np.sqrt(np.mean(samples[:blocks*step].reshape(blocks,step)**2,axis=1))
    novelty=np.maximum(0,np.diff(rms,prepend=rms[0]))
    floor=float(np.median(novelty)+4*np.median(np.abs(novelty-np.median(novelty))))
    peaks=[]
    for idx in np.argsort(novelty)[::-1]:
        sec=start_seconds+float(idx)*.01
        if novelty[idx]<=max(floor,1e-7): break
        if any(abs(sec-p['seconds'])<min_separation_seconds for p in peaks): continue
        frame=int(np.argmin(np.abs(np.array(video['elapsed'])-sec)))
        peaks.append(dict(seconds=sec,frame_index=frame,energy_rise=float(novelty[idx]),
                          inspect_window=[max(0,frame-3),min(video['frame_count']-1,frame+3)]))
        if len(peaks)>=max_candidates: break
    result=dict(status='complete',source_sha256=file_sha256(Path(video['path'])),
        interval=[start_seconds,end_seconds],candidates=sorted(peaks,key=lambda p:p['seconds']),
        note='Energy-rise candidates only: music, speech, applause and editing can also cause peaks. '
             'Audio/video synchronization may be imperfect. Verify source-frame contact.')
    root=artifact_path(inspector.workspace,'audio_proposals'); root.mkdir(exist_ok=True)
    import hashlib
    key=hashlib.sha256(json.dumps(result,sort_keys=True).encode()).hexdigest()[:16]
    (root/(key+'.json')).write_text(json.dumps(result,indent=2)+'\n')
    return dict(result,report_path='audio_proposals/'+key+'.json')
