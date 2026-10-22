"""Deterministic candidate queries over source-aligned model outputs.

No interpolation across missing/hidden samples. Numeric results are proposals,
not certified contacts, identities, or calibrated distances.
"""
import json
import math
from pathlib import Path
import numpy as np
from d4rt_results import load_result
from sam3_stage import file_sha256
from video_evidence import artifact_path

NOTE = ('Candidates only. Check source frames for contact, camera motion, occlusion and identity switches. '
        'Pixels are projected coordinates; model_3d uses a single request reference camera and arbitrary scale. '
        'SAM3 boxes use box centers, which can move as masks change.')


def load_track(inspector, video_path, results_path, track_id, space='pixels'):
    video=inspector._load(video_path)
    root=artifact_path(inspector.workspace,results_path)
    manifest=json.loads(artifact_path(inspector.workspace,root/'manifest.json').read_text())
    if manifest.get('status')!='complete' or manifest.get('source_sha256')!=file_sha256(Path(video['path'])):
        raise ValueError('Need complete results for this source video')
    if space not in {'pixels','model_3d'}: raise ValueError('space must be pixels or model_3d')
    if manifest.get('kind')=='d4rt_points':
        _,manifest,arrays=load_result(inspector.workspace,results_path)
        ids=[t['track_id'] for t in manifest['tracks']]
        if track_id not in ids: raise ValueError('Unknown track ID')
        q=ids.index(track_id); frames=np.array(manifest['frame_indices'],dtype=int)
        points=arrays['uv_source' if space=='pixels' else 'xyz_reference'][q].astype(float)
        visible=arrays['visibility'][q].astype(bool)
    else:
        if space!='pixels': raise ValueError('SAM3 supplies image coordinates only')
        frames=np.arange(manifest['frame_count']); points=np.full((len(frames),2),np.nan); visible=np.zeros(len(frames),bool)
        found=False
        for i in frames:
            frame=json.loads(artifact_path(inspector.workspace,root/'frames'/f'{i:06d}.json').read_text())
            if frame['frame_index']!=i: raise ValueError('Invalid frame mapping')
            for obj in frame['objects']:
                tid=obj.get('track_id',f"{manifest.get('prompt')}:{obj['object_id']}")
                if tid!=track_id: continue
                found=True
                box=obj.get('box_xywh_normalized')
                if box and obj.get('mask_area_pixels',0)>0:
                    points[i]=[(box[0]+box[2]/2)*video['width'],(box[1]+box[3]/2)*video['height']]; visible[i]=True
        if not found: raise ValueError('Unknown SAM3 track ID')
    if np.any(frames<0) or np.any(frames>=video['frame_count']): raise ValueError('Frames outside source')
    times=np.array([video['elapsed'][f] for f in frames],dtype=float)
    valid=visible & np.isfinite(points).all(axis=1)
    return frames,times,points,valid


def analyze(inspector,video_path,results_path,track_id,operation='kinematics',
            other_track_id=None,space='pixels',start_frame=0,end_frame=None,
            threshold=None,region=None,min_separation_frames=3,max_candidates=20):
    if operation not in {'kinematics','closest_approach','direction_changes','region_crossings','discontinuities'}:
        raise ValueError('Unknown track operation')
    if type(max_candidates) is not int or not 1<=max_candidates<=100: raise ValueError('max_candidates must be 1..100')
    if type(min_separation_frames) is not int or min_separation_frames<0: raise ValueError('Invalid separation')
    if threshold is not None and (not math.isfinite(threshold) or threshold<0): raise ValueError('Invalid threshold')
    f,t,p,v=load_track(inspector,video_path,results_path,track_id,space)
    end_frame=int(f[-1]) if end_frame is None else end_frame
    sel=(f>=start_frame)&(f<=end_frame); f,t,p,v=f[sel],t[sel],p[sel],v[sel]
    if not len(f): raise ValueError('No samples in interval')
    continuous=np.r_[False,(np.diff(f)==1)&(np.diff(t)>0)&v[1:]&v[:-1]]
    vel=np.full_like(p,np.nan); acc=np.full_like(p,np.nan)
    for i in range(1,len(f)):
        if continuous[i]: vel[i]=(p[i]-p[i-1])/(t[i]-t[i-1])
        if i>1 and continuous[i] and continuous[i-1]:
            acc[i]=(vel[i]-vel[i-1])/((t[i]-t[i-2])/2)
    candidates=[]
    def row(i,**kw):
        return dict(frame_index=int(f[i]),seconds=float(t[i]),
                    inspect_window=[max(0,int(f[i])-2),min(inspector._load(video_path)['frame_count']-1,int(f[i])+2)],**kw)
    if operation=='closest_approach':
        if not other_track_id: raise ValueError('Supply other_track_id from the same result')
        of,ot,op,ov=load_track(inspector,video_path,results_path,other_track_id,space)
        mapping={int(x):i for i,x in enumerate(of)}
        distances=np.full(len(f),np.inf)
        for i,frame in enumerate(f):
            j=mapping.get(int(frame))
            if j is not None and v[i] and ov[j]: distances[i]=np.linalg.norm(p[i]-op[j])
        for i in np.argsort(distances):
            if not math.isfinite(distances[i]) or (threshold is not None and distances[i]>threshold): continue
            if all(abs(int(f[i])-c['frame_index'])>min_separation_frames for c in candidates):
                candidates.append(row(i,distance=float(distances[i])))
            if len(candidates)>=max_candidates: break
    elif operation=='direction_changes':
        angle=threshold if threshold is not None else 60
        for i in range(2,len(f)):
            if not continuous[i] or not continuous[i-1]: continue
            norm=np.linalg.norm(vel[i])*np.linalg.norm(vel[i-1])
            if norm<=1e-12: continue
            deg=float(np.degrees(np.arccos(np.clip(np.dot(vel[i],vel[i-1])/norm,-1,1))))
            if deg>=angle and (not candidates or f[i]-candidates[-1]['frame_index']>min_separation_frames):
                candidates.append(row(i,angle_degrees=deg))
    elif operation=='region_crossings':
        if space!='pixels' or not region or len(region)!=4 or not all(math.isfinite(x) for x in region) or region[0]>=region[2] or region[1]>=region[3]:
            raise ValueError('Supply a valid pixel rectangle [left,top,right,bottom]')
        inside=(p[:,0]>=region[0])&(p[:,0]<=region[2])&(p[:,1]>=region[1])&(p[:,1]<=region[3])
        for i in range(1,len(f)):
            if continuous[i] and inside[i]!=inside[i-1]: candidates.append(row(i,transition='entry' if inside[i] else 'exit'))
    elif operation=='discontinuities':
        for i in range(1,len(f)):
            if not continuous[i]: candidates.append(row(i,reason='gap_or_predicted_hidden'))
            elif threshold is not None and np.linalg.norm(p[i]-p[i-1])>threshold:
                candidates.append(row(i,reason='large_step_possible_identity_switch',step=float(np.linalg.norm(p[i]-p[i-1]))))
    else:
        for i in range(len(f)):
            if not continuous[i]: continue
            candidates.append(row(i,velocity=vel[i].tolist(),speed=float(np.linalg.norm(vel[i])),
                acceleration=acc[i].tolist() if np.isfinite(acc[i]).all() else None))
    return dict(results_path=results_path,track_id=track_id,space=space,operation=operation,
        candidates=candidates[:max_candidates],truncated=len(candidates)>max_candidates,
        source_samples=len(f),valid_samples=int(v.sum()),note=NOTE)
