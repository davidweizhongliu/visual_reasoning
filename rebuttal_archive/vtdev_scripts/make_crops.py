import sys, json
sys.path.insert(0,'/mnt/video/vtdev')
import numpy as np
from PIL import Image
from vtools import media, objects
V50='/home/ubuntu/video/visual_reasoning/datasets/hss/hf/media/videos/6aae2141289b43154834158f.mp4'
rows=[q for g in json.load(open('/home/ubuntu/video/visual_reasoning/datasets/hss/vstat_qa_clean.json'))['data'].values() for q in g]
V33='/home/ubuntu/video/visual_reasoning/datasets/hss/'+rows[32]['video_path']
import torch
from transformers import Sam3Model, Sam3Processor
dev='cuda'; dt=torch.bfloat16
proc=Sam3Processor.from_pretrained('facebook/sam3'); model=Sam3Model.from_pretrained('facebook/sam3',dtype=dt).to(dev).eval()
def boxes(img, text, thr=0.35):
    inp=proc(images=img,text=text,return_tensors='pt').to(dev); inp={k:(v.to(dt) if v.is_floating_point() else v) for k,v in inp.items()}
    with torch.no_grad(): out=model(**inp)
    r=proc.post_process_instance_segmentation(out,threshold=thr,mask_threshold=0.5,target_sizes=[img.size[::-1]])[0]
    return [([float(v) for v in b], float(s)) for b,s in zip(r['boxes'].float().cpu().numpy(), r['scores'].float().cpu().numpy())]
manifest=[]
for t in (0.5,0.8,1.0,1.2,1.5,2.0,4.0,8.0,9.0,12.0):
    img=media.frame_at(V50,t)
    for k,(b,s) in enumerate(sorted(boxes(img,'digital countdown number display'), key=lambda x:x[0][0])):
        x0,y0,x1,y1=b; w,h=x1-x0,y1-y0
        c=img.crop((max(0,x0-0.15*w),max(0,y0-0.15*h),min(img.width,x1+0.15*w),min(img.height,y1+0.15*h)))
        c=c.resize((c.width*4,c.height*4),Image.LANCZOS)
        name=f'q50_{t:04.1f}_{k}_x{int(x0)}y{int(y0)}.png'; c.save('crops/'+name); manifest.append(dict(file=name,t=t,box=[int(v) for v in b],score=round(s,2)))
info=media.probe(V33)
for t in (info['duration']*0.3, info['duration']*0.6):
    img=media.frame_at(V33,t)
    for k,(b,s) in enumerate(boxes(img,'sign with text')[:6]):
        x0,y0,x1,y1=b; c=img.crop((int(x0),int(y0),int(x1),int(y1)))
        if c.width<20 or c.height<10: continue
        c=c.resize((c.width*2,c.height*2),Image.LANCZOS); name=f'q33_{t:05.1f}_{k}.png'; c.save('crops/'+name); manifest.append(dict(file=name,t=round(t,1),box=[int(v) for v in b],score=round(s,2)))
json.dump(manifest,open('crops/manifest.json','w'),indent=1)
print(len(manifest),'crops'); [print(m) for m in manifest if m['file'].startswith('q50')]
