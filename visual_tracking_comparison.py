"""Render three cached tracking runs beside GT. No model inference required."""
import argparse
import json
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from scipy.optimize import linear_sum_assignment

BOX=['x1','y1','x2','y2']
LABELS=['conf 0.25','conf 0.10','two stage']

def ground_truth(root, camera, frame):
    people=json.loads((root/'annotations_positions'/f'{frame:08d}.json').read_text(encoding='utf-8'))
    ids=[];boxes=[]
    for person in people:
        v=next((v for v in person['views'] if int(v['viewNum'])==int(camera[1:])-1),None)
        if v is None:continue
        b=[float(v[k]) for k in ['xmin','ymin','xmax','ymax']]
        if b[0]<0 or b[1]<0 or b[2]<=b[0] or b[3]<=b[1]:continue
        ids.append(int(person['personID']));boxes.append(b)
    return ids,np.asarray(boxes).reshape(-1,4)

def matches(gt, pred):
    if not len(gt) or not len(pred):return []
    lo=np.maximum(gt[:,None,:2],pred[None,:,:2]);hi=np.minimum(gt[:,None,2:],pred[None,:,2:])
    inter=np.maximum(hi-lo,0).prod(axis=2)
    union=(gt[:,2:]-gt[:,:2]).prod(axis=1)[:,None]+(pred[:,2:]-pred[:,:2]).prod(axis=1)[None,:]-inter
    iou=np.divide(inter,union,out=np.zeros_like(inter),where=union>0)
    score=np.where(iou>=.5,min(iou.shape)+1+iou,0)
    r,c=linear_sum_assignment(-score)
    return [(int(i),int(j),float(iou[i,j])) for i,j in zip(r,c) if iou[i,j]>=.5]

def prepare(root, camera, paths):
    runs=[pd.read_csv(p) for p in paths]
    frames=sorted(int(v) for v in runs[0].frame_name.unique())
    for d in runs:
        if set(d.camera_id)!={camera} or d.duplicated(['frame_name','track_id']).any():raise ValueError('Wrong camera or duplicate track/frame')
        if set(d.frame_name.astype(int))!=set(frames):raise ValueError('Frame sets differ')
        if not np.isfinite(d[BOX+['track_id','confidence']].to_numpy()).all():raise ValueError('Invalid observations')
    prepared=[];events=[]
    for label,d in zip(LABELS,runs):
        last={};byframe={}
        for frame in frames:
            ids,gt=ground_truth(root,camera,int(frame))
            x=d[d.frame_name==frame].copy().reset_index(drop=True)
            x['gt_id']=-1;x['switch']=False
            for i,j,iou in matches(gt,x[BOX].to_numpy()):
                person=ids[i];tid=int(x.loc[j,'track_id']);x.loc[j,'gt_id']=person
                if person in last and last[person][1]!=tid:
                    previous,old=last[person];x.loc[j,'switch']=True
                    events.append(dict(camera=camera,run=label,frame=frame,previous_frame=previous,gt_id=person,old_track=old,new_track=tid,gap_steps=(frame-previous)//5,iou=iou))
                last[person]=(frame,tid)
            byframe[int(frame)]=(ids,gt,x)
        prepared.append(byframe)
    return frames,prepared,events

def font(size):
    for path in ['C:/Windows/Fonts/consola.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf']:
        try:return ImageFont.truetype(path,size)
        except OSError:pass
    return ImageFont.load_default()

def color(tid):
    rng=np.random.default_rng(int(tid));return tuple(int(x) for x in rng.integers(100,256,3))

def render(source, camera, frame, prepared, width):
    scale=width/source.width;height=round(source.height*scale)
    canvas=Image.new('RGB',(width*3,height+110),(18,18,18));draw=ImageDraw.Draw(canvas);f=font(16)
    draw.text((8,height+65),'Cyan: GT | colored: tracker | T=track G=GT c=confidence | red thick box: diagnostic ID change',font=f,fill='white')
    draw.text((8,height+88),'G=? means no IoU>=0.5 match, not necessarily a false detection. Same colors across runs do not imply same person.',font=f,fill='white')
    for panel,(label,data) in enumerate(zip(LABELS,prepared)):
        ids,gt,x=data[frame];left=0
        panel_image=Image.new('RGB',(width,height+60),(18,18,18));draw=ImageDraw.Draw(panel_image)
        panel_image.paste(source.resize((width,height)),(0,60))
        draw.text((left+8,5),f'{camera} frame={frame:08d} step={frame//5} | {label}',font=f,fill='white')
        draw.text((left+8,28),f'boxes={len(x)} GT matches={(x.gt_id>=0).sum()} changes={x.switch.sum()}',font=f,fill='white')
        def box(b):return tuple([left+int(b[0]*scale),60+int(b[1]*scale),left+int(b[2]*scale),60+int(b[3]*scale)])
        for person,b in zip(ids,gt):
            rect=box(b);draw.rectangle(rect,outline=(0,255,255),width=1)
            draw.text((max(left,rect[0]),max(60,rect[3]-17)),f'G{person}',font=f,fill=(0,255,255))
        for row in x.itertuples():
            rect=box([row.x1,row.y1,row.x2,row.y2]);c=(255,50,50) if row.switch else color(row.track_id)
            draw.rectangle(rect,outline=c,width=4 if row.switch else 2)
            g=str(row.gt_id) if row.gt_id>=0 else '?';text=f'T{row.track_id} G{g} c{row.confidence:.2f}'
            if row.switch:text+=' CHANGE'
            tx=min(max(left,rect[0]),left+width-210);ty=max(60,min(rect[1]-19,60+height-20))
            draw.rectangle((tx,ty,tx+draw.textlength(text,font=f)+4,ty+19),fill=(0,0,0))
            draw.text((tx+2,ty),text,font=f,fill=c)
        canvas.paste(panel_image,(panel*width,0))
    return canvas

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run025',type=Path,default=Path('results/raw_input_tracking_20260930_033230'))
    p.add_argument('--run010',type=Path,default=Path('results/raw_input_tracking_20260930_121407'))
    p.add_argument('--two-stage',type=Path,default=Path('results/two_stage_tracking_20260930_125042'))
    p.add_argument('--dataset-root',type=Path,default=Path('data/raw/WILDTRACK'))
    p.add_argument('--output',type=Path,default=Path('results')/('visual_comparison_'+datetime.now().strftime('%Y%m%d_%H%M%S')))
    p.add_argument('--width',type=int,default=960,help='Width of each of three panels')
    a=p.parse_args()
    if a.width<640:raise ValueError('Use width >=640 for readable labels')
    jobs=[]
    for camera in ['C1','C3']:
        paths=[r/camera/'tracked'/'observations.csv' for r in [a.run025,a.run010,a.two_stage]]
        for path in paths:
            if not path.is_file():raise FileNotFoundError(str(path)+'; restore original observations.csv filename')
        frames,data,events=prepare(a.dataset_root,camera,paths)
        images={int(path.stem):path for path in (a.dataset_root/'Image_subsets'/camera).glob('*.png') if path.stem.isdigit()}
        if set(frames)-set(images):raise ValueError('Missing source images for '+camera)
        jobs.append((camera,frames,data,events,images))
    import cv2
    a.output.mkdir(parents=True,exist_ok=False)
    all_events=[]
    for camera,frames,data,events,images in jobs:
        folder=a.output/camera;folder.mkdir();all_events.extend(events)
        rng=np.random.default_rng(42);random_frames=set(int(v) for v in rng.choice(frames,min(5,len(frames)),replace=False))
        selected=set(random_frames)
        # Include changes present in two-stage but absent at .25 for that GT/frame.
        baseline={(e['frame'],e['gt_id']) for e in events if e['run']=='conf 0.25'}
        disputed=[e for e in events if e['run']=='two stage' and (e['frame'],e['gt_id']) not in baseline]
        for event in disputed[:5]:
            selected.add(event['frame']);selected.add(event['previous_frame'])
        writer=None
        try:
            for count,frame in enumerate(frames):
                with Image.open(images[frame]) as image:canvas=render(image.convert('RGB'),camera,frame,data,a.width)
                if writer is None:
                    writer=cv2.VideoWriter(str(folder/'comparison.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),2.0,canvas.size)
                    if not writer.isOpened():raise RuntimeError('MP4 writer unavailable')
                writer.write(cv2.cvtColor(np.asarray(canvas),cv2.COLOR_RGB2BGR))
                if frame in selected:canvas.save(folder/f'frame_{frame:08d}.jpg',quality=95)
                if (count+1)%50==0:print(camera,f'{count+1}/{len(frames)}',flush=True)
        finally:
            if writer is not None:writer.release()
        (folder/'selected_frames.json').write_text(json.dumps(dict(random_frames=sorted(random_frames),disputed_events=disputed[:5]),indent=2),encoding='utf-8')
    pd.DataFrame(all_events).to_csv(a.output/'id_change_events.csv',index=False)
    (a.output/'README.txt').write_text('Videos: 2 FPS, matching supplied WILDTRACK 0.5-second sampling.\nFrame 5 corresponds to video time 0.5 s when starting from frame 0.\nGT matching: unmodified valid GT boxes, maximize count of IoU >=0.5 matches then IoU.\nRed marks changes between consecutive GT-matched observations, possibly across gaps; these are diagnostic, not official MOT switches.\nRandom snapshots use seed 42. Disputed events are the first five two-stage-only changes per camera; not a representative sample.\nEach run has independent track IDs. Review persons by GT ID and source appearance, not color alone.\n',encoding='utf-8')
    print('Results:',a.output,flush=True)

if __name__=='__main__':main()
