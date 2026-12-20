"""Run from the project root; compares raw YOLO with saved tracker observations."""
from pathlib import Path
import argparse,json,hashlib
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO
import ultralytics

def match(gt,pr):
    if not len(gt) or not len(pr):return [], np.zeros((len(gt),len(pr)))
    a=np.asarray(gt,float);b=np.asarray(pr,float)
    inter=np.maximum(0,np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2])).prod(2)
    iou=inter/np.maximum(1e-12,(a[:,2:]-a[:,:2]).prod(1)[:,None]+(b[:,2:]-b[:,:2]).prod(1)[None,:]-inter)
    # Maximize valid match count first, then IoU. Invalid edges score zero.
    score=np.where(iou>=.5,min(len(gt),len(pr))+1+iou,0)
    r,c=linear_sum_assignment(-score)
    return [(int(x),int(y)) for x,y in zip(r,c) if iou[x,y]>=.5],iou

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--dataset-root',type=Path,default=Path('data/raw/WILDTRACK'))
    p.add_argument('--baseline-root',type=Path,default=Path('results'))
    p.add_argument('--model',type=Path,default=Path('yolo11n.pt'))
    p.add_argument('--imgsz',type=int,default=1280)
    p.add_argument('--conf',type=float,default=.25)
    p.add_argument('--iou',type=float,default=.70)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if not args.model.is_file():raise FileNotFoundError('Specify the original local model weights with --model')
    args.output.mkdir(parents=True,exist_ok=False)
    model=YOLO(str(args.model));summary=[];raw=[];details=[]
    for cam,frames in {'C1':[20,235,300],'C3':[180,235,1045]}.items():
        obs=pd.read_csv(args.baseline_root/f'wildtrack_tracklets_{cam}'/'observations.csv')
        for frame in frames:
            name=f'{frame:08d}'
            ip=args.dataset_root/'Image_subsets'/cam/(name+'.png')
            if not ip.is_file():raise FileNotFoundError(ip)
            result=model.predict(str(ip),classes=[0],conf=args.conf,iou=args.iou,imgsz=args.imgsz,verbose=False)[0]
            h,w=result.orig_shape
            pred=result.boxes.xyxy.cpu().numpy()
            conf=result.boxes.conf.cpu().numpy()
            ann=json.loads((args.dataset_root/'annotations_positions'/(name+'.json')).read_text())
            gt=[];ids=[]
            for person in ann:
                v=next(v for v in person['views'] if v['viewNum']==int(cam[1:])-1)
                box=[max(0,v['xmin']),max(0,v['ymin']),min(w,v['xmax']),min(h,v['ymax'])]
                if box[2]>box[0] and box[3]>box[1]:gt.append(box);ids.append(person['personID'])
            old=obs.loc[pd.to_numeric(obs.frame_name)==frame,['x1','y1','x2','y2']].to_numpy()
            mr,ir=match(gt,pred);mt,it=match(gt,old)
            gr={g for g,d in mr};gtm={g for g,d in mt}
            summary.append(dict(camera=cam,frame=frame,gt=len(gt),raw_boxes=len(pred),saved_boxes=len(old),raw_tp=len(mr),saved_tp=len(mt),raw_only_gt=len(gr-gtm),saved_only_gt=len(gtm-gr)))
            for k,box in enumerate(pred):raw.append(dict(camera=cam,frame=frame,confidence=float(conf[k]),**dict(zip(['x1','y1','x2','y2'],map(float,box)))))
            for i,pid in enumerate(ids):
                details.append(dict(camera=cam,frame=frame,person_id=pid,raw_matched=i in gr,saved_matched=i in gtm,raw_max_iou=float(ir[i].max()) if len(pred) else 0,saved_max_iou=float(it[i].max()) if len(old) else 0))
    pd.DataFrame(summary).to_csv(args.output/'summary.csv',index=False)
    pd.DataFrame(raw).to_csv(args.output/'raw_detections.csv',index=False)
    pd.DataFrame(details).to_csv(args.output/'gt_comparison.csv',index=False)
    metadata={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    metadata.update(ultralytics_version=ultralytics.__version__,weights_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(),protocol='6 selected diagnostic frames; not a test set. IoU=0.5, cardinality-first matching. Raw float boxes vs stored tracker boxes; borderline rounding differences possible.')
    (args.output/'metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    print(pd.DataFrame(summary).to_string(index=False))
if __name__=='__main__':main()
