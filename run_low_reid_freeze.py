"""Test freezing ReID updates on low-confidence detections in deduplicated two-stage tracking.
No inference or GT is used in association. GT is used only for the report.
Both variants use the same suppression: low conf <0.25, high conf >=0.25, IoU >=0.65 and cosine >=0.90.
The sole association change: low-confidence matches do not update the track embedding.
A confidence=0.25 reference is replayed from the same cached features.
Run from the repository root using its existing virtual environment.
"""
import argparse
from pathlib import Path
from datetime import datetime
import json
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


BOX=["x1","y1","x2","y2"]


def solve(cost):
    n,m=cost.shape
    a=np.full((n+m,n+m),1e6,dtype=np.float64)
    a[:n,:m]=cost
    for i in range(n):a[i,m+i]=.25
    for j in range(m):a[n+j,j]=.25
    a[n:,m:]=0
    r,c=linear_sum_assignment(a)
    return [(int(i),int(j)) for i,j in zip(r,c) if i<n and j<m and cost[i,j]<=.5]


def replay(d,e):
    if len(d)!=len(e) or not np.isfinite(e).all():raise ValueError('Invalid features')
    if not np.array_equal(d.embedding_index.to_numpy(),np.arange(len(d))):raise ValueError('Feature row order differs')
    xy=d[['ground_x_m','ground_y_m']].to_numpy(float)
    if not np.isfinite(xy).all():raise ValueError('Non-finite ground coordinates')
    ids=np.full(len(d),-1,dtype=int);active={};next_id=1
    for frame,indices in d.groupby('frame_index',sort=True).groups.items():
        indices=np.asarray(indices);points=xy[indices];features=e[indices]
        active={tid:t for tid,t in active.items() if frame-t['frame']<=3}
        items=list(active.items());pairs=[]
        if items:
            gaps=np.array([frame-t['frame'] for _,t in items],dtype=float)
            last=np.stack([t['xy'] for _,t in items])
            distances=np.linalg.norm(last[:,None,:]-points[None,:,:],axis=2)
            similarities=np.stack([t['embedding'] for _,t in items])@features.T
            geometry=distances/(2*gaps[:,None])
            cost=.75*(1-similarities)+.25*geometry
            cost[distances>2*gaps[:,None]]=1e6
            pairs=solve(cost)
        assigned=set()
        for i,j in pairs:
            tid,t=items[i];gap=frame-t['frame']
            emb=.8*t['embedding']+.2*features[j];norm=np.linalg.norm(emb)
            if norm>1e-12:emb=emb/norm
            active[tid]=dict(frame=frame,xy=points[j].copy(),embedding=emb)
            ids[indices[j]]=tid;assigned.add(j)
        for j,index in enumerate(indices):
            if j in assigned:continue
            tid=next_id;next_id+=1
            active[tid]=dict(frame=frame,xy=points[j].copy(),embedding=features[j].copy())
            ids[index]=tid
    assert np.all(ids>=0)
    return ids



def two_stage(d, e, suppress=False, update_low_embedding=True):
    xy=d[['ground_x_m','ground_y_m']].to_numpy(float)
    ids=np.full(len(d),-1,dtype=int)
    stages=np.full(len(d),'discarded',dtype=object)
    active={};next_id=1;audit=[]
    unit=e/np.maximum(np.linalg.norm(e,axis=1,keepdims=True),1e-12)
    for frame, indices in d.groupby('frame_index',sort=True).groups.items():
        indices=np.asarray(indices)
        active={tid:t for tid,t in active.items() if frame-t['frame']<=3}
        items=list(active.items());used=set()
        high=indices[d.loc[indices,'confidence'].to_numpy()>=.25]
        low=indices[d.loc[indices,'confidence'].to_numpy()<.25]
        if suppress and len(high) and len(low):
            overlap=pairwise_iou(d.loc[low,BOX].to_numpy(),d.loc[high,BOX].to_numpy())
            similarity=unit[low]@unit[high].T
            eligible=(overlap>=.65)&(similarity>=.90)
            removed=eligible.any(axis=1)
            for j in np.where(removed)[0]:
                h=int(np.argmax(np.where(eligible[j],overlap[j],-1)))
                idx=int(low[j]);strong=int(high[h]);stages[idx]='suppressed_duplicate'
                audit.append(dict(frame_name=int(d.loc[idx,'frame_name']),embedding_index=idx,
                                  high_embedding_index=strong,overlap_iou=float(overlap[j,h]),
                                  reid_similarity=float(similarity[j,h])))
            low=low[~removed]
        for label,candidates in [('high',high),('low',low)]:
            available=[i for i in range(len(items)) if i not in used]
            if not available or not len(candidates):continue
            gaps=np.array([frame-items[i][1]['frame'] for i in available],dtype=float)
            last=np.stack([items[i][1]['xy'] for i in available])
            distances=np.linalg.norm(last[:,None,:]-xy[candidates][None,:,:],axis=2)
            similarity=np.stack([items[i][1]['embedding'] for i in available])@e[candidates].T
            cost=.75*(1-similarity)+.25*distances/(2*gaps[:,None])
            cost[distances>2*gaps[:,None]]=1e6
            for row,col in solve(cost):
                i=available[row];idx=candidates[col];tid,t=items[i]
                if label=='low' and not update_low_embedding:
                    emb=t['embedding'].copy()
                else:
                    emb=.8*t['embedding']+.2*e[idx];norm=np.linalg.norm(emb)
                    if norm>1e-12:emb=emb/norm
                active[tid]=dict(frame=frame,xy=xy[idx].copy(),embedding=emb)
                ids[idx]=tid;stages[idx]=label;used.add(i)
        for idx in high:
            if ids[idx]>=0:continue
            active[next_id]=dict(frame=frame,xy=xy[idx].copy(),embedding=e[idx].copy())
            ids[idx]=next_id;stages[idx]='new_high';next_id+=1
    return ids,stages,pd.DataFrame(audit,columns=["frame_name","embedding_index","high_embedding_index","overlap_iou","reid_similarity"])


def pairwise_iou(a,b):
    a=np.asarray(a,float).reshape(-1,4);b=np.asarray(b,float).reshape(-1,4)
    inter=np.maximum(0,np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2])).prod(axis=2)
    area_a=np.maximum(0,a[:,2:]-a[:,:2]).prod(axis=1)
    area_b=np.maximum(0,b[:,2:]-b[:,:2]).prod(axis=1)
    return inter/np.maximum(1e-12,area_a[:,None]+area_b[None,:]-inter)


def gt_boxes(root,cam,frame):
    people=json.loads((root/'annotations_positions'/f'{frame:08d}.json').read_text(encoding='utf-8'))
    ids=[];boxes=[]
    for person in people:
        view=next((v for v in person['views'] if int(v['viewNum'])==int(cam[1:])-1),None)
        if view is None:continue
        box=[float(view[k]) for k in ['xmin','ymin','xmax','ymax']]
        if box[0]<0 or box[1]<0 or box[2]<=box[0] or box[3]<=box[1]:continue
        ids.append(int(person['personID']));boxes.append(box)
    return ids,np.asarray(boxes).reshape(-1,4)


def match_gt(iou):
    if not iou.size:return []
    score=np.where(iou>=.5,min(iou.shape)+1+iou,0)
    r,c=linear_sum_assignment(-score)
    return [(int(i),int(j)) for i,j in zip(r,c) if iou[i,j]>=.5]


def metrics(matches):
    if matches.empty:return dict(gt_matches=0,weighted_purity=float('nan'),fragmentations=0,diagnostic_id_changes=0)
    counts=matches.groupby(['track_id','gt_id']).size()
    purity=float(counts.groupby(level=0).max().sum()/len(matches))
    fragments=int((matches.groupby('gt_id').track_id.nunique()-1).sum())
    changes=0
    for _,x in matches.groupby('gt_id'):
        ids=x.sort_values('frame_name').track_id.to_numpy();changes+=int((ids[1:]!=ids[:-1]).sum())
    return dict(gt_matches=len(matches),weighted_purity=purity,fragmentations=fragments,diagnostic_id_changes=changes)


def evaluate(d,ids,gt):
    rows=[];duplicate_frames=0
    for frame,index in d.groupby('frame_name',sort=True).groups.items():
        index=np.asarray(index);index=index[ids[index]>=0]
        people,boxes=gt[int(frame)];iou=pairwise_iou(boxes,d.loc[index,BOX].to_numpy())
        if iou.size:
            best=iou.argmax(axis=0)
            duplicate_frames+=sum(int(((iou[k]>=.5)&(best==k)).sum()>1) for k in range(len(people)))
        for i,j in match_gt(iou):
            idx=int(index[j]);rows.append(dict(frame_name=int(frame),gt_id=people[i],track_id=int(ids[idx]),embedding_index=idx,iou=float(iou[i,j])))
    matched=pd.DataFrame(rows,columns=['frame_name','gt_id','track_id','embedding_index','iou'])
    summary=metrics(matched)
    summary.update(observations=int((ids>=0).sum()),tracks=int(len(np.unique(ids[ids>=0]))),gt_frames_with_multiple_best_candidates=int(duplicate_frames))
    return matched,summary


def matched_keys(d):return set(zip(d.frame_name.astype(int),d.gt_id.astype(int)))


def write_run(folder,d,ids,stages):
    folder.mkdir(parents=True)
    out=d.copy();out['original_track_id']=out.track_id;out['track_id']=ids;out['association_stage']=stages
    out=out.drop(columns=[c for c in out if c.startswith('assignment_')])
    out[out.track_id>=0].to_csv(folder/'observations.csv',index=False)
    out[out.track_id<0].to_csv(folder/'discarded_observations.csv',index=False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-root',type=Path,default=Path('results/raw_input_tracking_20260930_121407'))
    p.add_argument('--dataset-root',type=Path,default=Path('data/raw/WILDTRACK'))
    p.add_argument('--video',action='store_true',help='Create before/after videos and selected snapshots using source PNG images.')
    p.add_argument('--output',type=Path,default=Path('results')/('low_reid_freeze_'+datetime.now().strftime('%Y%m%d_%H%M%S')))
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    prepared={}
    # Check both cameras and annotations before creating results.
    for cam in ['C1','C3']:
        folder=a.run_root/cam/'tracked'
        d=pd.read_csv(folder/'observations.csv').reset_index(drop=True)
        e=np.load(folder/'embeddings.npy',allow_pickle=False)
        if set(d.camera_id)!={cam}:raise ValueError('Wrong camera: '+cam)
        if e.ndim!=2 or not np.isfinite(d.confidence).all() or ((d.confidence<.1)|(d.confidence>1)).any():raise ValueError('Invalid input: '+cam)
        if not np.isfinite(d[BOX].to_numpy()).all() or ((d.x2<=d.x1)|(d.y2<=d.y1)).any():raise ValueError('Invalid boxes: '+cam)
        if d.duplicated(['frame_index','track_id']).any():raise ValueError('Duplicate track/frame: '+cam)
        if (np.linalg.norm(e,axis=1)<1e-12).any():raise ValueError('Zero feature: '+cam)
        baseline=replay(d,e)
        if not np.array_equal(baseline,d.track_id.to_numpy()):raise ValueError('Baseline replay differs for '+cam+'; check features and parameters.')
        gt={int(frame):gt_boxes(a.dataset_root,cam,int(frame)) for frame in d.frame_name.unique()}
        if a.video:
            import cv2
            from PIL import Image
            images={int(p.stem):p for p in (a.dataset_root/'Image_subsets'/cam).glob('*.png') if p.stem.isdigit()}
            if set(gt)-set(images):raise ValueError('Missing source images for '+cam)
        prepared[cam]=(d,e,gt)
        print(cam+': original tracking reproduced exactly',flush=True)
    a.output.mkdir(parents=True);summaries=[];coverage=[]
    for cam,(d,e,gt) in prepared.items():
        print(cam+': comparing low ReID updates ON vs OFF with identical suppression',flush=True)
        before,old_stages,old_audit=two_stage(d,e,suppress=True)
        after,new_stages,audit=two_stage(d,e,suppress=True,update_low_embedding=False)
        if not old_audit.equals(audit):raise AssertionError('Suppression changed between variants')
        high_indices=d.index[d.confidence>=.25].to_numpy()
        high=d.loc[high_indices].copy().reset_index(drop=True)
        high['embedding_index']=np.arange(len(high))
        conf025=np.full(len(d),-1,dtype=int)
        conf025[high_indices]=replay(high,e[high_indices])
        folder=a.output/cam
        write_run(folder/'tracked',d,after,new_stages)
        write_run(folder/'reference_low_update'/'tracked',d,before,old_stages)
        write_run(folder/'reference_conf025'/'tracked',d,conf025,np.where(conf025>=0,'conf025','below_conf025'))
        audit.insert(0,'camera',cam);audit.to_csv(folder/'suppressed_boxes.csv',index=False)
        old_match,old_summary=evaluate(d,before,gt);new_match,new_summary=evaluate(d,after,gt)
        baseline_match,baseline_summary=evaluate(d,conf025,gt)
        baseline_match.to_csv(folder/'conf025_gt_matches.csv',index=False)
        old_match.to_csv(folder/'reference_gt_matches.csv',index=False);new_match.to_csv(folder/'gt_matches.csv',index=False)
        for run,summary in [('before',old_summary),('after',new_summary),('conf025',baseline_summary)]:
            summaries.append(dict(camera=cam,run=run,scope='all',**summary))
        common=matched_keys(old_match)&matched_keys(new_match)
        for run,m in [('before',old_match),('after',new_match)]:
            selected=np.array([(int(f),int(g)) in common for f,g in zip(m.frame_name,m.gt_id)],dtype=bool)
            summaries.append(dict(camera=cam,run=run,scope='common_gt',**metrics(m.loc[selected])))
        common025=common&matched_keys(baseline_match)
        for run,m in [('before',old_match),('after',new_match),('conf025',baseline_match)]:
            selected=np.array([(int(f),int(g)) in common025 for f,g in zip(m.frame_name,m.gt_id)],dtype=bool)
            summaries.append(dict(camera=cam,run=run,scope='common_with_conf025',**metrics(m.loc[selected])))
        old_keys=matched_keys(old_match);new_keys=matched_keys(new_match)
        for reason,keys in [('lost',old_keys-new_keys),('gained',new_keys-old_keys)]:
            for frame,person in sorted(keys):coverage.append(dict(camera=cam,reason=reason,frame_name=frame,gt_id=person))
        # GT coverage of the full detection pool, independent of association.
        pool_ids=np.arange(1,len(d)+1);filtered=pool_ids.copy()
        filtered[np.where(new_stages=='suppressed_duplicate')[0]]=-1
        full,_=evaluate(d,pool_ids,gt);kept,_=evaluate(d,filtered,gt)
        potential_loss=matched_keys(full)-matched_keys(kept)
        for frame,person in sorted(potential_loss):coverage.append(dict(camera=cam,reason='detection_pool_lost',frame_name=frame,gt_id=person))
        print(cam+': suppressed='+str(len(audit))+', tracking GT lost='+str(len(old_keys-new_keys))+', gained='+str(len(new_keys-old_keys))+', detection-pool GT lost='+str(len(potential_loss)),flush=True)
        # Fixed, inspectable examples for visual review; includes the known C1 duplicate.
        sample={30,35,40,45,80,700,705,710} if cam=='C1' else set()
        sample.update(int(v) for v in audit.frame_name.head(3))
        sample.update(f for f,g in sorted(old_keys-new_keys)[:3])
        sample&=set(gt)
        if a.video:make_video(a.dataset_root,cam,folder,d,before,after,old_match,new_match,gt,audit,sample)
        (folder/'review_frames.json').write_text(json.dumps(sorted(sample),indent=2),encoding='utf-8')
    summary=pd.DataFrame(summaries);summary.to_csv(a.output/'summary.csv',index=False)
    pd.DataFrame(coverage,columns=['camera','reason','frame_name','gt_id']).to_csv(a.output/'coverage_changes.csv',index=False)
    config=dict(source=str(a.run_root.resolve()),dataset=str(a.dataset_root.resolve()),high_conf=.25,low_conf=.1,suppression_iou=.65,suppression_cosine=.90,
                suppression_reference='all high-confidence detections in the same frame',alpha=.75,max_distance_m=2,max_gap=3,acceptance_cost=.5,embedding_momentum=.8,low_updates_embedding=False,reference_low_updates_embedding=True,
                conf025_reference='Replay of high-confidence detections using the same original cached embeddings',
                embeddings='Original source embeddings.npy; embedding_index retains source indices',gt_used_for_tracking=False)
    (a.output/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    (a.output/'README.txt').write_text(
        'Experiment: low-confidence detections continue tracks and update frame/position, but do not update ReID embeddings.\n'
        'BEFORE uses low ReID updates; AFTER freezes them. Both use identical deduplication (IoU >=0.65 AND cosine >=0.90).\n'
        'All gates, costs, thresholds and high-confidence updates are unchanged. Ground truth is used only after tracking.\n'
        'Reference conf025 replays only confidence >=0.25 boxes using features from the same full source cache; it need not reproduce a separately extracted conf025 feature run exactly.\n'
        'summary.csv: all = full outputs; common_gt = GT/frame pairs shared by BEFORE/AFTER; common_with_conf025 = pairs shared by all three variants.\n'
        'GT matching maximizes count of IoU >=0.5 pairs, then IoU, using unmodified valid GT boxes.\n'
        'Diagnostic ID changes include ambiguity between overlapping boxes and gaps; these are not official MOT switches.\n'
        'Suppressed-box candidates are not verified duplicates. Both variants use identical candidates.\n'
        'Output embedding_index still references the original source embeddings.npy; features are not copied.\n'
        'Videos: left = low ReID updates ON, right = OFF. Track IDs are independent.\n',encoding='utf-8')
    print(summary[summary.scope=='all'].to_string(index=False),flush=True)
    print('Results:',a.output,flush=True)
    print('Please share summary.csv and coverage_changes.csv from this folder.',flush=True)



def review_image(source,cam,frame,d,before,after,old_match,new_match,gt,suppressed):
    from PIL import Image,ImageDraw,ImageFont
    width=960;scale=width/source.width;height=round(source.height*scale)
    canvas=Image.new('RGB',(width*2,height+110),(18,18,18))
    try:font=ImageFont.truetype('C:/Windows/Fonts/consola.ttf',16)
    except OSError:
        try:font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',16)
        except OSError:font=ImageFont.load_default()
    indices=d.index[d.frame_name==frame].to_numpy()
    for panel,(label,ids,matches) in enumerate([('low ReID update ON',before,old_match),('low ReID update OFF',after,new_match)]):
        image=Image.new('RGB',(width,height+60),(18,18,18));image.paste(source.resize((width,height)),(0,60));draw=ImageDraw.Draw(image)
        selected=indices[ids[indices]>=0]
        match=matches[matches.frame_name==frame];lookup=dict(zip(match.embedding_index.astype(int),match.gt_id.astype(int)))
        draw.text((8,5),f'{cam} frame={frame:08d} | {label}',font=font,fill='white')
        draw.text((8,28),f'boxes={len(selected)} matches={len(match)} suppressed={suppressed}',font=font,fill='white')
        def box(b):return (round(b[0]*scale),60+round(b[1]*scale),round(b[2]*scale),60+round(b[3]*scale))
        people,boxes=gt[frame]
        for person,b in zip(people,boxes):
            rect=box(b);draw.rectangle(rect,outline=(0,255,255),width=1)
            draw.text((max(0,rect[0]),max(60,rect[3]-17)),f'G{person}',font=font,fill=(0,255,255))
        for idx in selected:
            row=d.loc[idx];tid=int(ids[idx]);rect=box(row[BOX].to_numpy(float))
            color=tuple(int(v) for v in np.random.default_rng(tid).integers(100,256,3))
            draw.rectangle(rect,outline=color,width=2)
            text=f'T{tid} G{lookup.get(int(idx),"?")} c{row.confidence:.2f}'
            tx=min(max(0,rect[0]),width-230);ty=max(60,min(rect[1]-19,height+40))
            draw.rectangle((tx,ty,tx+draw.textlength(text,font=font)+4,ty+19),fill='black')
            draw.text((tx+2,ty),text,font=font,fill=color)
        canvas.paste(image,(panel*width,0))
    draw=ImageDraw.Draw(canvas)
    draw.text((8,height+65),'Cyan = GT; colored = tracking. Track IDs are independent across panels.',font=font,fill='white')
    draw.text((8,height+87),'G? = unmatched at IoU 0.5; may be a real person outside annotated coverage.',font=font,fill='white')
    return canvas


def make_video(root,cam,folder,d,before,after,old_match,new_match,gt,audit,samples):
    import cv2
    from PIL import Image
    images={int(p.stem):p for p in (root/'Image_subsets'/cam).glob('*.png') if p.stem.isdigit()}
    suppression=audit.groupby('frame_name').size().to_dict();writer=None
    try:
        for step,frame in enumerate(sorted(gt)):
            with Image.open(images[frame]) as source:
                image=review_image(source.convert('RGB'),cam,frame,d,before,after,old_match,new_match,gt,suppression.get(frame,0))
            if writer is None:
                writer=cv2.VideoWriter(str(folder/'comparison.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),2.0,image.size)
                if not writer.isOpened():raise RuntimeError('MP4 writer unavailable')
            writer.write(cv2.cvtColor(np.asarray(image),cv2.COLOR_RGB2BGR))
            if frame in samples:image.save(folder/f'frame_{frame:08d}.jpg',quality=95)
            if (step+1)%50==0:print(cam+': video '+str(step+1)+'/'+str(len(gt)),flush=True)
    finally:
        if writer is not None:writer.release()


if __name__=='__main__':main()
