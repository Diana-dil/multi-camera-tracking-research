"""Experimental two-stage ReID/geometry association. Uses cached features only."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


def solve(cost):
    n,m=cost.shape
    a=np.full((n+m,n+m),1e6,dtype=np.float64)
    a[:n,:m]=cost
    for i in range(n):a[i,m+i]=.25
    for j in range(m):a[n+j,j]=.25
    a[n:,m:]=0
    r,c=linear_sum_assignment(a)
    return [(int(i),int(j)) for i,j in zip(r,c) if i<n and j<m and cost[i,j]<=.5]


def replay(d,e,motion=False,cost_only=False):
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
            predicted=last+np.stack([t['velocity'] for _,t in items])*gaps[:,None] if motion else last
            distances=np.linalg.norm(predicted[:,None,:]-points[None,:,:],axis=2)
            similarities=np.stack([t['embedding'] for _,t in items])@features.T
            geometry=distances/(2*gaps[:,None])
            if cost_only:geometry=np.minimum(geometry,1.0)
            cost=.75*(1-similarities)+.25*geometry
            if not cost_only:cost[distances>2*gaps[:,None]]=1e6
            if motion:
                # Retain the original physical displacement gate as well.
                displacement=np.linalg.norm(last[:,None,:]-points[None,:,:],axis=2)
                cost[displacement>2*gaps[:,None]]=1e6
            pairs=solve(cost)
        assigned=set()
        for i,j in pairs:
            tid,t=items[i];gap=frame-t['frame']
            emb=.8*t['embedding']+.2*features[j];norm=np.linalg.norm(emb)
            if norm>1e-12:emb=emb/norm
            measured=(points[j]-t['xy'])/gap
            velocity=.5*t['velocity']+.5*measured
            speed=np.linalg.norm(velocity)
            if speed>2:velocity=velocity*2/speed
            active[tid]=dict(frame=frame,xy=points[j].copy(),embedding=emb,velocity=velocity)
            ids[indices[j]]=tid;assigned.add(j)
        for j,index in enumerate(indices):
            if j in assigned:continue
            tid=next_id;next_id+=1
            active[tid]=dict(frame=frame,xy=points[j].copy(),embedding=features[j].copy(),velocity=np.zeros(2))
            ids[index]=tid
    assert np.all(ids>=0)
    return ids



def two_stage(d, e):
    xy=d[['ground_x_m','ground_y_m']].to_numpy(float)
    ids=np.full(len(d),-1,dtype=int)
    stages=np.full(len(d),'discarded',dtype=object)
    active={};next_id=1
    for frame, indices in d.groupby('frame_index',sort=True).groups.items():
        indices=np.asarray(indices)
        active={tid:t for tid,t in active.items() if frame-t['frame']<=3}
        items=list(active.items());used=set()
        high=indices[d.loc[indices,'confidence'].to_numpy()>=.25]
        low=indices[d.loc[indices,'confidence'].to_numpy()<.25]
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
                emb=.8*t['embedding']+.2*e[idx];norm=np.linalg.norm(emb)
                if norm>1e-12:emb=emb/norm
                active[tid]=dict(frame=frame,xy=xy[idx].copy(),embedding=emb)
                ids[idx]=tid;stages[idx]=label;used.add(i)
        for idx in high:
            if ids[idx]>=0:continue
            active[next_id]=dict(frame=frame,xy=xy[idx].copy(),embedding=e[idx].copy())
            ids[idx]=next_id;stages[idx]='new_high';next_id+=1
    return ids,stages


def main():
    p=argparse.ArgumentParser(description='Two-stage association using cached features; low-confidence boxes only continue existing tracks.')
    p.add_argument('--run-root',type=Path,required=True,help='The conf=0.10 run folder containing C1/tracked and C3/tracked.')
    p.add_argument('--output',type=Path,default=Path('results')/('two_stage_tracking_'+__import__('datetime').datetime.now().strftime('%Y%m%d_%H%M%S')))
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    prepared={}
    for cam in ['C1','C3']:
        folder=a.run_root/cam/'tracked'
        d=pd.read_csv(folder/'observations.csv').reset_index(drop=True)
        e=np.load(folder/'embeddings.npy',allow_pickle=False)
        if set(d.camera_id)!={cam}:raise ValueError('Wrong camera: '+cam)
        if e.ndim!=2 or not np.isfinite(d.confidence).all() or ((d.confidence<.1)|(d.confidence>1)).any():raise ValueError('Invalid input')
        if d.duplicated(['frame_index','track_id']).any():raise ValueError('Duplicate track/frame')
        baseline=replay(d,e)
        if not np.array_equal(baseline,d.track_id.to_numpy()):raise ValueError('Baseline replay differs for '+cam+'; check features and parameters.')
        prepared[cam]=(d,e)
        print(cam+': baseline reproduced exactly',flush=True)
    a.output.mkdir(parents=True)
    for cam,(d,e) in prepared.items():
        ids,stages=two_stage(d,e)
        out=d.copy();out['original_track_id']=out.track_id;out['track_id']=ids;out['association_stage']=stages
        out=out.drop(columns=[c for c in out if c.startswith('assignment_')])
        folder=a.output/cam/'tracked';folder.mkdir(parents=True)
        out[out.track_id>=0].to_csv(folder/'observations.csv',index=False)
        out[out.track_id<0].to_csv(folder/'discarded_observations.csv',index=False)
        print(cam+': kept='+str((ids>=0).sum())+', low continuations='+str((stages=='low').sum())+', tracks='+str(len(np.unique(ids[ids>=0]))),flush=True)
    import json
    (a.output/'config.json').write_text(json.dumps(dict(source=str(a.run_root),high_conf=.25,low_conf=.1,alpha=.75,max_distance_m=2,max_gap=3,acceptance_cost=.5,embedding_momentum=.8,low_updates_embedding=True),indent=2),encoding='utf-8')
    print('Results:',a.output,flush=True)

if __name__=='__main__':main()
