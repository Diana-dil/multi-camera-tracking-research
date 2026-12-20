"""Read-only GT verification of cached IDs, followed by real-image rendering.

No model, tracker, association, interpolation, ID correction or bbox correction.
"""
from pathlib import Path
import hashlib
import json
import colorsys
from unittest.mock import patch
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from mct_research.evaluation import _frame_matches
from mct_research.wildtrack_integrity import validate_frame_rows
from mct_research.wildtrack_visibility import valid_bbox

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'data/evaluation/end_to_end/C1_C3_development_fresh_20261001'
OUT = ROOT / 'data/presentation_visuals/C1_C3_verified_20261001'
CAMERAS = ['C1', 'C3']
BOX = ['x1', 'y1', 'x2', 'y2']

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def verify_matcher():
    boxes = pd.DataFrame([[0, 0, 10, 20]]*2, columns=BOX)
    with patch('mct_research.evaluation.box_iou_matrix', return_value=np.array([[.9,.51],[.51,.49]])):
        matches = _frame_matches(boxes, boxes, .5)
        assert {(a,b) for a,b,_ in matches} == {(0,1),(1,0)}
    with patch('mct_research.evaluation.box_iou_matrix', return_value=np.array([[.5]])):
        assert len(_frame_matches(boxes.iloc[:1],boxes.iloc[:1],.5)) == 1

def main():
    verify_matcher()
    manifest_path = ROOT / 'data/evaluation/manifests/WT_C1_C3_GROUND_V1.csv'
    manifest = pd.read_csv(manifest_path, dtype={'frame_name': str})
    assert len(manifest)==400 and manifest.frame_name.is_unique
    assert manifest.frame_ordinal.tolist()==list(range(400))
    assert manifest.split.tolist()==['development']*320+['validation']*40+['test']*40
    dev = manifest[manifest.split=='development'].copy()
    observations_path = RUN / 'global/global_observations.csv'
    observations = pd.read_csv(observations_path,dtype={'frame_name':str})
    observations = validate_frame_rows(observations,manifest)
    assert observations.frame_name.isin(dev.frame_name).all()
    assert not observations.duplicated(['frame_name','camera_id','global_id']).any()
    assert observations.source_row.is_unique
    source_hashes = {str(manifest_path.relative_to(ROOT)):sha(manifest_path),str(observations_path.relative_to(ROOT)):sha(observations_path)}
    for camera in CAMERAS:
        path = RUN / camera / 'observations.csv'
        local = pd.read_csv(path,dtype={'frame_name':str}).sort_values('source_row').reset_index(drop=True)
        global_rows = observations[observations.camera_id==camera].sort_values('source_row').reset_index(drop=True)
        pd.testing.assert_frame_equal(local,global_rows[local.columns],check_dtype=False)
        source_hashes[str(path.relative_to(ROOT))] = sha(path)
    gt_by_frame = {}
    annotation_hashes = {}
    for frame in dev.itertuples():
        path = Path(frame.annotation_path)
        content = path.read_bytes()
        annotation_hashes[frame.frame_name]=hashlib.sha256(content).hexdigest()
        persons = json.loads(content)
        for camera in CAMERAS:
            gt=[]
            for person in persons:
                for view in person['views']:
                    if int(view['viewNum'])==int(camera[1:])-1 and valid_bbox(view):
                        gt.append({'gt_person_id':int(person['personID']),'x1':view['xmin'],'y1':view['ymin'],'x2':view['xmax'],'y2':view['ymax']})
            gt_by_frame[frame.frame_name,camera]=pd.DataFrame(gt,columns=['gt_person_id']+BOX).sort_values('gt_person_id').reset_index(drop=True)
    rows=[]
    for frame in dev.itertuples():
        for camera in CAMERAS:
            predicted = observations[(observations.frame_name==frame.frame_name)&(observations.camera_id==camera)].sort_values('track_id').reset_index(drop=True)
            gt = gt_by_frame[frame.frame_name,camera]
            bindings = {pred_index:(int(gt.iloc[gt_index].gt_person_id),float(iou)) for gt_index,pred_index,iou in _frame_matches(gt,predicted,.5)}
            for index,pred in predicted.iterrows():
                person,iou=bindings.get(index,(None,None))
                rows.append({'frame_name':frame.frame_name,'frame_ordinal':int(frame.frame_ordinal),'gt_person_id':person,'camera_id':camera,'local_track_id':int(pred.track_id),'global_id':int(pred.global_id),'source_row':int(pred.source_row),'detection_id':int(pred.detection_id),'bbox':json.dumps([float(pred[k]) for k in BOX]), **{k:float(pred[k]) for k in BOX},'iou_to_gt':iou,'matched_gt':person is not None})
    bound=pd.DataFrame(rows)
    bound['gt_person_id']=bound.gt_person_id.astype('Int64')
    assert len(bound)==len(observations)
    matched=bound[bound.matched_gt].copy()
    pairs=matched[matched.camera_id=='C1'].merge(matched[matched.camera_id=='C3'],on=['frame_name','frame_ordinal','gt_person_id'],suffixes=('_C1','_C3'),validate='one_to_one')
    verification=pd.DataFrame({'frame_name':pairs.frame_name,'gt_person_id':pairs.gt_person_id,'c1_local_track_id':pairs.local_track_id_C1,'c1_global_id':pairs.global_id_C1,'c1_iou':pairs.iou_to_gt_C1,'c3_local_track_id':pairs.local_track_id_C3,'c3_global_id':pairs.global_id_C3,'c3_iou':pairs.iou_to_gt_C3,'same_global_id':pairs.global_id_C1==pairs.global_id_C3,'frame_ordinal':pairs.frame_ordinal,'c1_source_row':pairs.source_row_C1,'c3_source_row':pairs.source_row_C3})
    stats=[]
    for identity,group in bound.groupby('global_id'):
        known=group[group.matched_gt]
        if known.empty: continue
        frequencies=known.gt_person_id.value_counts()
        dominant=int(frequencies.index[0]); count=int(frequencies.iloc[0])
        camera_stats={}
        for camera in CAMERAS:
            camera_group=known[known.camera_id==camera]
            vc=camera_group.gt_person_id.value_counts()
            camera_stats[f'{camera}_dominant_gt']=int(vc.index[0]) if len(vc) else None
            camera_stats[f'{camera}_matched_count']=len(camera_group)
        verified=verification[(verification.c1_global_id==identity)&(verification.c3_global_id==identity)&(verification.gt_person_id==dominant)]
        stats.append({'global_id':int(identity),'dominant_gt_person_id':dominant,'total_observations':len(group),'matched_observations':len(known),'dominant_matched_observations':count,'matched_purity':count/len(known),'gt_match_coverage':len(known)/len(group),'confirmed_same_person_timestamps':len(verified),**camera_stats})
    stats=pd.DataFrame(stats)
    eligible=stats[(stats.matched_purity>=.95)&(stats.matched_observations>=5)&(stats.confirmed_same_person_timestamps>=5)&(stats.C1_dominant_gt==stats.dominant_gt_person_id)&(stats.C3_dominant_gt==stats.dominant_gt_person_id)].copy()
    assert len(eligible)>=3,'Insufficient automatically verified high-purity IDs'
    eligible=eligible.sort_values(['matched_purity','confirmed_same_person_timestamps','gt_match_coverage','global_id'],ascending=[False,False,False,True])
    OUT.mkdir(parents=True,exist_ok=True)
    bound.to_csv(OUT/'observation_verification.csv',index=False)
    verification.to_csv(OUT/'verification.csv',index=False)
    stats.to_csv(OUT/'global_id_purity.csv',index=False)
    # Reload the CSV: every rendered selection and GT label derives from it.
    verification=pd.read_csv(OUT/'verification.csv',dtype={'frame_name':str})
    bound=pd.read_csv(OUT/'observation_verification.csv',dtype={'frame_name':str})
    selections=[]; used_gt=set()
    for s in eligible.itertuples():
        if int(s.dominant_gt_person_id) in used_gt: continue
        candidates=verification[(verification.c1_global_id==s.global_id)&(verification.c3_global_id==s.global_id)&(verification.gt_person_id==s.dominant_gt_person_id)].copy()
        candidates['min_iou']=candidates[['c1_iou','c3_iou']].min(axis=1)
        chosen=candidates.sort_values(['min_iou','frame_ordinal'],ascending=[False,True]).iloc[0]
        selections.append(chosen.to_dict());used_gt.add(int(s.dominant_gt_person_id))
        if len(selections)==3:break
    failures=verification[~verification.same_global_id].copy()
    failures['min_iou']=failures[['c1_iou','c3_iou']].min(axis=1)
    failure=failures.sort_values(['min_iou','frame_ordinal'],ascending=[False,True]).iloc[0].to_dict()
    assert len(selections)==3
    demo_id=int(selections[0]['c1_global_id']);demo_gt=int(selections[0]['gt_person_id'])
    demo_pairs=verification[(verification.c1_global_id==demo_id)&(verification.c3_global_id==demo_id)&(verification.gt_person_id==demo_gt)]
    # Choose the 20-timestamp development window with most verified pair sightings.
    starts=range(301)
    demo_start=max(starts,key=lambda start:(int(demo_pairs.frame_ordinal.between(start,start+19).sum()),-start))
    demo_frames=dev[dev.frame_ordinal.between(demo_start,demo_start+19)]
    frame_lookup=dev.set_index('frame_name')
    palette={demo_id:(70,215,255)}
    def color(identity):
        if identity not in palette:
            rgb=colorsys.hsv_to_rgb((identity*.61803398875)%1,.55,1)
            palette[identity]=tuple(int(c*255) for c in rgb)
        return palette[identity]
    def font(size):return ImageFont.truetype('C:/Windows/Fonts/arial.ttf',size)
    def render(frame_name,ids,title,person=None):
        frame=frame_lookup.loc[frame_name]
        canvas=Image.new('RGB',(1920,970),'#101827');draw=ImageDraw.Draw(canvas)
        draw.text((24,14),title,font=font(30),fill='white')
        draw.text((24,56),f'Real WILDTRACK | development | frame {frame_name} | saved predictions only',font=font(20),fill='#c9d5e8')
        for j,camera in enumerate(CAMERAS):
            path=Path(frame[f'{camera}_image_path'])
            assert path.parent.name==camera and path.stem==frame_name
            image=Image.open(path).convert('RGB')
            canvas.paste(image.resize((960,540),Image.Resampling.LANCZOS),(960*j,122));draw=ImageDraw.Draw(canvas)
            draw.text((960*j+24,90),camera,font=font(24),fill='white')
            source=observations[(observations.frame_name==frame_name)&(observations.camera_id==camera)&(observations.global_id==ids[camera])]
            assert len(source)<=1
            if source.empty:
                draw.text((960*j+30,755),'No saved observation for this ID',font=font(25),fill='#c9d5e8')
                continue
            row=source.iloc[0]; identity=int(row.global_id);fill=color(identity)
            check=bound[bound.source_row==row.source_row].iloc[0]
            bbox=[float(row[k]) for k in BOX]
            assert bbox==json.loads(check.bbox)
            xy=(bbox[0]/2+960*j,bbox[1]/2+122,bbox[2]/2+960*j,bbox[3]/2+122)
            draw.rectangle(xy,outline=fill,width=4)
            label=f'Global {identity} | Local {int(row.track_id)}'
            width=draw.textbbox((0,0),label,font=font(18))[2]
            tx=max(j*960+8,min(xy[0],(j+1)*960-width-12));ty=max(124,xy[1]-28)
            draw.rectangle((tx-4,ty-3,tx+width+4,ty+23),fill=fill);draw.text((tx,ty),label,font=font(18),fill='black')
            crop=image.crop((max(0,int(bbox[0]-20)),max(0,int(bbox[1]-20)),min(image.width,int(bbox[2]+20)),min(image.height,int(bbox[3]+20))))
            crop.thumbnail((280,230),Image.Resampling.LANCZOS);canvas.paste(crop,(960*j+30,715));draw=ImageDraw.Draw(canvas)
            draw.text((960*j+335,738),f'Predicted global ID: {identity}',font=font(25),fill=fill)
            draw.text((960*j+335,781),f'Local track ID: {int(row.track_id)}',font=font(24),fill='white')
            if pd.notna(check.gt_person_id):
                gt_id=int(check.gt_person_id)
                draw.text((960*j+335,828),f'GT person: {gt_id} | IoU: {check.iou_to_gt:.3f}',font=font(21),fill='#c9d5e8')
                draw.text((tx,min(xy[3]+5,639)),f'GT {gt_id} | IoU {check.iou_to_gt:.2f}',font=font(16),fill='white',stroke_width=1,stroke_fill='black')
            else:
                draw.text((960*j+335,828),'No GT match at IoU >= 0.5',font=font(21),fill='#c9d5e8')
        draw.text((24,672),'Same color = same predicted global ID. Boxes and IDs are unchanged cached outputs.',font=font(21),fill='#c9d5e8')
        return canvas
    for i,chosen in enumerate(selections):
        render(chosen['frame_name'],{'C1':int(chosen['c1_global_id']),'C3':int(chosen['c3_global_id'])},f"Verified SUCCESS | GT person {int(chosen['gt_person_id'])}").save(OUT/f'success_{i+1}.png')
    render(failure['frame_name'],{'C1':int(failure['c1_global_id']),'C3':int(failure['c3_global_id'])},f"Verified FAILURE | same GT person {int(failure['gt_person_id'])}, different global IDs").save(OUT/'failure.png')
    animation=[];temporal=[]
    for frame in demo_frames.itertuples():
        pair=demo_pairs[demo_pairs.frame_name==frame.frame_name]
        assert len(pair)<=1
        for camera in CAMERAS:
            source=observations[(observations.frame_name==frame.frame_name)&(observations.camera_id==camera)&(observations.global_id==demo_id)]
            temporal.append({'frame_name':frame.frame_name,'camera_id':camera,'global_id':demo_id,'observation_present':not source.empty,'source_row':int(source.iloc[0].source_row) if len(source) else None,'local_track_id':int(source.iloc[0].track_id) if len(source) else None,'verified_same_gt_both':not pair.empty})
        animation.append(render(frame.frame_name,{'C1':demo_id,'C3':demo_id},f'Actual temporal observations | global ID {demo_id}').resize((1440,728),Image.Resampling.LANCZOS))
    pd.DataFrame(temporal).to_csv(OUT/'temporal_observations.csv',index=False)
    animation[0].save(OUT/'verified_temporal_demo.gif',save_all=True,append_images=animation[1:],duration=650,loop=0,optimize=False)
    with Image.open(OUT/'verified_temporal_demo.gif') as gif:assert gif.n_frames==20
    record={'selection_policy':'automatic: matched purity >= .95, >=5 paired timestamps, same dominant GT in C1/C3; rank purity then paired timestamps then coverage; representative frame maximizes min camera IoU; no manual selection','purity_denominator':'GT-matched observations only; unmatched observations not evidence of purity and reported separately as coverage','matcher':'mct_research.evaluation._frame_matches, IoU >= 0.5, invalid edges masked BEFORE Hungarian','source_sha256':source_hashes,'development_annotation_sha256':annotation_hashes,'successes':selections,'failure':failure,'temporal_global_id':demo_id,'temporal_gt_person_id':demo_gt,'temporal_frame_names':demo_frames.frame_name.tolist(),'demo_verified_pair_timestamps':int(demo_pairs.frame_ordinal.between(demo_start,demo_start+19).sum()),'verified_pair_timestamps_total':len(demo_pairs),'verification_rows':len(verification),'observation_verification_rows':len(bound)}
    (OUT/'evidence.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
    lines=['# Real WILDTRACK cross-camera verification','', 'Это реальные C1/C3 images и неизменённые bbox/IDs fresh fused baseline. Модели, tracker и association не запускались. GT привязка — только diagnostic verification.','', 'CSV сначала сохранены, затем прочитаны для выбора всех изображений. `verification.csv` содержит все jointly matched GT person-timestamps; `observation_verification.csv` содержит каждый исходный observation, включая unmatched с пустым GT.','', 'Purity = доля dominant GT среди IoU-matched observations. Unmatched не считаются правильными: отдельно указана coverage. Требование успеха: обе камеры имеют тот же dominant GT, matched purity >=95%, не менее пяти подтверждённых пар timestamps.','']
    for i,chosen in enumerate(selections):
        identity=int(chosen['c1_global_id']);s=stats[stats.global_id==identity].iloc[0]
        frames=verification[(verification.c1_global_id==identity)&(verification.c3_global_id==identity)&(verification.gt_person_id==chosen['gt_person_id'])]
        lines += [f"## success_{i+1}.png",f"GT person **{int(chosen['gt_person_id'])}**, predicted global ID **{identity}**. Frame **{chosen['frame_name']}**; local C1={int(chosen['c1_local_track_id'])}, C3={int(chosen['c3_local_track_id'])}; IoU={chosen['c1_iou']:.3f}/{chosen['c3_iou']:.3f}.",f"Подтверждено на **{len(frames)}** timestamps. Matched purity={s.matched_purity:.2%}; GT match coverage={s.gt_match_coverage:.2%}; matched observations={int(s.matched_observations)}.", 'Полный список frame_name: '+', '.join(frames.frame_name.tolist()),'']
    lines += ['## failure.png',f"GT person {int(failure['gt_person_id'])}; frame {failure['frame_name']}; C1 local/global {int(failure['c1_local_track_id'])}/{int(failure['c1_global_id'])}, C3 local/global {int(failure['c3_local_track_id'])}/{int(failure['c3_global_id'])}; IoU {failure['c1_iou']:.3f}/{failure['c3_iou']:.3f}. Это два GT-matched observations одного человека с разными predicted global IDs.",'','## verified_temporal_demo.gif',f"Global ID {demo_id}, dominant GT person {demo_gt}; 20 consecutive development timestamps {demo_frames.frame_name.iloc[0]}—{demo_frames.frame_name.iloc[-1]}, шаг 5. В этом окне {record['demo_verified_pair_timestamps']} timestamps подтверждены в обеих камерах. Рисуются только существующие observations; отсутствующий bbox не интерполируется. Сохранённые неподтверждённые/ошибочные GT привязки не исправляются; подпись всегда сообщает фактический match. 650 ms на кадр — демонстрационное замедление.",'','Полные таблицы: verification.csv, observation_verification.csv, global_id_purity.csv, temporal_observations.csv. SHA256 источников и точный selection policy: evidence.json.']
    (OUT/'README_VERIFICATION.md').write_text('\n\n'.join(lines),encoding='utf-8')
    print(eligible.head(12).to_string(index=False))
    print('SUCCESS:',json.dumps(selections,indent=2))
    print('FAILURE:',json.dumps(failure,indent=2))
    print('TEMPORAL:',demo_id,demo_gt,demo_frames.frame_name.iloc[0],demo_frames.frame_name.iloc[-1],record['demo_verified_pair_timestamps'])
    print('Rows:',len(bound),len(verification),'Output:',OUT)

if __name__=='__main__':main()
