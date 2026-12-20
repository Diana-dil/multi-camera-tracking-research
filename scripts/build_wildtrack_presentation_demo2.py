"""Build DEMO-2 from cached development predictions and verified GT bindings."""
from pathlib import Path
import hashlib
import importlib.util
import json
import subprocess
import sys
import cv2
import pandas as pd
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'data/evaluation/end_to_end/C1_C3_development_fresh_20261001'
VERIFIED=ROOT/'data/presentation_visuals/C1_C3_verified_20261001'
OUT=ROOT/'data/demo/presentation_20261001'

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    evidence=json.loads((VERIFIED/'evidence.json').read_text(encoding='utf-8'))
    for relative,expected in evidence['source_sha256'].items():
        assert hashlib.sha256((ROOT/relative).read_bytes()).hexdigest()==expected, 'Verification sources changed; stop'
    manifest=pd.read_csv(ROOT/'data/evaluation/manifests/WT_C1_C3_GROUND_V1.csv',dtype={'frame_name':str})
    dev=manifest[manifest.split=='development'].set_index('frame_ordinal')
    obs=pd.read_csv(RUN/'global/global_observations.csv',dtype={'frame_name':str})
    assert obs.frame_name.isin(dev.frame_name).all()
    verified=pd.read_csv(VERIFIED/'verification.csv',dtype={'frame_name':str})
    purity=pd.read_csv(VERIFIED/'global_id_purity.csv')
    eligible=set(purity.loc[purity.matched_purity>=.95,'global_id'])
    success=verified[verified.same_global_id & verified.c1_global_id.isin(eligible) & verified.c1_local_track_id.ne(verified.c3_local_track_id)]
    runs=[]
    keys=['gt_person_id','c1_global_id','c1_local_track_id','c3_local_track_id']
    for key,group in success.groupby(keys):
        ordered=group.sort_values('frame_ordinal')
        for _,segment in ordered.groupby(ordered.frame_ordinal.diff().ne(1).cumsum()):
            if len(segment)>=5:runs.append((len(segment),key,segment))
    assert runs, 'No verified consecutive success with distinct local IDs'
    runs.sort(key=lambda item:(-item[0],item[1]))
    _,key,chosen=runs[0]
    chosen=chosen.iloc[:30].copy()
    gt,identity,local1,local3=map(int,key)
    focus_start=int(chosen.frame_ordinal.min());focus_end=int(chosen.frame_ordinal.max())
    full_start=max(0,focus_start-5);full_end=min(319,max(focus_end+5,full_start+39))
    failures=verified[~verified.same_global_id].copy()
    failures['min_iou']=failures[['c1_iou','c3_iou']].min(axis=1)
    failure=failures.sort_values(['min_iou','frame_ordinal'],ascending=[False,True]).iloc[0]
    verification_rows=[]
    for kind,table in [('SUCCESS',chosen),('FAILURE',pd.DataFrame([failure]))]:
        for row in table.itertuples():
            for cam in ['c1','c3']:
                verification_rows.append({'frame_name':row.frame_name,'gt_person_id':int(row.gt_person_id),'camera_id':cam.upper(),'local_track_id':int(getattr(row,f'{cam}_local_track_id')),'global_id':int(getattr(row,f'{cam}_global_id')),'iou_to_gt':float(getattr(row,f'{cam}_iou')),'same_global_id_across_cameras':kind=='SUCCESS','case_type':kind})
    pd.DataFrame(verification_rows).to_csv(OUT/'verification.csv',index=False)
    summary={'gt_person_id':gt,'c1_local_track_id':local1,'c3_local_track_id':local3,'global_id':identity,'first_frame_name':chosen.iloc[0].frame_name,'last_frame_name':chosen.iloc[-1].frame_name,'num_verified_timestamps':len(chosen)}
    pd.DataFrame([summary]).to_csv(OUT/'success_summary.csv',index=False)
    # The existing visualizer uses camera-frame intersection; verify it cannot
    # remove any manifest timestamp from either chosen interval in this run.
    for start,end in [(full_start,full_end),(focus_start,focus_end)]:
        expected=set(range(start,end+1))
        for camera in ['C1','C3']:
            actual=set(obs.loc[(obs.camera_id==camera)&obs.frame_index.between(start,end),'frame_index'])
            assert actual==expected,'Visualizer would omit an empty camera frame; stop'
        for frame in dev.loc[start:end].itertuples():
            for camera in ['C1','C3']:
                assert Path(getattr(frame,f'{camera}_image_path')).is_file()
    common=[sys.executable,str(ROOT/'scripts/visualize_wildtrack_global_tracks.py'),'--global-observations',str(RUN/'global/global_observations.csv'),'--global-tracks',str(RUN/'global/global_tracks.csv'),'--dataset-root',str(ROOT/'data/raw/WILDTRACK'),'--camera-a','C1','--camera-b','C3','--fps','2','--panel-width','960','--show','all','--min-global-observations','1','--show-local-ids']
    commands=[common+['--start-frame-ordinal',str(full_start),'--end-frame-ordinal',str(full_end),'--output',str(OUT/'01_full_system.mp4')],common+['--start-frame-ordinal',str(focus_start),'--end-frame-ordinal',str(focus_end),'--highlight-global-id',str(identity),'--verified-gt-person',str(gt),'--output',str(OUT/'02_focus_success.mp4')]]
    for command in commands:
        print('EXECUTE:',subprocess.list2cmdline(command),flush=True)
        subprocess.run(command,cwd=ROOT,check=True)
    spec=importlib.util.spec_from_file_location('visualizer',ROOT/'scripts/visualize_wildtrack_global_tracks.py')
    visualizer=importlib.util.module_from_spec(spec);spec.loader.exec_module(visualizer)
    frame=dev.loc[int(failure.frame_ordinal)]
    panels=[]
    for camera,identity_column in [('C1','c1_global_id'),('C3','c3_global_id')]:
        image=cv2.imread(str(frame[f'{camera}_image_path']))
        rows=obs[(obs.frame_name==failure.frame_name)&(obs.camera_id==camera)]
        panels.append(visualizer.annotate_panel(image,rows,camera,failure.frame_name,True,int(failure[identity_column]),960,int(failure.gt_person_id)))
    combined=np.hstack(panels)
    banner=np.full((65,combined.shape[1],3),(24,18,14),dtype=np.uint8)
    cv2.putText(banner,f'Same GT person {int(failure.gt_person_id)}, different predicted global IDs',(18,40),cv2.FONT_HERSHEY_SIMPLEX,.85,(255,255,255),2,cv2.LINE_AA)
    assert cv2.imwrite(str(OUT/'03_failure_example.png'),np.vstack([banner,combined]))
    render_checks=[]
    for path,start,end in [(OUT/'01_full_system.mp4',full_start,full_end),(OUT/'02_focus_success.mp4',focus_start,focus_end)]:
        cap=cv2.VideoCapture(str(path));assert cap.isOpened()
        count=0
        while True:
            ok,decoded=cap.read()
            if not ok:break
            assert decoded.shape[:2]==(650,1920)
            count+=1
            if count in [1,(end-start+2)//2,end-start+1]:
                # Decode samples for visual QA, never use as predictions.
                import tempfile
                cv2.imwrite(str(Path(tempfile.gettempdir())/f'{path.stem}_qa_{count}.png'),decoded)
        cap.release();assert count==end-start+1
        render_checks.append({'file':path.name,'decoded_frames':count,'fps':2,'size':[1920,650]})
    for relative,expected in evidence['source_sha256'].items():
        assert hashlib.sha256((ROOT/relative).read_bytes()).hexdigest()==expected
    (OUT/'render_provenance.json').write_text(json.dumps({'source':'fresh development end-to-end outputs, not a fresh raw-image demo rerun','commands':commands,'source_sha256':evidence['source_sha256'],'render_checks':render_checks,'success':summary,'all_observations':True,'minimum_global_observations':1,'interpolation':False,'manual_ids':False},indent=2),encoding='utf-8')
    report=f'''# DEMO-2

Источник: fresh development end-to-end outputs `{RUN.relative_to(ROOT)}`. Отдельного fresh demo-run нет; модели и association не перезапускались.

- Основное видео: `{dev.loc[full_start,'frame_name']}`—`{dev.loc[full_end,'frame_name']}`, {full_end-full_start+1} timestamps, 2 fps. Все сохранённые tracked observations C1/C3, включая короткие и не объединённые треки.
- Focus: GT person **{gt}**, C1 local **{local1}**, C3 local **{local3}**, GLOBAL **{identity}**. Подтверждено на **{len(chosen)} consecutive timestamps** `{summary['first_frame_name']}`—`{summary['last_frame_name']}` по IoU>=0.5. Выбор автоматический: самый длинный consecutive segment с фиксированными разными local IDs, одним global ID и matched purity>=95%; показаны первые максимум 30 timestamps.
- Failure: GT person **{int(failure.gt_person_id)}**, frame **{failure.frame_name}**, C1 local/global **{int(failure.c1_local_track_id)}/{int(failure.c1_global_id)}**, C3 **{int(failure.c3_local_track_id)}/{int(failure.c3_global_id)}**. Автоматически выбран по наибольшему минимальному IoU двух камер.
- Созданы `01_full_system.mp4`, `02_focus_success.mp4`, `03_failure_example.png`, `verification.csv`, `success_summary.csv`, `WHAT_TO_SAY.md`.
- Ground-plane video пропущено, чтобы сохранить простой двухкамерный demo.
- Все люди остаются видимы в focus и failure: остальные predictions менее акцентированы, но не отфильтрованы. GT boxes отсутствуют. GT identity в focus — только маленькая verification подпись.
- ID вручную не назначались; bbox взяты из global observations; интерполяции и коррекции ошибок нет. В видео показан результат local tracker/association, а не отдельный detector overlay.
- Оба MP4 полностью декодированы и проверены на количество кадров. Исходные CSV SHA256 не изменились. Validation/test images/annotations не читались. Commit не сделан.
'''
    (OUT/'DEMO_REPORT.md').write_text(report,encoding='utf-8')
    notes=f'''# Что сказать

**01_full_system.mp4**

«Здесь система одновременно отслеживает всех обнаруженных людей на двух камерах. GLOBAL — общий номер человека в системе, LOCAL — номер его трека внутри камеры. Один цвет означает один predicted global ID. Короткие треки, пропуски и ошибки показаны такими, какими получились».

**02_focus_success.mp4**

«Посмотрите на выделенного человека. В C1 у него local ID {local1}, в C3 — {local3}. Несмотря на разные ракурсы и локальные номера, система объединила их в global ID {identity}. По разметке проверено, что это один человек, на {len(chosen)} последовательных timestamps».

**03_failure_example.png**

«Здесь честный пример ошибки: один человек найден в обеих камерах, но остался с разными global IDs — {int(failure.c1_global_id)} и {int(failure.c3_global_id)}. Значит, межкамерное объединение сработало не всегда».
'''
    (OUT/'WHAT_TO_SAY.md').write_text(notes,encoding='utf-8')
    print('SUCCESS:',json.dumps(summary));print('FULL:',full_start,full_end);print('FAILURE:',failure.to_dict());print('OUTPUT:',OUT)

if __name__=='__main__':main()
