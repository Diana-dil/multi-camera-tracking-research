"""Presentation-only rerender of the exact cached DEMO-2 focus interval."""
from pathlib import Path
import hashlib
import importlib.util
import json
import tempfile
import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'data/demo/presentation_20261001'
RUN=ROOT/'data/evaluation/end_to_end/C1_C3_development_fresh_20261001'

def main():
    metadata=json.loads((OUT/'render_provenance.json').read_text(encoding='utf-8'))
    for relative,expected in metadata['source_sha256'].items():
        assert hashlib.sha256((ROOT/relative).read_bytes()).hexdigest()==expected
    summary=pd.read_csv(OUT/'success_summary.csv',dtype={'first_frame_name':str,'last_frame_name':str}).iloc[0]
    assert (int(summary.gt_person_id),int(summary.c1_local_track_id),int(summary.c3_local_track_id),int(summary.global_id),int(summary.num_verified_timestamps))==(115,471,424,714,20)
    observations=pd.read_csv(RUN/'global/global_observations.csv',dtype={'frame_name':str})
    verification=pd.read_csv(OUT/'verification.csv',dtype={'frame_name':str})
    names=verification[verification.case_type=='SUCCESS'].frame_name.drop_duplicates().tolist()
    assert len(names)==20 and names[0]==summary.first_frame_name and names[-1]==summary.last_frame_name
    manifest=pd.read_csv(ROOT/'data/evaluation/manifests/WT_C1_C3_GROUND_V1.csv',dtype={'frame_name':str}).set_index('frame_name')
    assert manifest.loc[names,'split'].eq('development').all()
    spec=importlib.util.spec_from_file_location('visualizer',ROOT/'scripts/visualize_wildtrack_global_tracks.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    def font(size):return ImageFont.truetype('C:/Windows/Fonts/arial.ttf',size)
    output=OUT/'02_focus_success_clean.mp4'
    size=(1920,710)
    writer=cv2.VideoWriter(str(output),cv2.VideoWriter_fourcc(*'mp4v'),2,size)
    assert writer.isOpened()
    try:
        for name in names:
            canvas=Image.new('RGB',size,'#101827');draw=ImageDraw.Draw(canvas)
            draw.text((26,12),f'Frame {name} | Different LOCAL IDs → one GLOBAL ID',font=font(23),fill='#d5dfed')
            for j,(camera,local) in enumerate([('C1',471),('C3',424)]):
                offset=j*960
                draw.text((offset+26,54),f'{camera}: LOCAL {local} → GLOBAL 714',font=font(31),fill='white')
                image=Image.open(Path(manifest.loc[name,f'{camera}_image_path'])).convert('RGB')
                assert image.size==(1920,1080)
                canvas.paste(image.resize((960,540),Image.Resampling.LANCZOS),(offset,112));draw=ImageDraw.Draw(canvas)
                rows=observations[(observations.frame_name==name)&(observations.camera_id==camera)]
                selected=rows[rows.global_id==714]
                assert len(selected)==1 and int(selected.iloc[0].track_id)==local
                for row in rows[rows.global_id!=714].itertuples():
                    bgr=module.color_for_id(int(row.global_id));rgb=tuple(int(v*.8) for v in bgr[::-1])
                    box=(float(row.x1)/2+offset,float(row.y1)/2+112,float(row.x2)/2+offset,float(row.y2)/2+112)
                    draw.rectangle(box,outline=rgb,width=1)
                row=selected.iloc[0]
                box=(float(row.x1)/2+offset,float(row.y1)/2+112,float(row.x2)/2+offset,float(row.y2)/2+112)
                bright=(255,235,60)
                draw.rectangle(box,outline=bright,width=7)
                label_width=230
                x=max(offset+5,min(box[0],offset+960-label_width-5));y=max(114,box[1]-62)
                draw.rectangle((x,y,x+label_width,y+58),fill='#101827',outline=bright,width=2)
                draw.text((x+9,y+3),'GLOBAL 714',font=font(26),fill=bright)
                draw.text((x+9,y+32),f'LOCAL {local}',font=font(20),fill='white')
                if abs(x-box[0])>5 or abs(y-(box[1]-62))>5:
                    draw.line((x+label_width/2,y+58,box[0],box[1]),fill=bright,width=2)
            draw.text((26,674),'Verified against WILDTRACK GT: person 115',font=font(22),fill='#d5dfed')
            writer.write(cv2.cvtColor(np.asarray(canvas),cv2.COLOR_RGB2BGR))
    finally:writer.release()
    capture=cv2.VideoCapture(str(output));assert capture.isOpened();count=0
    while True:
        ok,image=capture.read()
        if not ok:break
        count+=1;assert image.shape[:2]==(710,1920)
        if count in [1,10,20]:
            cv2.imwrite(str(Path(tempfile.gettempdir())/f'focus_clean_qa_{count}.png'),image)
    capture.release();assert count==20
    for relative,expected in metadata['source_sha256'].items():
        assert hashlib.sha256((ROOT/relative).read_bytes()).hexdigest()==expected
    print('Created:',output)
    print('Verified: 20 frames, 2 fps, 1920x710; all other observations drawn; source hashes unchanged')

if __name__=='__main__':main()
