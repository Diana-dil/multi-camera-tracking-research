"""Presentation rendering of cached development results; no inference or metrics."""
from pathlib import Path
import json
import colorsys
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'data/evaluation/end_to_end/C1_C3_development_fresh_20261001'
OUT = ROOT / 'data/presentation_visuals/C1_C3_demo_20261001'
FONT = Path('C:/Windows/Fonts/arial.ttf')
W = 960
def font(size):
    return ImageFont.truetype(str(FONT), size)
def color(identity):
    # Visually distinct colors for the key demo IDs, consistent in all outputs.
    key_colors = {714: (70, 215, 255), 1078: (175, 255, 65), 895: (255, 225, 55), 980: (255, 110, 225), 1294: (255, 135, 115)}
    if int(identity) in key_colors:
        return key_colors[int(identity)]
    rgb = colorsys.hsv_to_rgb((int(identity)*.61803398875)%1, .8, 1)
    return tuple(int(v*255) for v in rgb)
def tag(draw, xy, text, fill, size=18):
    f = font(size); box = draw.textbbox(xy, text, font=f)
    draw.rectangle((box[0]-4, box[1]-3, box[2]+5, box[3]+3), fill=fill)
    draw.text(xy, text, font=f, fill='black')

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(ROOT/'data/evaluation/manifests/WT_C1_C3_GROUND_V1.csv', dtype={'frame_name': str})
    dev = manifest[manifest.split == 'development'].set_index('frame_ordinal')
    obs = pd.read_csv(RUN/'global/global_observations.csv', dtype={'frame_name': str})
    det = pd.read_csv(ROOT/'data/processed/wildtrack_C1_C3_development_measurement_v1/detections.csv', dtype={'frame_name': str})
    matches = pd.read_csv(RUN/'identity/global_matches.csv')
    matches['ordinal'] = matches.frame_index//2
    matches['camera'] = np.where(matches.frame_index%2 == 0, 'C1', 'C3')
    paired = matches[matches.camera == 'C1'].merge(matches[matches.camera == 'C3'], on=['ordinal','gt_id'], suffixes=('_C1','_C3'))
    candidates = []
    for p in paired.itertuples():
        a = obs[(obs.frame_index == p.ordinal)&(obs.camera_id == 'C1')&(obs.global_id == p.pred_id_C1)].iloc[0]
        b = obs[(obs.frame_index == p.ordinal)&(obs.camera_id == 'C3')&(obs.global_id == p.pred_id_C3)].iloc[0]
        score = min(a.bbox_height, b.bbox_height)*min(p.iou_C1,p.iou_C3)
        candidates.append({'ordinal': int(p.ordinal), 'gt_id': int(p.gt_id), 'C1': int(p.pred_id_C1), 'C3': int(p.pred_id_C3), 'score': float(score), 'iou_C1': float(p.iou_C1), 'iou_C3': float(p.iou_C3)})
    successes = []
    for c in sorted((c for c in candidates if c['C1']==c['C3']), key=lambda c:c['score'], reverse=True):
        if all(c['gt_id'] != s['gt_id'] and abs(c['ordinal']-s['ordinal'])>=15 for s in successes):
            successes.append(c)
        if len(successes)==3: break
    failure = max((c for c in candidates if c['C1']!=c['C3'] and min(c['iou_C1'],c['iou_C3'])>=.7), key=lambda c:c['score'])
    assert len(successes)==3
    good = pd.DataFrame([c for c in candidates if c['C1']==c['C3']])
    best = None
    for start in range(301):
        window = good[good.ordinal.between(start,start+19)]
        ranking = window.groupby('C1').agg(count=('ordinal','nunique'), score=('score','mean')).sort_values(['count','score'], ascending=False)
        if len(ranking)<2: continue
        ids = ranking.index[:2].astype(int).tolist()
        merit = (int(ranking.iloc[:2]['count'].sum()), float(ranking.iloc[:2].score.sum()))
        if best is None or merit>best[0]: best=(merit,start,ids)
    _, start, demo_ids = best

    def render(ordinal, title, mode, selected=None, focus=False):
        frame = dev.loc[ordinal]; name = str(frame.frame_name)
        height = 960 if focus else 700
        canvas = Image.new('RGB', (1920,height), '#101827'); draw=ImageDraw.Draw(canvas)
        draw.text((32,16),title,font=font(32),fill='white')
        subtitle = f"Development | frame {name}"
        if selected: subtitle += ' | '+ ' / '.join(f"{cam}: "+', '.join(f'G{identity}' for identity in ids) for cam,ids in selected.items())
        draw.text((32,58),subtitle,font=font(21),fill='#b7c5db')
        for j,cam in enumerate(['C1','C3']):
            image = Image.open(Path(frame[f'{cam}_image_path'])).convert('RGB')
            scale = W/image.width
            image_y=124
            resized=image.resize((W,int(image.height*scale)),Image.Resampling.LANCZOS)
            canvas.paste(resized,(j*W,image_y)); draw=ImageDraw.Draw(canvas)
            draw.text((j*W+24,92),cam,font=font(24),fill='white')
            rows = (det if mode=='raw' else obs)
            rows = rows[(rows.frame_name==name)&(rows.camera_id==cam)]
            if selected:
                rows=rows[rows.global_id.isin(selected[cam])]
            elif mode in ['raw','local']:
                # The same eight detections are shown in both introductory figures.
                source=det[(det.frame_name==name)&(det.camera_id==cam)].nlargest(8,'confidence')
                rows=rows[rows.detection_id.isin(source.detection_id)]
            occupied=[]
            for r in rows.itertuples():
                identity = r.detection_id if mode=='raw' else (r.track_id if mode=='local' else r.global_id)
                fill = '#47d9ec' if mode=='raw' else color(identity)
                if mode=='raw': label=f'D{r.detection_id}  {r.confidence:.2f}'
                elif mode=='local': label=f'Local {r.track_id}'
                else: label=f'G{r.global_id} | L{r.track_id}'
                x1,y1,x2,y2=r.x1*scale+j*W,r.y1*scale+image_y,r.x2*scale+j*W,r.y2*scale+image_y
                draw.rectangle((x1,y1,x2,y2),outline=fill,width=4)
                label_width=draw.textbbox((0,0),label,font=font(18))[2]+10
                label_x=max(j*W+6,min(x1,(j+1)*W-label_width-6))
                label_y=max(image_y,y1-25)
                for offset in range(0,180,27):
                    candidate_y=max(image_y,y1-25-offset)
                    rectangle=(label_x-4,candidate_y-3,label_x+label_width,candidate_y+24)
                    if not any(rectangle[0]<b[2] and rectangle[2]>b[0] and rectangle[1]<b[3] and rectangle[3]>b[1] for b in occupied):
                        label_y=candidate_y
                        break
                occupied.append((label_x-4,label_y-3,label_x+label_width,label_y+24))
                if label_y < y1-40:
                    draw.line((label_x+10,label_y+23,x1+10,y1),fill=fill,width=2)
                tag(draw,(label_x,label_y),label,fill)
                if focus:
                    pad=25
                    crop=image.crop((max(0,int(r.x1-pad)),max(0,int(r.y1-pad)),min(image.width,int(r.x2+pad)),min(image.height,int(r.y2+pad))))
                    crop.thumbnail((300,205),Image.Resampling.LANCZOS)
                    canvas.paste(crop,(j*W+60,725))
                    draw=ImageDraw.Draw(canvas)
                    draw.text((j*W+385,755),f'Global ID: {r.global_id}',font=font(28),fill=fill)
                    draw.text((j*W+385,801),f'Local ID: {r.track_id}',font=font(24),fill='white')
            draw.line((j*W+1,124,j*W+1,height-15),fill='#40516a',width=2)
        footer='Same color = same global ID | highlighted tracks only' if mode=='global' else 'Selected detections shown for clarity | cached outputs, no inference'
        draw.text((32,674),footer,font=font(20),fill='#c9d5e8')
        return canvas

    ordinal=successes[0]['ordinal']
    render(ordinal,'Raw detections','raw').save(OUT/'01_raw_detections_example.png')
    render(ordinal,'Local tracking in each camera','local').save(OUT/'02_local_tracks_example.png')
    for i,c in enumerate(successes):
        render(c['ordinal'],f"Global ID matching | highlighted G{c['C1']}",'global',{'C1':[c['C1']],'C3':[c['C3']]},True).save(OUT/f'{i+3:02d}_global_match_success_{i+1}.png')
    render(failure['ordinal'],'Failure example: same person, different IDs','global',{'C1':[failure['C1']],'C3':[failure['C3']]},True).save(OUT/'06_global_match_failure.png')
    animation=[]
    for ordinal in range(start,start+20):
        image=render(ordinal,'Global ID matching | highlighted '+', '.join(f'G{i}' for i in demo_ids),'global',{'C1':demo_ids,'C3':demo_ids})
        animation.append(image.resize((1440,525),Image.Resampling.LANCZOS))
    animation[0].save(OUT/'07_global_ids_demo.gif',save_all=True,append_images=animation[1:],duration=650,loop=0,optimize=False)
    selection={'successes':successes,'failure':failure,'intro_frame_name':str(dev.loc[successes[0]['ordinal'],'frame_name']),'animation_frame_names':dev.loc[list(range(start,start+20)),'frame_name'].astype(str).tolist(),'animation_global_ids':demo_ids,'source':'cached fused baseline, alpha=0.75; saved identity IoU matches used only for example selection'}
    (OUT/'selection.json').write_text(json.dumps(selection,indent=2),encoding='utf-8')
    text=['# Визуальные примеры C1+C3', '', 'Все изображения взяты из fresh development run. Это иллюстрации, а не случайная выборка и не оценка качества. Исходные детекции, local/global IDs не изменены.', '', '## Что говорить', '', f"1. **01_raw_detections_example.png**, frame `{selection['intro_frame_name']}`: «Сначала детектор находит людей отдельно в каждой камере. D — номер детекции в этом кадре, рядом уверенность». Для читаемости показаны восемь детекций с наибольшей уверенностью в каждой камере; остальные скрыты.", f"2. **02_local_tracks_example.png**, тот же frame: «Затем каждой локальной траектории присваивается ID. Номера пока относятся только к своей камере; одинаковый local ID в разных камерах не означает одного человека». Показаны те же детекции, что на первом слайде."]
    for i,c in enumerate(successes):
        name=str(dev.loc[c['ordinal'],'frame_name'])
        text.append(f"{i+3}. **{i+3:02d}_global_match_success_{i+1}.png**, frame `{name}`, global ID **{c['C1']}**: «В двух разных ракурсах система дала этому человеку один global ID. Цвет одинаковый, а локальные номера могут отличаться». Внизу увеличены те же bbox. Пример выбран по сохранённым GT image matches: один GT personID {c['gt_id']} в обеих камерах и одинаковый global ID; IoU {c['iou_C1']:.2f}/{c['iou_C3']:.2f}. Выбраны крупные, хорошо различимые люди и разные timestamps.")
    text.extend([f"6. **06_global_match_failure.png**, frame `{dev.loc[failure['ordinal'],'frame_name']}`: «Здесь один и тот же человек остался с двумя разными global IDs: {failure['C1']} и {failure['C3']}. Межкамерное объединение не сработало». Один GT personID {failure['gt_id']} подтверждён сохранёнными image matches в обеих камерах, IoU {failure['iou_C1']:.2f}/{failure['iou_C3']:.2f}. Это ошибка итогового объединения; картинка не устанавливает её причину.", f"7. **07_global_ids_demo.gif**, 20 последовательных timestamps `{selection['animation_frame_names'][0]}`—`{selection['animation_frame_names'][-1]}`, шаг 5: «Посмотрите, как выделенные global IDs {demo_ids} движутся во времени в двух камерах. Один цвет — один ID системы». Другие детекции скрыты для читаемости. Если ID исчезает, это означает отсутствие соответствующей сохранённой строки в этом кадре; interpolation не используется. GIF зациклен и замедлен для показа, не real-time video.", '', 'Слайды с успехами и ошибкой показывают выбранные примеры. Не говорите, что одинаковый цвет сам по себе гарантирует правильность: правильность этих success examples проверена по уже сохранённым GT matches.', '', 'Код рендера: `scripts/create_wildtrack_presentation_demo.py`. Validation/test images и annotations не читались; YOLO/tracker/ReID/association не запускались.'])
    (OUT/'README_PRESENTATION.md').write_text('\n\n'.join(text),encoding='utf-8')
    print(json.dumps(selection,indent=2))
    print('Created',OUT)

if __name__=='__main__': main()
