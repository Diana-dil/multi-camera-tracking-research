"""Verify unchanged source hashes and inspect actual GIF frames."""
from pathlib import Path
import hashlib
import json
import tempfile
import pandas as pd
from PIL import Image

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
evidence=json.loads((HERE/'evidence.json').read_text(encoding='utf-8'))
for relative,expected in evidence['source_sha256'].items():
    assert hashlib.sha256((ROOT/relative).read_bytes()).hexdigest()==expected
verification=pd.read_csv(HERE/'verification.csv',dtype={'frame_name':str})
for selected in evidence['successes']:
    identity=selected['c1_global_id']; person=selected['gt_person_id']
    pairs=verification[(verification.c1_global_id==identity)&(verification.c3_global_id==identity)&(verification.gt_person_id==person)]
    print('GT',person,'global',identity,'confirmed timestamps',len(pairs),'C1 local IDs',sorted(pairs.c1_local_track_id.unique().tolist()),'C3 local IDs',sorted(pairs.c3_local_track_id.unique().tolist()),'first/last',pairs.frame_name.min(),pairs.frame_name.max())
for name in ['success_1.png','success_2.png','success_3.png','failure.png']:
    with Image.open(HERE/name) as image:
        assert image.size==(1920,970)
        image.verify()
with Image.open(HERE/'verified_temporal_demo.gif') as gif:
    assert gif.n_frames==20
    preview=Image.new('RGB',(960,1455))
    for i,index in enumerate([0,1,19]):
        gif.seek(index)
        preview.paste(gif.convert('RGB').resize((960,485)),(0,485*i))
    target=Path(tempfile.gettempdir())/'wildtrack_verified_temporal_qa.png'
    preview.save(target)
print('Verified: unchanged source CSVs; four real-image PNGs; 20 GIF frames')
print(target)
