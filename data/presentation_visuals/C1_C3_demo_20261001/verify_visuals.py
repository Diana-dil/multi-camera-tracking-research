"""Check presentation files; generate a temporary animation contact sheet."""
from pathlib import Path
import tempfile
from PIL import Image

folder = Path(__file__).resolve().parent
pngs = sorted(folder.glob('0*.png'))
assert len(pngs) == 6
for path in pngs:
    with Image.open(path) as image:
        assert image.width == 1920
        image.verify()
with Image.open(folder / '07_global_ids_demo.gif') as gif:
    assert gif.n_frames == 20
    assert gif.size == (1440, 525)
    sheet = Image.new('RGB', (960, 1050))
    for i, frame in enumerate([0, 10, 19]):
        gif.seek(frame)
        assert gif.info['duration'] == 650
        sheet.paste(gif.convert('RGB').resize((960, 350)), (0, i * 350))
    preview = Path(tempfile.gettempdir()) / 'wildtrack_presentation_animation_qa.png'
    sheet.save(preview)
print('Verified: six PNGs; GIF 20 frames, 650 ms per frame, 1440x525')
print(preview)
