import importlib.util
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd


def visualizer():
    path=Path(__file__).resolve().parents[1]/'scripts/visualize_wildtrack_global_tracks.py'
    spec=importlib.util.spec_from_file_location('presentation_visualizer',path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_focus_renderer_preserves_all_predictions_and_source_ids():
    module=visualizer()
    rows=pd.DataFrame([
        {'global_id':9,'track_id':31,'x1':100.,'y1':200.,'x2':200.,'y2':500.},
        {'global_id':18,'track_id':2,'x1':600.,'y1':100.,'x2':750.,'y2':400.},
        {'global_id':21,'track_id':77,'x1':1000.,'y1':200.,'x2':1200.,'y2':600.},
    ])
    before=rows.copy(deep=True)
    with patch.object(module.cv2,'rectangle',wraps=module.cv2.rectangle) as rectangle, patch.object(module.cv2,'putText',wraps=module.cv2.putText) as text:
        panel=module.annotate_panel(np.zeros((1080,1920,3),np.uint8),rows,'C1','00000005',True,9,960,147)
        boxes=[call for call in rectangle.call_args_list if len(call.args)>4 and call.args[4]>=2]
        assert len(boxes)==3
        labels=[call.args[1] for call in text.call_args_list]
        for row in rows.itertuples():
            assert f'GLOBAL {row.global_id}' in labels
            assert f'LOCAL {row.track_id}' in labels
        assert panel.shape==(650,960,3)
    pd.testing.assert_frame_equal(rows,before)


def test_focus_renderer_does_not_invent_missing_observation():
    module=visualizer()
    rows=pd.DataFrame(columns=['global_id','track_id','x1','y1','x2','y2'])
    with patch.object(module.cv2,'rectangle',wraps=module.cv2.rectangle) as rectangle, patch.object(module.cv2,'putText',wraps=module.cv2.putText) as text:
        module.annotate_panel(np.zeros((1080,1920,3),np.uint8),rows,'C3','00000005',True,9,960,147)
        assert rectangle.call_count==0
        assert any('LOCAL absent' in call.args[1] for call in text.call_args_list)


def test_crowded_presentation_labels_do_not_overlap():
    module=visualizer()
    rows=pd.DataFrame([{'global_id':i,'track_id':i+10,'x1':800.+i*3,'y1':200.,'x2':900.+i*3,'y2':500.} for i in range(30)])
    with patch.object(module.cv2,'rectangle',wraps=module.cv2.rectangle) as rectangle:
        module.annotate_panel(np.zeros((1080,1920,3),np.uint8),rows,'C1','00000005',True,4,960)
        backgrounds=[call for call in rectangle.call_args_list if len(call.args)>4 and call.args[4]==-1]
        assert len(backgrounds)==30
        for i,a in enumerate(backgrounds):
            ax1,ay1=a.args[1];ax2,ay2=a.args[2]
            for b in backgrounds[i+1:]:
                bx1,by1=b.args[1];bx2,by2=b.args[2]
                assert not (ax1<bx2 and ax2>bx1 and ay1<by2 and ay2>by1)
