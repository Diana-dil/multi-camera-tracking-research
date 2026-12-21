from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from compare_wildtrack_short_boxes import adjust


def test_only_consecutive_measurements_of_same_track_can_supply_height():
    rows = pd.DataFrame(dict(frame_index=[0, 1, 3, 4], track_id=[1, 1, 1, 2],
                             x1=2., x2=8., y1=10., y2=[110., 60., 25., 20.],
                             ground_x_m=5., ground_y_m=[110., 60., 25., 20.]))
    corrected, count = adjust(rows.sample(frac=1, random_state=42), np.eye(3))
    assert count == 1
    assert corrected.ground_y_m.tolist() == [110., 110., 25., 20.]
    assert corrected.y2.tolist() == rows.y2.tolist()
