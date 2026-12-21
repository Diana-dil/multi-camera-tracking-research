from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from check_previous_camera_pair import replay


def test_bridge_uses_one_observed_pair_and_expires():
    data = pd.DataFrame(dict(frame_index=[0, 0, 1, 1, 2, 2], source_row=range(6),
                             camera_id=['C1', 'C3'] * 3, track_id=[4, 6] * 3,
                             ground_x_m=[0., .1, .1, 4., .1, 4.], ground_y_m=0.))
    predictions, added = replay(data, {0: [(4, 6)]}, True)
    assert added == 1
    assert predictions.groupby('frame_index').global_id.nunique().tolist() == [1, 1, 2]
    assert data.ground_x_m.iloc[3] == 4.
