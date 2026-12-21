from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from audit_wildtrack_footpoints import diagnose_camera, ground_to_image_matrix, transform_planar


def test_ground_projection_uses_metre_inputs_with_centimetre_calibration():
    intrinsics = np.diag([1000., 1000., 1.])
    matrix = ground_to_image_matrix(intrinsics, np.zeros(3), np.array([0., 0., 1000.]))
    ground = np.array([[2., 3.]])
    projected = transform_planar(matrix, ground)
    np.testing.assert_allclose(projected, [[200., 300.]])
    np.testing.assert_allclose(transform_planar(np.linalg.inv(matrix), projected), ground)


def test_vertical_oracle_only_changes_the_vertical_pixel_input():
    intrinsics = np.diag([1000., 1000., 1.])
    matrix = ground_to_image_matrix(intrinsics, np.zeros(3), np.array([0., 0., 1000.]))
    rows = pd.DataFrame([dict(frame_name='00000000', person=7, ground_x_m=2.1, ground_y_m=0.5,
                              foot_u=210., foot_v=50., x1=200., x2=220., y1=20., y2=50.)])
    truth = pd.DataFrame([dict(frame_name='00000000', person=7, gt_x=2., gt_y=3.)])
    result, summary = diagnose_camera(rows, truth, matrix)
    np.testing.assert_allclose(result.loc[0, ['oracle_v_x', 'oracle_v_y']].to_numpy(dtype=float), [2.1, 3.])
    np.testing.assert_allclose(result.loc[0, ['oracle_u_x', 'oracle_u_y']].to_numpy(dtype=float), [2., 0.5])
    assert summary['cache_max_residual_m'] < 1e-9
