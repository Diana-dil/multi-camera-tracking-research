"""Strict-radius cardinality-first matching shared by WILDTRACK diagnostics."""

import numpy as np
from scipy.optimize import linear_sum_assignment


def threshold_aware_assignment(
    distance_matrix: np.ndarray, radius: float,
) -> list[tuple[int, int, float]]:
    """Maximize strict-radius cardinality, then minimize total distance."""
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("radius must be positive and finite")
    if distance_matrix.size == 0:
        return []
    valid = distance_matrix < radius
    # Every assignment has k edges. An invalid-edge penalty greater than
    # k times the maximum valid cost makes cardinality dominate distance.
    k = min(distance_matrix.shape)
    costs = np.where(valid, distance_matrix / radius, k + 1.0)
    pred_indices, gt_indices = linear_sum_assignment(costs)
    return [
        (int(pred_index), int(gt_index),
         float(distance_matrix[pred_index, gt_index]))
        for pred_index, gt_index in zip(pred_indices, gt_indices)
        if valid[pred_index, gt_index]
    ]
