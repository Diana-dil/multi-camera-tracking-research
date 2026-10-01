"""Canonical ground grid for WILDTRACK_MEASUREMENT_V1 (metres)."""

from numbers import Integral

GRID_WIDTH = 480
GRID_HEIGHT = 1440
GRID_STEP_M = 0.025
GRID_ORIGIN_X_M = -3.0
GRID_ORIGIN_Y_M = -0.9


def position_id_to_world_m(position_id: int) -> tuple[float, float, float]:
    """Convert an integer grid ID to (x, y, z); reject invalid IDs."""
    if isinstance(position_id, bool) or not isinstance(position_id, Integral):
        raise ValueError("position_id must be an integer")
    if not 0 <= position_id < GRID_WIDTH * GRID_HEIGHT:
        raise ValueError("position_id outside the WILDTRACK grid")
    col = int(position_id) % GRID_WIDTH
    row = int(position_id) // GRID_WIDTH
    return (
        GRID_ORIGIN_X_M + GRID_STEP_M * col,
        GRID_ORIGIN_Y_M + GRID_STEP_M * row,
        0.0,
    )
