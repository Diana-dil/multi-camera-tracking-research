"""Evaluation universe specification, not an evaluator.

Input persons must already be valid GT persons in AOI. WT7 includes all
such persons, even without a valid camera bbox. Single-camera diagnostics
require visibility in that exact camera. Subsets use OR visibility;
C1↔C3 consistency uses AND. A bbox containing -1 is camera invisibility,
never a global ignore flag. viewNum uses WILDTRACK's zero-based numbering.
"""

import math


def valid_bbox(view: dict) -> bool:
    x1, y1, x2, y2 = (float(view[k]) for k in ("xmin", "ymin", "xmax", "ymax"))
    return all(math.isfinite(v) for v in (x1, y1, x2, y2)) and (
        x1 >= 0 and y1 >= 0 and x2 > x1 and y2 > y1
    )


def evaluation_visible(person: dict, universe: str) -> bool:
    """Membership for a valid GT person already selected inside AOI."""
    if universe == "WT7":
        return True
    cameras = {
        **{f"C{i}": (i - 1,) for i in range(1, 8)},
        "C1+C3": (0, 2),
        "C1+C6": (0, 5),
        "C1↔C3": (0, 2),
    }
    if universe not in cameras:
        raise ValueError(f"Unknown evaluation universe: {universe}")
    visible = {
        int(view["viewNum"]) for view in person.get("views", []) if valid_bbox(view)
    }
    required = set(cameras[universe])
    return required <= visible if universe == "C1↔C3" else bool(required & visible)
