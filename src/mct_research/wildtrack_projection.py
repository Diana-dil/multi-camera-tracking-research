"""Shared WILDTRACK pinhole calibration and Z=0 inverse projection.

Moved unchanged from the ground diagnostic; extrinsics are centimetres,
returned XY coordinates are metres.
"""

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np


CAMERA_CALIBRATION_NAMES = {
    "C1": "CVLab1",
    "C2": "CVLab2",
    "C3": "CVLab3",
    "C4": "CVLab4",
    "C5": "IDIAP1",
    "C6": "IDIAP2",
    "C7": "IDIAP3",
}


def read_xml_values(
    root: ET.Element,
    field_name: str,
) -> np.ndarray:
    node = root.find(field_name)

    if node is None:
        raise KeyError(
            f"Поле {field_name!r} не найдено в XML."
        )

    data_node = node.find("data")
    text = data_node.text if data_node is not None else node.text

    if not text:
        raise ValueError(
            f"Поле {field_name!r} не содержит значений."
        )

    return np.array(
        [float(value) for value in text.split()],
        dtype=np.float64,
    )


def load_calibration(
    calibrations_root: Path,
    camera_name: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    calibration_name = CAMERA_CALIBRATION_NAMES[camera_name]

    intrinsic_path = (
        calibrations_root
        / "intrinsic_zero"
        / f"intr_{calibration_name}.xml"
    )

    extrinsic_path = (
        calibrations_root
        / "extrinsic"
        / f"extr_{calibration_name}.xml"
    )

    if not intrinsic_path.exists():
        raise FileNotFoundError(intrinsic_path)

    if not extrinsic_path.exists():
        raise FileNotFoundError(extrinsic_path)

    intrinsic_root = ET.parse(intrinsic_path).getroot()
    extrinsic_root = ET.parse(extrinsic_path).getroot()

    camera_matrix = read_xml_values(
        intrinsic_root,
        "camera_matrix",
    ).reshape(3, 3)

    rvec = read_xml_values(
        extrinsic_root,
        "rvec",
    ).reshape(3, 1)

    tvec = read_xml_values(
        extrinsic_root,
        "tvec",
    ).reshape(3, 1)

    return camera_matrix, rvec, tvec


def image_point_to_ground(
    u: float,
    v: float,
    camera_matrix: np.ndarray,
    rvec: np.ndarray,
    tvec: np.ndarray,
) -> np.ndarray:
    import cv2

    rotation_matrix, _ = cv2.Rodrigues(rvec)

    camera_center_world = (
        -rotation_matrix.T @ tvec
    ).reshape(3)

    pixel = np.array(
        [u, v, 1.0],
        dtype=np.float64,
    )

    ray_camera = np.linalg.inv(camera_matrix) @ pixel
    ray_world = rotation_matrix.T @ ray_camera

    if abs(ray_world[2]) < 1e-10:
        raise ValueError(
            "Луч почти параллелен плоскости земли."
        )

    scale = -camera_center_world[2] / ray_world[2]

    world_point_cm = (
        camera_center_world
        + scale * ray_world
    )

    return world_point_cm[:2] / 100.0
