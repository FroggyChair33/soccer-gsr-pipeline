"""Image-to-pitch homography: fit from point correspondences, then project."""
import cv2
import numpy as np

MIN_CORRESPONDENCES = 4


def fit_homography(image_points, world_points) -> np.ndarray | None:
    if len(image_points) < MIN_CORRESPONDENCES:
        return None
    h, _mask = cv2.findHomography(
        np.array(image_points, dtype=np.float64),
        np.array(world_points, dtype=np.float64),
        cv2.RANSAC,
    )
    return h


def project_point(h: np.ndarray, x_img: float, y_img: float) -> tuple[float, float]:
    v = h @ np.array([x_img, y_img, 1.0])
    return v[0] / v[2], v[1] / v[2]
