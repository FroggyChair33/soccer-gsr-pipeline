import numpy as np
import pytest

from gsr.calibration.homography import fit_homography, project_point


def _apply(h, x, y):
    v = h @ np.array([x, y, 1.0])
    return v[0] / v[2], v[1] / v[2]


def test_recovers_known_planar_mapping_from_five_correspondences():
    h_true = np.array([
        [1.0, 0.2, 5.0],
        [0.0, 1.0, 3.0],
        [0.0, 0.0005, 1.0],
    ])
    image_points = [(10, 10), (500, 10), (500, 300), (10, 300), (250, 150)]
    world_points = [_apply(h_true, x, y) for x, y in image_points]

    h = fit_homography(image_points, world_points)

    for (x, y), (wx, wy) in zip(image_points, world_points):
        px, py = project_point(h, x, y)
        assert px == pytest.approx(wx, abs=1e-2)
        assert py == pytest.approx(wy, abs=1e-2)


def test_returns_none_with_fewer_than_four_correspondences():
    h = fit_homography([(0, 0), (1, 1), (2, 2)], [(0, 0), (1, 1), (2, 2)])
    assert h is None
