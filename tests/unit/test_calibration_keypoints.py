import numpy as np
import pytest

from gsr.calibration.keypoints import CANONICAL_KEYPOINTS, extract_gt_keypoints


def test_canonical_keypoints_match_fifa_pitch_dimensions():
    # Center-origin: every world coordinate must fall inside a regulation
    # 105x68m pitch centered on the halfway line / center circle.
    for line_a, line_b, (x, y) in CANONICAL_KEYPOINTS:
        assert -52.5 <= x <= 52.5
        assert -34.0 <= y <= 34.0


def test_extracts_known_intersection_of_two_straight_lines():
    # Two lines crossing at normalized (0.5, 0.5): one horizontal, one vertical,
    # expressed as the 2-point samples the dataset actually stores.
    lines = {
        "Side line top": [{"x": 0.0, "y": 0.5}, {"x": 1.0, "y": 0.5}],
        "Side line left": [{"x": 0.5, "y": 0.0}, {"x": 0.5, "y": 1.0}],
    }
    keypoints = extract_gt_keypoints(lines, img_w=200, img_h=100)
    kp_id = next(
        i for i, (a, b, _) in enumerate(CANONICAL_KEYPOINTS)
        if {a, b} == {"Side line top", "Side line left"}
    )
    x, y = keypoints[kp_id]
    assert x == pytest.approx(100.0, abs=0.5)
    assert y == pytest.approx(50.0, abs=0.5)


def test_omits_keypoints_whose_lines_are_not_present_in_the_frame():
    lines = {
        "Side line top": [{"x": 0.0, "y": 0.5}, {"x": 1.0, "y": 0.5}],
        "Side line left": [{"x": 0.5, "y": 0.0}, {"x": 0.5, "y": 1.0}],
    }
    keypoints = extract_gt_keypoints(lines, img_w=200, img_h=100)
    goal_kp_id = next(
        i for i, (a, b, _) in enumerate(CANONICAL_KEYPOINTS)
        if {a, b} == {"Side line left", "Goal left post right"}
    )
    assert goal_kp_id not in keypoints
