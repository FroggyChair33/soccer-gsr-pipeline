import cv2
import numpy as np

from gsr.team.color import hsv_feature


def _solid_patch(h, s, v, size=10):
    hsv = np.full((size, size, 3), (h, s, v), dtype=np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def test_hues_near_the_wraparound_point_are_close_not_opposite():
    # OpenCV hue is 0-179 and red sits at both ends. A naive arithmetic mean of hue=2
    # and hue=177 would wrongly average to ~90 (green), not red. Circular mean must not.
    near_zero = hsv_feature([_solid_patch(h=2, s=200, v=200)])
    near_wrap = hsv_feature([_solid_patch(h=177, s=200, v=200)])
    unrelated_hue = hsv_feature([_solid_patch(h=90, s=200, v=200)])

    dist_red_to_red = np.linalg.norm(near_zero[:2] - near_wrap[:2])
    dist_red_to_other = np.linalg.norm(near_zero[:2] - unrelated_hue[:2])
    assert dist_red_to_red < dist_red_to_other


def test_pooling_multiple_identical_crops_reproduces_their_color():
    red = _solid_patch(h=0, s=200, v=200)
    feature = hsv_feature([red, red, red])
    assert feature[0] == 1.0  # cos(0) for hue=0
    assert feature[2] * 255 == 200  # mean saturation


def test_brightness_difference_alone_still_separates_the_feature():
    # Two kits can share hue and saturation almost exactly and still be visibly different
    # (e.g. navy vs black) -- ignoring brightness entirely throws that signal away. Measured
    # directly: on real data, adding it (alongside standardizing the clustering distance,
    # see affiliation.py) raised team-clustering separability from 93.2% to 99.0% mean
    # across 10 real sequences and eliminated a near-coinflip failure case (52% -> 100%).
    dark = hsv_feature([_solid_patch(h=0, s=200, v=60)])
    bright = hsv_feature([_solid_patch(h=0, s=200, v=220)])
    assert dark[3] != bright[3]


def test_different_colors_produce_clearly_separated_features():
    red = hsv_feature([_solid_patch(h=0, s=200, v=200)])
    blue = hsv_feature([_solid_patch(h=120, s=200, v=200)])
    assert np.linalg.norm(red - blue) > 0.5


def test_grass_colored_pixels_are_excluded_from_the_pooled_color():
    # A torso crop is never perfectly tight -- some pitch (grass-green, hue~40 in OpenCV's
    # 0-179 scale) always bleeds in at the edges. Grass pixels must not drag the jersey
    # color estimate toward green, or two real jerseys sharing a hue get told apart by
    # contamination noise instead of their actual color.
    jersey = _solid_patch(h=0, s=200, v=200)  # red jersey
    grass = _solid_patch(h=40, s=170, v=130)  # measured from a real broadcast frame
    mostly_grass_crop = np.concatenate([jersey[:2], grass[2:]], axis=0)  # 20% jersey, 80% grass

    pure_jersey_feature = hsv_feature([jersey])
    contaminated_feature = hsv_feature([mostly_grass_crop])

    assert np.linalg.norm(pure_jersey_feature - contaminated_feature) < 0.1
