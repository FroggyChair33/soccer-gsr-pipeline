import numpy as np

from gsr.calibration.predict import decode_heatmaps


def test_decodes_peak_location_rescaled_to_image_coordinates():
    heatmaps = np.zeros((2, 40, 80), dtype=np.float32)
    heatmaps[0, 10, 20] = 0.9  # (x=20, y=10) in a 80x40 heatmap -> (320,160) image

    keypoints = decode_heatmaps(heatmaps, img_w=320, img_h=160, threshold=0.3)

    assert keypoints[0] == (80.0, 40.0)


def test_omits_keypoints_below_the_confidence_threshold():
    heatmaps = np.zeros((2, 40, 80), dtype=np.float32)
    heatmaps[1, 5, 5] = 0.1

    keypoints = decode_heatmaps(heatmaps, img_w=320, img_h=160, threshold=0.3)

    assert 1 not in keypoints


def test_omits_keypoints_whose_predicted_visibility_is_below_threshold():
    heatmaps = np.zeros((2, 40, 80), dtype=np.float32)
    heatmaps[0, 10, 20] = 0.9  # sharp, confident peak...
    visibility_probs = np.array([0.1, 0.9])  # ...but the visibility head says "not here"

    keypoints = decode_heatmaps(
        heatmaps, img_w=320, img_h=160, threshold=0.3, visibility_probs=visibility_probs,
    )

    assert 0 not in keypoints
