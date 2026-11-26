import numpy as np

from gsr.calibration.heatmap_targets import NUM_KEYPOINTS, make_heatmap_targets


def test_peak_lands_at_the_downsampled_keypoint_location():
    keypoints = {3: (80.0, 40.0)}  # image pixel coords
    heatmaps, mask = make_heatmap_targets(keypoints, img_w=320, img_h=160, out_w=80, out_h=40, sigma=1.0)

    assert heatmaps.shape == (NUM_KEYPOINTS, 40, 80)
    peak_y, peak_x = np.unravel_index(np.argmax(heatmaps[3]), heatmaps[3].shape)
    assert (peak_x, peak_y) == (20, 10)  # 80/320=0.25 scale -> (80*0.25, 40*0.25)
    assert heatmaps[3].max() == 1.0


def test_peak_hits_exactly_one_even_when_the_keypoint_is_not_pixel_aligned():
    # 81.0 * 0.25 = 20.25 -- lands between pixels, which is the normal case for
    # a real keypoint location, not the exception. The loss that consumes this
    # target (focal_heatmap_loss) picks its "positive" pixel via an exact
    # target == 1 check, so if no pixel ever hits exactly 1.0 here, that pixel
    # never gets positive gradient and training collapses to all-zero output
    # (confirmed: this is exactly what happened on a real training run).
    keypoints = {3: (81.0, 40.0)}
    heatmaps, mask = make_heatmap_targets(keypoints, img_w=320, img_h=160, out_w=80, out_h=40, sigma=1.0)

    assert heatmaps[3].max() == 1.0


def test_absent_keypoints_are_zero_and_masked_out():
    keypoints = {3: (80.0, 40.0)}
    heatmaps, mask = make_heatmap_targets(keypoints, img_w=320, img_h=160, out_w=80, out_h=40, sigma=1.0)

    assert mask[3] == 1.0
    assert mask[0] == 0.0
    assert np.all(heatmaps[0] == 0.0)
