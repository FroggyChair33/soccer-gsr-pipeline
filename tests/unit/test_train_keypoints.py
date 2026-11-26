import torch

from gsr.calibration.train_keypoints import focal_heatmap_loss


def test_confident_wrong_prediction_on_an_invisible_keypoint_is_heavily_penalized():
    # channel 1 has no real keypoint at all this frame (target is all-zero,
    # same as what make_heatmap_targets produces for an invisible keypoint) --
    # but the model confidently predicts one anyway. This used to be excluded
    # from the loss entirely (masked_mse_loss); it's the phantom-keypoint bug
    # this loss replaces that behavior to fix.
    pred = torch.zeros(1, 2, 2, 2)
    pred[0, 1] = 0.95
    target = torch.zeros(1, 2, 2, 2)

    loss = focal_heatmap_loss(pred, target)

    assert loss.item() > 0.1


def test_correct_near_zero_prediction_on_an_invisible_keypoint_is_barely_penalized():
    pred = torch.full((1, 2, 2, 2), 0.01)
    target = torch.zeros(1, 2, 2, 2)

    loss = focal_heatmap_loss(pred, target)

    assert loss.item() < 0.01


def test_loss_is_near_zero_only_when_a_visible_keypoints_prediction_matches_its_target():
    pred = torch.zeros(1, 1, 2, 2)
    target = torch.zeros(1, 1, 2, 2)
    target[0, 0, 0, 0] = 1.0  # the one true peak pixel

    mismatched_loss = focal_heatmap_loss(pred, target)
    matched_loss = focal_heatmap_loss(target.clone(), target)

    assert mismatched_loss.item() > 0.1
    assert matched_loss.item() < 1e-3
