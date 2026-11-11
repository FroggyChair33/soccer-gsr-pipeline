import torch

from gsr.calibration.train_keypoints import masked_mse_loss, visibility_bce_loss


def test_visibility_loss_is_near_zero_when_logits_confidently_match_the_mask():
    logits = torch.tensor([[10.0, -10.0]])  # confidently visible, confidently absent
    mask = torch.tensor([[1.0, 0.0]])

    loss = visibility_bce_loss(logits, mask)

    assert loss.item() < 0.01


def test_visibility_loss_is_high_when_logits_confidently_contradict_the_mask():
    logits = torch.tensor([[-10.0, 10.0]])  # confidently absent, confidently visible
    mask = torch.tensor([[1.0, 0.0]])

    loss = visibility_bce_loss(logits, mask)

    assert loss.item() > 5.0


def test_masked_out_channels_do_not_affect_the_loss():
    pred = torch.zeros(1, 2, 2, 2)
    target = torch.zeros(1, 2, 2, 2)
    target[0, 1] = 5.0  # channel 1 is wildly wrong...
    mask = torch.tensor([[1.0, 0.0]])  # ...but channel 1 is masked out

    loss = masked_mse_loss(pred, target, mask)

    assert loss.item() == 0.0


def test_loss_is_zero_only_when_predictions_match_targets():
    pred = torch.zeros(1, 1, 2, 2)
    target = torch.ones(1, 1, 2, 2)
    mask = torch.tensor([[1.0]])

    loss = masked_mse_loss(pred, target, mask)

    assert loss.item() > 0.0
