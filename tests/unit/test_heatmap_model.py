import torch

from gsr.calibration.heatmap_model import KeypointHeatmapModel
from gsr.calibration.heatmap_targets import NUM_KEYPOINTS


def test_forward_pass_outputs_one_heatmap_per_keypoint_at_quarter_resolution():
    model = KeypointHeatmapModel(pretrained=False)
    x = torch.zeros(2, 3, 128, 128)

    heatmaps, _ = model(x)

    assert heatmaps.shape == (2, NUM_KEYPOINTS, 32, 32)


def test_forward_pass_also_outputs_one_visibility_logit_per_keypoint():
    model = KeypointHeatmapModel(pretrained=False)
    x = torch.zeros(2, 3, 128, 128)

    _, visibility_logits = model(x)

    assert visibility_logits.shape == (2, NUM_KEYPOINTS)
