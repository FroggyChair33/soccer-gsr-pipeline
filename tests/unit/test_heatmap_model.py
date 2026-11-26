import torch

from gsr.calibration.heatmap_model import KeypointHeatmapModel
from gsr.calibration.heatmap_targets import NUM_KEYPOINTS


def test_forward_pass_outputs_one_heatmap_per_keypoint_at_quarter_resolution():
    model = KeypointHeatmapModel(pretrained=False)
    x = torch.zeros(2, 3, 128, 128)

    heatmaps = model(x)

    assert heatmaps.shape == (2, NUM_KEYPOINTS, 32, 32)


def test_forward_pass_output_is_bounded_between_zero_and_one():
    model = KeypointHeatmapModel(pretrained=False)
    x = torch.randn(2, 3, 128, 128)

    heatmaps = model(x)

    assert heatmaps.min() >= 0.0
    assert heatmaps.max() <= 1.0
