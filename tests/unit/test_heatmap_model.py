import torch

from gsr.calibration.heatmap_model import KeypointHeatmapModel
from gsr.calibration.heatmap_targets import NUM_KEYPOINTS


def test_forward_pass_outputs_one_heatmap_per_keypoint_at_quarter_resolution():
    model = KeypointHeatmapModel(pretrained=False)
    x = torch.zeros(2, 3, 128, 128)

    out = model(x)

    assert out.shape == (2, NUM_KEYPOINTS, 32, 32)
