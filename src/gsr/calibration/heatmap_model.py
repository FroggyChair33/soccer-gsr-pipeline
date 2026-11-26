"""ResNet-18 backbone + deconv heatmap head for pitch-keypoint detection.

Heatmap regression (predict a per-keypoint probability map, then take its peak)
instead of directly regressing (x, y): a heatmap lets the network express "I'm
unsure, could be around here" as a spread-out blob and "I can't see this
keypoint at all" as a flat near-zero map, neither of which a single regressed
coordinate pair can represent. It's also the standard choice in every
reference calibration/pose model inspected from source (NBJW, the broader pose
estimation literature this follows).
"""
import torch.nn as nn
import torchvision

from gsr.calibration.heatmap_targets import NUM_KEYPOINTS

_DECONV_CHANNELS = 256
_NUM_DECONV_LAYERS = 3  # resnet18's stride-32 features -> stride-4 heatmaps (2x per layer)


class KeypointHeatmapModel(nn.Module):
    def __init__(self, num_keypoints: int = NUM_KEYPOINTS, pretrained: bool = True):
        super().__init__()
        backbone = torchvision.models.resnet18(
            weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        )
        self.backbone = nn.Sequential(*list(backbone.children())[:-2])  # drop avgpool + fc

        in_channels = 512
        layers = []
        for _ in range(_NUM_DECONV_LAYERS):
            layers += [
                nn.ConvTranspose2d(in_channels, _DECONV_CHANNELS, kernel_size=4, stride=2, padding=1),
                nn.BatchNorm2d(_DECONV_CHANNELS),
                nn.ReLU(inplace=True),
            ]
            in_channels = _DECONV_CHANNELS
        self.deconv = nn.Sequential(*layers)
        self.head = nn.Conv2d(_DECONV_CHANNELS, num_keypoints, kernel_size=1)

    def forward(self, x):
        features = self.backbone(x)
        # Sigmoid bounds the output to a real [0,1] probability -- needed by the
        # focal heatmap loss (train_keypoints.py), which takes log(pred) and
        # log(1-pred) directly.
        return self.head(self.deconv(features)).sigmoid()
