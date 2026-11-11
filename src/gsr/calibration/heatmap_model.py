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

        # The heatmap-regression loss is masked to skip channels absent from a
        # frame's GT (see heatmap_targets.py) so training never penalizes the
        # model for guessing wrong on a keypoint that isn't there -- but that
        # same masking means it's never penalized for guessing CONFIDENTLY
        # either, since those frames contribute zero gradient to that channel.
        # Verified directly on real predictions: "phantom" peaks for off-screen
        # keypoints come out just as sharp and nearly as confident as genuine
        # ones, and RANSAC can't tell them apart. This head is trained on the
        # opposite signal -- explicit presence/absence, every channel, every
        # frame -- so it has an actual incentive to learn the difference.
        self.visibility_pool = nn.AdaptiveAvgPool2d(1)
        self.visibility_head = nn.Linear(_DECONV_CHANNELS, num_keypoints)

    def forward(self, x):
        features = self.backbone(x)
        deconv_features = self.deconv(features)
        heatmaps = self.head(deconv_features)
        pooled = self.visibility_pool(deconv_features).flatten(1)
        visibility_logits = self.visibility_head(pooled)
        return heatmaps, visibility_logits
