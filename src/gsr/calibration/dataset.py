"""Builds (image, heatmap target, mask) training examples from real sequences."""
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from gsr.calibration.heatmap_targets import make_heatmap_targets
from gsr.calibration.keypoints import extract_gt_keypoints
from gsr.ingest.gamestate_parser import (
    list_sequence_frames, parse_frame_rate, parse_image_sizes, parse_pitch_lines,
)

INPUT_W, INPUT_H = 512, 288
OUTPUT_STRIDE = 4  # matches the model's 3 deconv layers (32 / 2^3 = 4)
OUTPUT_W, OUTPUT_H = INPUT_W // OUTPUT_STRIDE, INPUT_H // OUTPUT_STRIDE


def list_frames_at_fps(sequence_dir: str, sample_fps: float = 2.0) -> list[tuple[str, str]]:
    """(frame_id, image_path) pairs subsampled from a sequence's native frame rate."""
    labels_path = Path(sequence_dir) / "Labels-GameState.json"
    native_fps = parse_frame_rate(str(labels_path))
    step = max(1, round(native_fps / sample_fps))
    return list_sequence_frames(sequence_dir)[::step]


class PitchKeypointDataset(Dataset):
    def __init__(self, sequence_dirs: list[str], sample_fps: float = 2.0):
        self.samples = []  # (sequence_dir, frame_id, image_path)
        self._lines_cache = {}
        self._sizes_cache = {}
        for seq_dir in sequence_dirs:
            labels_path = str(Path(seq_dir) / "Labels-GameState.json")
            frames = list_frames_at_fps(seq_dir, sample_fps)
            frame_ids = {frame_id for frame_id, _ in frames}

            # A sequence's full annotation file covers every native-fps frame
            # (~750), but training only ever reads the ~2fps-subsampled ones
            # above -- keeping the rest around per sequence for the whole
            # training run was measured at an ~11.9x larger retained cache
            # than necessary (1.76MB vs 0.15MB on a sample sequence).
            all_lines = parse_pitch_lines(labels_path)
            all_sizes = parse_image_sizes(labels_path)
            self._lines_cache[seq_dir] = {fid: v for fid, v in all_lines.items() if fid in frame_ids}
            self._sizes_cache[seq_dir] = {fid: v for fid, v in all_sizes.items() if fid in frame_ids}

            for frame_id, image_path in frames:
                self.samples.append((seq_dir, frame_id, image_path))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        seq_dir, frame_id, image_path = self.samples[idx]
        img_w, img_h = self._sizes_cache[seq_dir][frame_id]
        lines = self._lines_cache[seq_dir].get(frame_id, {})
        keypoints = extract_gt_keypoints(lines, img_w, img_h)

        image = cv2.imread(image_path)
        image = cv2.resize(image, (INPUT_W, INPUT_H))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        image = image.transpose(2, 0, 1)  # HWC -> CHW

        # sigma=3 (vs the module default 2) widens each target blob's footprint at
        # this output resolution -- with the default, "predict near-zero everywhere"
        # was a strong enough local minimum that training visibly got stuck there
        # (confirmed: trained-model peak activations stayed <0.01 across all channels).
        heatmaps, mask = make_heatmap_targets(keypoints, img_w, img_h, OUTPUT_W, OUTPUT_H, sigma=3.0)
        return (
            torch.from_numpy(image),
            torch.from_numpy(heatmaps),
            torch.from_numpy(mask),
        )
