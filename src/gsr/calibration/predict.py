"""Decodes model heatmap output into image-pixel keypoint locations."""
from pathlib import Path

import cv2
import numpy as np
import torch

from gsr.calibration.dataset import INPUT_H, INPUT_W
from gsr.calibration.heatmap_model import KeypointHeatmapModel
from gsr.ingest.gamestate_parser import list_sequence_frames, parse_image_sizes

CONFIDENCE_THRESHOLD = 0.3

# The visibility head is trained explicitly to separate "keypoint present this
# frame" from "not" (see heatmap_model.py), unlike heatmap peak confidence,
# which was never given a reason to be low for a confidently-wrong phantom
# prediction. 0.5 is the natural decision boundary for a sigmoid trained on a
# binary label -- no sweep was done to tune it further before this run.
VISIBILITY_THRESHOLD = 0.5

# shortcut: measured per-keypoint image-space error (model prediction vs GT line
# intersection) across the 3 validation sequences for THIS checkpoint. RANSAC
# alone wasn't enough to reject the model's badly-confused keypoint ids (direct
# check: its inlier set on a real frame kept several of the worst-performing
# ids and dropped several of the best, because a sizeable wrong-but-mutually-
# consistent subset can out-vote the genuinely good one with this few, this
# noisy, correspondences per frame). Restricting to ids the model is
# consistently accurate on (median error well under 150px) fixes that at the
# source. Re-measured for keypoint_model_full.pt (trained on all 57 train
# sequences, up from 20): the set grew from 8 to 14 ids and tightened sharply
# (most now under ~30px median, vs ~70-130px before). Upgrade: re-measure this
# set (or retrain to fix the confusion directly) if the checkpoint changes.
RELIABLE_KEYPOINT_IDS = {1, 2, 3, 5, 6, 7, 8, 9, 10, 17, 18, 21, 22, 24}


def decode_heatmaps(
    heatmaps: np.ndarray, img_w: int, img_h: int, threshold: float = CONFIDENCE_THRESHOLD,
    visibility_probs: np.ndarray | None = None, visibility_threshold: float = VISIBILITY_THRESHOLD,
):
    """Per-channel peak, rescaled from heatmap resolution to image pixels.
    A channel whose peak confidence is below `threshold` is treated as
    "keypoint not visible in this frame" and omitted, mirroring GT sparsity.
    When `visibility_probs` is given, a channel the visibility head doesn't
    believe is present is omitted too -- an independent check from the peak
    confidence above (see VISIBILITY_THRESHOLD)."""
    num_keypoints, out_h, out_w = heatmaps.shape
    scale_x, scale_y = img_w / out_w, img_h / out_h

    keypoints = {}
    for k in range(num_keypoints):
        flat_idx = int(np.argmax(heatmaps[k]))
        peak = heatmaps[k].flat[flat_idx]
        if peak < threshold:
            continue
        if visibility_probs is not None and visibility_probs[k] < visibility_threshold:
            continue
        y, x = np.unravel_index(flat_idx, (out_h, out_w))
        keypoints[k] = (float(x) * scale_x, float(y) * scale_y)
    return keypoints


def predict_keypoints(
    model: KeypointHeatmapModel, image: np.ndarray, device: str,
    target_w: int, target_h: int, threshold: float = CONFIDENCE_THRESHOLD,
    visibility_threshold: float = VISIBILITY_THRESHOLD,
):
    """image: a preprocessed (C, H, W) float array at the model's input
    resolution. Returns keypoints rescaled to (target_w, target_h) -- pass the
    ORIGINAL frame's size here to skip a separate rescale-back step, since
    decode_heatmaps' scaling is one linear step regardless of what resolution
    the image happened to be resized to before the model saw it."""
    # No activation on the heatmaps: the model is trained with plain MSE
    # against [0,1] Gaussian targets (the standard heatmap-regression recipe),
    # so its raw output is already calibrated to that same scale. The
    # visibility logits DO need a sigmoid -- they're trained with BCE-with-logits.
    with torch.no_grad():
        x = torch.from_numpy(image).unsqueeze(0).to(device)
        heatmaps, visibility_logits = model(x)
        heatmaps = heatmaps[0].cpu().numpy()
        visibility_probs = torch.sigmoid(visibility_logits)[0].cpu().numpy()
    return decode_heatmaps(
        heatmaps, img_w=target_w, img_h=target_h, threshold=threshold,
        visibility_probs=visibility_probs, visibility_threshold=visibility_threshold,
    )


def predict_sequence_keypoints(
    model: KeypointHeatmapModel, sequence_dir: str, device: str,
) -> dict[str, dict[int, tuple[float, float]]]:
    """The estimated-calibration ablation arm: keypoints from the trained
    model alone, for every frame of a sequence -- no GT line annotations."""
    labels_path = str(Path(sequence_dir) / "Labels-GameState.json")
    sizes = parse_image_sizes(labels_path)
    frame_paths = dict(list_sequence_frames(sequence_dir))

    model.eval()
    result = {}
    for frame_id, (img_w, img_h) in sizes.items():
        frame = cv2.imread(frame_paths[frame_id])
        frame = cv2.resize(frame, (INPUT_W, INPUT_H))
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        frame = frame.transpose(2, 0, 1)
        keypoints = predict_keypoints(model, frame, device, target_w=img_w, target_h=img_h)
        result[frame_id] = {k: v for k, v in keypoints.items() if k in RELIABLE_KEYPOINT_IDS}
    return result
