"""Decodes model heatmap output into image-pixel keypoint locations."""
from pathlib import Path

import cv2
import numpy as np
import torch

from gsr.calibration.dataset import INPUT_H, INPUT_W
from gsr.calibration.heatmap_model import KeypointHeatmapModel
from gsr.ingest.gamestate_parser import list_sequence_frames, parse_image_sizes

# Measured directly against GT (see scripts/measure_reliable_keypoint_ids.py's
# retrain postmortem): confidence 0.15-0.3 is still real signal, ~2/3 correct
# when GT has a keypoint there and tightly accurate when it is (median ~30-50px,
# in line with the >=0.3 band). Below 0.15 it collapses into noise (>50% wrong,
# and >150px median error even when "right") -- not usable. RANSAC tolerates
# the ~1/3 outlier rate in the 0.15-0.3 band fine; it can't do anything useful
# with the sub-0.15 band's near-random correspondences.
CONFIDENCE_THRESHOLD = 0.15

# shortcut: measured per-keypoint image-space error (model prediction vs GT line
# intersection) across 10 validation sequences for THIS checkpoint, stride 2 (see
# scripts/measure_reliable_keypoint_ids.py). RANSAC alone wasn't enough to reject
# the model's badly-confused keypoint ids (direct check: its inlier set on a real
# frame kept several of the worst-performing ids and dropped several of the best,
# because a sizeable wrong-but-mutually-consistent subset can out-vote the
# genuinely good one with this few, this noisy, correspondences per frame).
# Restricting to ids the model is consistently accurate on (median error well
# under 150px) fixes that at the source. Re-measured for keypoint_model_focal.pt
# (trained with the sigmoid + focal-loss phantom-keypoint fix, see
# train_keypoints.py): 25 of 26 ids now qualify, all under 30px median -- up
# from 24 of 26 on the prior checkpoint, and id 23 (previously >1900px median,
# one of only two badly-confused ids) is now reliable at 27.5px. Upgrade:
# re-measure this set if the checkpoint changes again.
RELIABLE_KEYPOINT_IDS = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24}


# ~0.8s at 25fps. Measured against real GT: at this threshold, most sequences'
# individual frames still fall short of fit_homography's 4-point minimum
# (median ids/frame is often 2-3), but a short run of nearby frames almost
# always covers enough distinct ids between them -- while staying short enough
# that a panning/zooming camera hasn't moved far enough to make a borrowed
# frame's image-space location meaningfully wrong (RANSAC absorbs the rest,
# same as it already does for detector noise).
AGGREGATION_WINDOW = 20


def aggregate_keypoints_over_window(
    frame_keypoints: dict[str, dict[int, tuple[float, float]]], window: int = AGGREGATION_WINDOW,
) -> dict[str, dict[int, tuple[float, float]]]:
    """Fills each frame's missing keypoint ids in from the nearest frame
    (within `window` positions either side) that has them; a frame's own
    detection always wins over a borrowed one. Needed because, once the model
    stops predicting phantom (invisible) keypoints, a single frame is often
    too sparse on its own to reach fit_homography's 4-point minimum."""
    frame_ids = sorted(frame_keypoints)
    result = {}
    for i, frame_id in enumerate(frame_ids):
        merged = dict(frame_keypoints[frame_id])
        for offset in range(1, window + 1):
            for j in (i - offset, i + offset):
                if 0 <= j < len(frame_ids):
                    for kp_id, pt in frame_keypoints[frame_ids[j]].items():
                        if kp_id not in merged:
                            merged[kp_id] = pt
        result[frame_id] = merged
    return result


def decode_heatmaps(heatmaps: np.ndarray, img_w: int, img_h: int, threshold: float = CONFIDENCE_THRESHOLD):
    """Per-channel peak, rescaled from heatmap resolution to image pixels.
    A channel whose peak confidence is below `threshold` is treated as
    "keypoint not visible in this frame" and omitted, mirroring GT sparsity."""
    num_keypoints, out_h, out_w = heatmaps.shape
    scale_x, scale_y = img_w / out_w, img_h / out_h

    keypoints = {}
    for k in range(num_keypoints):
        flat_idx = int(np.argmax(heatmaps[k]))
        peak = heatmaps[k].flat[flat_idx]
        if peak < threshold:
            continue
        y, x = np.unravel_index(flat_idx, (out_h, out_w))
        keypoints[k] = (float(x) * scale_x, float(y) * scale_y)
    return keypoints


def predict_keypoints(
    model: KeypointHeatmapModel, image: np.ndarray, device: str,
    target_w: int, target_h: int, threshold: float = CONFIDENCE_THRESHOLD,
):
    """image: a preprocessed (C, H, W) float array at the model's input
    resolution. Returns keypoints rescaled to (target_w, target_h) -- pass the
    ORIGINAL frame's size here to skip a separate rescale-back step, since
    decode_heatmaps' scaling is one linear step regardless of what resolution
    the image happened to be resized to before the model saw it."""
    # The model applies sigmoid internally (heatmap_model.py), so its output is
    # already a real [0,1] probability -- no extra activation needed here.
    with torch.no_grad():
        x = torch.from_numpy(image).unsqueeze(0).to(device)
        heatmaps = model(x)[0].cpu().numpy()
    return decode_heatmaps(heatmaps, img_w=target_w, img_h=target_h, threshold=threshold)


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
    return aggregate_keypoints_over_window(result)
