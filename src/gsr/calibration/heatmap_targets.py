"""Builds Gaussian heatmap training targets from sparse keypoint locations."""
import numpy as np

from gsr.calibration.keypoints import CANONICAL_KEYPOINTS

NUM_KEYPOINTS = len(CANONICAL_KEYPOINTS)


def make_heatmap_targets(
    keypoints: dict[int, tuple[float, float]], img_w: int, img_h: int, out_w: int, out_h: int, sigma: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-keypoint Gaussian heatmap (peak 1.0) at the output resolution, plus a
    per-channel visibility mask -- a keypoint missing from this frame (line not
    visible) gets an all-zero heatmap and mask=0, so its channel is excluded
    from the training loss rather than taught "not present here"."""
    heatmaps = np.zeros((NUM_KEYPOINTS, out_h, out_w), dtype=np.float32)
    mask = np.zeros(NUM_KEYPOINTS, dtype=np.float32)

    ys, xs = np.mgrid[0:out_h, 0:out_w]
    scale_x, scale_y = out_w / img_w, out_h / img_h
    for kp_id, (x_img, y_img) in keypoints.items():
        cx, cy = x_img * scale_x, y_img * scale_y
        if not (0 <= cx < out_w and 0 <= cy < out_h):
            continue
        # Round to the nearest output pixel before splatting the Gaussian, so
        # that pixel's value is exactly exp(0) == 1.0 regardless of the
        # keypoint's sub-pixel offset. A focal/CornerNet-style loss identifies
        # its "positive" pixel by an exact target == 1 check -- without the
        # rounding, a continuous (cx, cy) almost never lands exactly on a
        # pixel center, so that check never matches on real data and the
        # model gets zero positive-gradient signal (confirmed: this collapsed
        # a real training run to predicting near-zero everywhere).
        px, py = round(cx), round(cy)
        heatmaps[kp_id] = np.exp(-((xs - px) ** 2 + (ys - py) ** 2) / (2 * sigma ** 2))
        mask[kp_id] = 1.0

    return heatmaps, mask
