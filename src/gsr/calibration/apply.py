"""Resolves per-frame homographies and projects detections onto the pitch."""
import statistics
from dataclasses import replace
from math import hypot

import numpy as np

from gsr.calibration.homography import fit_homography, project_point
from gsr.calibration.keypoints import CANONICAL_KEYPOINTS, extract_gt_keypoints

# Originally 20.0, sized against the old phantom-keypoint model's dense (if
# dishonest) correspondences, which RANSAC could lock onto as a self-consistent
# but wrong cluster -- comparing where THIS frame's own detections land under
# the fresh fit vs. the carried-forward homography caught that without needing
# any new model signal. Once the phantom-keypoint bug was fixed at the source
# (focal loss, see train_keypoints.py), a real but sparse/minimal (often
# exactly 4-point) RANSAC fit turned out to have far more natural frame-to-
# frame variance than the old dense fits did -- 20.0 started rejecting the
# large majority of genuinely-fine fits, not just poisoned ones (measured
# directly: forced 93-99% of frames into homography-interpolation across gaps,
# which is itself far less accurate than a direct fit -- median GT-keypoint
# reprojection error 37-65m when interpolated vs 2-10m when a direct fit
# survives, across every variant tested). Measured the rejection threshold's
# actual effect directly (scripts/diagnose_jump_guard_causal.py-style sweep
# over 5 validation sequences): raising it to 150 gets ~95% of the benefit of
# disabling the guard entirely (direct-fit rate 6.4%->48.3%, median error
# 43.6m->16.1m, vs 52.4%/15.5m with no guard at all) while still rejecting the
# genuinely pathological tail a minimal-point fit can produce (measured: p99
# of accepted fits' own error was 217m, worst case 8300m -- real degenerate
# RANSAC explosions, not just ordinary noise). Upgrade: re-measure if the
# keypoint model or RELIABLE_KEYPOINT_IDS changes again.
MAX_HOMOGRAPHY_JUMP_METERS = 150.0


def gt_frame_keypoints(lines_by_frame: dict, sizes_by_frame: dict) -> dict[str, dict[int, tuple[float, float]]]:
    """The GT-calibration ablation arm: keypoints straight from annotated pitch lines, no model."""
    return {
        frame_id: extract_gt_keypoints(lines, *sizes_by_frame[frame_id])
        for frame_id, lines in lines_by_frame.items()
    }


def resolve_pitch_calibration(records, frame_keypoints: dict[str, dict[int, tuple[float, float]]]) -> list:
    by_frame = {}
    for r in records:
        by_frame.setdefault(r.frame_id, []).append(r)

    frame_ids = sorted(by_frame)
    homographies = {}
    last_good_h = None
    for frame_id in frame_ids:
        keypoints = frame_keypoints.get(frame_id, {})
        image_pts = list(keypoints.values())
        world_pts = [CANONICAL_KEYPOINTS[kp_id][2] for kp_id in keypoints]
        h = fit_homography(image_pts, world_pts)
        if h is not None and last_good_h is not None and _is_implausible_jump(h, last_good_h, by_frame[frame_id]):
            h = None
        if h is not None:
            last_good_h = h
        homographies[frame_id] = h

    homographies = _fill_gaps_by_interpolation(frame_ids, homographies)

    resolved = []
    for frame_id in frame_ids:
        h = homographies[frame_id]
        for r in by_frame[frame_id]:
            if h is None:
                resolved.append(r)
            else:
                x_pitch, y_pitch = project_point(h, r.x_img, r.y_img)
                resolved.append(replace(r, x_pitch=x_pitch, y_pitch=y_pitch))
    return resolved


def _fill_gaps_by_interpolation(frame_ids: list[str], homographies: dict) -> dict:
    """A frame with no usable fit of its own (too few keypoints, or rejected by
    the jump-guard) gets a homography blended between the nearest good fit
    before and after it, proportional to its position between them -- a
    broadcast camera moves smoothly within a shot, so this tracks a slow
    pan/zoom through a gap far better than freezing whichever good fit came
    first (the previous behavior, still used when only one side has one)."""
    n = len(frame_ids)
    nearest_before = [None] * n
    last = None
    for i in range(n):
        if homographies[frame_ids[i]] is not None:
            last = i
        nearest_before[i] = last

    nearest_after = [None] * n
    nxt = None
    for i in range(n - 1, -1, -1):
        if homographies[frame_ids[i]] is not None:
            nxt = i
        nearest_after[i] = nxt

    filled = dict(homographies)
    for i, frame_id in enumerate(frame_ids):
        if filled[frame_id] is not None:
            continue
        before, after = nearest_before[i], nearest_after[i]
        if before is not None and after is not None:
            t = (i - before) / (after - before)
            filled[frame_id] = _interpolate_homography(homographies[frame_ids[before]], homographies[frame_ids[after]], t)
        elif before is not None:
            filled[frame_id] = homographies[frame_ids[before]]
        elif after is not None:
            filled[frame_id] = homographies[frame_ids[after]]
    return filled


def _interpolate_homography(h_before: np.ndarray, h_after: np.ndarray, t: float) -> np.ndarray:
    """Element-wise blend of the two (normalized) matrices. An approximation --
    a physically exact camera-motion interpolation would decompose into
    rotation/translation/zoom -- but a broadcast homography changes smoothly
    enough frame-to-frame that this tracks it well, and matches this
    project's good-enough bar."""
    a = h_before / h_before[2, 2]
    b = h_after / h_after[2, 2]
    return (1 - t) * a + t * b


def _is_implausible_jump(candidate_h, reference_h, frame_records) -> bool:
    if not frame_records:
        return False
    displacements = []
    for r in frame_records:
        cx, cy = project_point(candidate_h, r.x_img, r.y_img)
        rx, ry = project_point(reference_h, r.x_img, r.y_img)
        displacements.append(hypot(cx - rx, cy - ry))
    return statistics.median(displacements) > MAX_HOMOGRAPHY_JUMP_METERS
