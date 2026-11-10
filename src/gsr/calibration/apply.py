"""Resolves per-frame homographies and projects detections onto the pitch."""
from dataclasses import replace

from gsr.calibration.homography import fit_homography, project_point
from gsr.calibration.keypoints import CANONICAL_KEYPOINTS, extract_gt_keypoints

# A homography fit only from keypoints clustered in one small patch of the
# pitch (e.g. a single penalty area, visible when the camera is zoomed in on
# one end) reproduces that patch almost perfectly but extrapolates wildly for
# players elsewhere on the pitch -- on real data this produced ~60m errors on
# narrow-support frames vs <1m on wide-support ones. Requiring the fitted
# keypoints to span a decent chunk of the pitch's length and width rejects
# those unreliable fits in favor of the carried-forward fallback homography.
MIN_WORLD_SPAN_X = 40.0
MIN_WORLD_SPAN_Y = 25.0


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

    resolved = []
    last_good_h = None
    for frame_id in sorted(by_frame):
        keypoints = frame_keypoints.get(frame_id, {})
        image_pts = list(keypoints.values())
        world_pts = [CANONICAL_KEYPOINTS[kp_id][2] for kp_id in keypoints]
        h = fit_homography(image_pts, world_pts) if _has_wide_enough_support(world_pts) else None
        if h is None:
            # shortcut: too few visible pitch lines to calibrate this frame fresh.
            # Broadcast cameras rarely cut between consecutive frames, so reuse the
            # last successfully fit homography rather than leaving positions unresolved.
            h = last_good_h
        else:
            last_good_h = h

        for r in by_frame[frame_id]:
            if h is None:
                resolved.append(r)
            else:
                x_pitch, y_pitch = project_point(h, r.x_img, r.y_img)
                resolved.append(replace(r, x_pitch=x_pitch, y_pitch=y_pitch))
    return resolved


def _has_wide_enough_support(world_pts) -> bool:
    if not world_pts:
        return False
    xs = [p[0] for p in world_pts]
    ys = [p[1] for p in world_pts]
    return (max(xs) - min(xs)) >= MIN_WORLD_SPAN_X and (max(ys) - min(ys)) >= MIN_WORLD_SPAN_Y
