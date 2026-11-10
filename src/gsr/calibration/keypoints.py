"""Canonical pitch keypoints: line-intersection points on a regulation FIFA pitch.

Cross-checked against SoccerNet's own calibration convention (the NBJW_Calib
module shipped in `sn-gamestate`, read directly from its source, not assumed):
each keypoint is the intersection of two named pitch lines the dataset already
annotates, and its world coordinate is derived from regulation pitch
dimensions (105m x 68m, 16.5m penalty area, 5.5m six-yard box, 7.32m goal).

This reuses only the *straight-line* intersections from that reference scheme
(30 points) and deliberately drops its ellipse-derived keypoints (center
circle, penalty arcs) -- those need ellipse fitting and iterative geometric
recovery that the "good enough" bar for this project doesn't justify. 30
well-spread points is already enough to fit a homography.
"""
from scipy.stats import linregress

# Defined corner-origin first (0,0 at the left goal line / top touchline corner,
# matching regulation FIFA pitch dimensions: 105x68m, 16.5m penalty area, 5.5m
# six-yard box, 7.32m goal) since that's how the reference scheme documents them.
# The dataset's own GT pitch coordinates (`bbox_pitch` in Labels-GameState.json)
# turned out to use a CENTER origin instead (0,0 at the halfway line/center
# circle) -- confirmed empirically: fitting a homography with corner-origin
# world coords reprojected player positions ~62m off from their GT bbox_pitch
# values, almost exactly sqrt(52.5^2 + 34^2), i.e. a constant half-pitch offset.
# Shifting below makes this module's output match that convention directly, so
# it's usable as-is everywhere else in the pipeline (writer.py, sn-trackeval).
_PITCH_CENTER = (52.5, 34.0)

# (line_name_a, line_name_b, (corner_origin_x_meters, corner_origin_y_meters))
_CORNER_ORIGIN_KEYPOINTS = [
    ("Side line top", "Side line left", (0.0, 0.0)),
    ("Side line top", "Middle line", (52.5, 0.0)),
    ("Side line right", "Side line top", (105.0, 0.0)),
    ("Side line left", "Big rect. left top", (0.0, 13.84)),
    ("Big rect. left top", "Big rect. left main", (16.5, 13.84)),
    ("Big rect. right top", "Big rect. right main", (88.5, 13.84)),
    ("Side line right", "Big rect. right top", (105.0, 13.84)),
    ("Side line left", "Small rect. left top", (0.0, 24.84)),
    ("Small rect. left top", "Small rect. left main", (5.5, 24.84)),
    ("Small rect. right top", "Small rect. right main", (99.5, 24.84)),
    ("Side line right", "Small rect. right top", (105.0, 24.84)),
    # Note: a goal's crossbar-post intersection is the physical TOP of the post
    # (2.44m above the pitch), not a ground-plane point -- a flat homography can't
    # represent it, so only the ground-level post-base intersections (via the goal
    # line) are kept here.
    ("Side line left", "Goal left post right", (0.0, 30.34)),
    ("Side line right", "Goal right post left", (105.0, 30.34)),
    ("Side line left", "Goal left post left", (0.0, 37.66)),
    ("Side line right", "Goal right post right", (105.0, 37.66)),
    ("Side line left", "Small rect. left bottom", (0.0, 43.16)),
    ("Small rect. left bottom", "Small rect. left main", (5.5, 43.16)),
    ("Small rect. right bottom", "Small rect. right main", (99.5, 43.16)),
    ("Side line right", "Small rect. right bottom", (105.0, 43.16)),
    ("Side line left", "Big rect. left bottom", (0.0, 54.16)),
    ("Big rect. left bottom", "Big rect. left main", (16.5, 54.16)),
    ("Big rect. right main", "Big rect. right bottom", (88.5, 54.16)),
    ("Side line right", "Big rect. right bottom", (105.0, 54.16)),
    ("Side line left", "Side line bottom", (0.0, 68.0)),
    ("Side line bottom", "Middle line", (52.5, 68.0)),
    ("Side line bottom", "Side line right", (105.0, 68.0)),
]

CANONICAL_KEYPOINTS = [
    (a, b, (x - _PITCH_CENTER[0], y - _PITCH_CENTER[1]))
    for a, b, (x, y) in _CORNER_ORIGIN_KEYPOINTS
]


def _fit_line(points, scale):
    # Jitter by index: two points can share an x or y value (a near-vertical
    # or near-horizontal line), which would otherwise make linregress divide
    # by zero. Matches the reference implementation's fix.
    xs = [p["x"] * scale[0] + i * 1e-7 for i, p in enumerate(points)]
    ys = [p["y"] * scale[1] + i * 1e-7 for i, p in enumerate(points)]
    slope, intercept, *_ = linregress(xs, ys)
    return slope, intercept


def _line_intersection(points_a, points_b, scale):
    slope_a, intercept_a = _fit_line(points_a, scale)
    slope_b, intercept_b = _fit_line(points_b, scale)
    x = (intercept_b - intercept_a) / (slope_a - slope_b)
    y = slope_a * x + intercept_a
    return x, y


def extract_gt_keypoints(lines: dict, img_w: int, img_h: int) -> dict[int, tuple[float, float]]:
    """Image-space pixel location of each canonical keypoint actually visible
    in this frame (both of its defining lines must be annotated)."""
    keypoints = {}
    for kp_id, (line_a, line_b, _world) in enumerate(CANONICAL_KEYPOINTS):
        if line_a in lines and line_b in lines:
            keypoints[kp_id] = _line_intersection(lines[line_a], lines[line_b], (img_w, img_h))
    return keypoints
