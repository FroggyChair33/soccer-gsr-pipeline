import cv2
import numpy as np

from gsr.schema import FrameRecord
from gsr.team.apply import resolve_team_affiliation


def _solid_frame(h, s, v, width=1920, height=1080):
    hsv = np.full((height, width, 3), (h, s, v), dtype=np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

# one synthetic "frame" per color group; loader just returns the right solid-color canvas
FRAMES = {
    "left": _solid_frame(h=0, s=200, v=200),
    "right": _solid_frame(h=120, s=200, v=200),
}


def _record(frame_id, track_id, role, x_img):
    return FrameRecord(frame_id=frame_id, track_id=track_id, role=role, team=None, jersey=None,
                        x_img=x_img, y_img=100.0, w_img=40.0, h_img=80.0, x_pitch=None, y_pitch=None)


def test_resolves_role_and_team_from_pooled_color_and_passes_ball_through():
    records = []
    for track_id in range(5):  # "left" team, left side of screen
        records.append(_record("left", track_id, role="person", x_img=300 + track_id))
    for track_id in range(5, 10):  # "right" team, right side of screen
        records.append(_record("right", track_id, role="person", x_img=1600 + track_id))
    records.append(_record("left", 99, role="ball", x_img=500))

    def loader(frame_id):
        return FRAMES[frame_id]

    resolved = resolve_team_affiliation(records, loader)

    ball = next(r for r in resolved if r.track_id == 99)
    assert ball.role == "ball"
    assert ball.team is None

    left_team_roles = {r.team for r in resolved if r.track_id < 5}
    right_team_roles = {r.team for r in resolved if 5 <= r.track_id < 10}
    assert left_team_roles == {"left"}
    assert right_team_roles == {"right"}


def test_prefers_large_boxes_over_small_noisy_ones_when_pooling_color():
    # Most of this track's frames are tiny, background-contaminated boxes with a color
    # that doesn't match either team; only its few large (close-to-camera) frames carry
    # the track's real jersey color. Sampling should favor those, not an even spread.
    frames = {"left": FRAMES["left"], "right": FRAMES["right"], "noise": _solid_frame(h=60, s=10, v=180)}

    def loader(frame_id):
        return frames[frame_id]

    records = []
    for track_id in range(5):  # clean "left" team tracks, for the clustering to anchor on
        records.append(_record("left", track_id, role="person", x_img=300 + track_id))
    for track_id in range(5, 10):  # clean "right" team tracks
        records.append(_record("right", track_id, role="person", x_img=1600 + track_id))

    # the track under test: 20 tiny noisy frames + 3 large, genuinely "left"-colored frames
    noisy = [_record("noise", 99, role="person", x_img=310) for _ in range(20)]
    for r in noisy:
        object.__setattr__(r, "w_img", 4.0)
        object.__setattr__(r, "h_img", 4.0)
    real = [_record("left", 99, role="person", x_img=310) for _ in range(3)]
    records += noisy + real

    resolved = resolve_team_affiliation(records, loader)
    assert next(r.team for r in resolved if r.track_id == 99) == "left"
