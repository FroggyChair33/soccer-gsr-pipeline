import json

import cv2
import numpy as np

from gsr.calibration.keypoints import CANONICAL_KEYPOINTS
from gsr.detection.yolo_detector import Detection
from gsr.reconstruct.pipeline import run_group_pre_calibration, run_sequence, run_sequence_pre_calibration

# 6-a-side (not 3): the k-NN "core" step in team-affiliation clustering needs each
# real track to have several same-color neighbors (k=4 by default) to tell teams
# apart from outliers reliably -- see test_team_apply.py for the same pattern.
LEFT_XS = (30, 50, 70, 90, 110, 130)
RIGHT_XS = (230, 250, 270, 290, 310, 330)


class FakeDetector:
    def __init__(self, detections):
        self._detections = detections

    def detect(self, image_path, frame_id):
        return self._detections


def _composite_frame(swapped=False):
    red_xs, blue_xs = (RIGHT_XS, LEFT_XS) if swapped else (LEFT_XS, RIGHT_XS)
    img = np.full((300, 400, 3), (34, 139, 34), dtype=np.uint8)
    for x in red_xs:
        cv2.rectangle(img, (x - 10, 100), (x + 10, 160), (0, 0, 220), -1)
    for x in blue_xs:
        cv2.rectangle(img, (x - 10, 100), (x + 10, 160), (220, 0, 0), -1)
    return img


def _write_sequence(tmp_path, n_frames=2, name="seq", swapped=False):
    seq_dir = tmp_path / name
    im_dir = seq_dir / "img1"
    im_dir.mkdir(parents=True)
    frame = _composite_frame(swapped=swapped)
    frame_ids = [f"300000{i + 1}" for i in range(n_frames)]
    images_meta = []
    for i, frame_id in enumerate(frame_ids):
        cv2.imwrite(str(im_dir / f"{i + 1:06d}.jpg"), frame)
        images_meta.append({"image_id": frame_id, "width": 400, "height": 300})
    labels = {
        "info": {"im_dir": "img1", "im_ext": ".jpg", "frame_rate": 25},
        "images": images_meta,
        "annotations": [],
    }
    (seq_dir / "Labels-GameState.json").write_text(json.dumps(labels))
    return seq_dir, frame_ids


def _detections():
    dets = [
        Detection(frame_id="", role="person", confidence=0.9, x1=x - 10, y1=100, x2=x + 10, y2=160)
        for x in (*LEFT_XS, *RIGHT_XS)
    ]
    dets.append(Detection(frame_id="", role="ball", confidence=0.9, x1=195, y1=145, x2=205, y2=155))
    return dets


def _scale_to_image(kp_id, scale=10.0):
    world_x, world_y = CANONICAL_KEYPOINTS[kp_id][2]
    return world_x * scale, world_y * scale


def test_run_sequence_wires_detection_tracking_team_and_calibration(tmp_path):
    seq_dir, frame_ids = _write_sequence(tmp_path)
    detector = FakeDetector(_detections())
    # same wide-support keypoints on every frame -- calibration isn't the thing
    # under test here, resolve_pitch_calibration already is (test_calibration_apply.py)
    good_keypoints = {kp_id: _scale_to_image(kp_id) for kp_id in (0, 2, 23, 25)}
    frame_keypoints = {fid: good_keypoints for fid in frame_ids}

    records = run_sequence(str(seq_dir), detector, frame_keypoints)

    ball = [r for r in records if r.role == "ball"]
    assert ball and all(r.team is None for r in ball)
    assert all(r.x_pitch is not None for r in ball)

    persons = [r for r in records if r.role != "ball"]
    assert persons
    for r in persons:
        assert r.x_pitch is not None
        if r.x_img in LEFT_XS:
            assert r.role == "player" and r.team == "left"
        elif r.x_img in RIGHT_XS:
            assert r.role == "player" and r.team == "right"


def test_pre_calibration_runs_detection_tracking_and_team_without_pitch_coords(tmp_path):
    # lets both ablation arms (GT keypoints vs model keypoints) share one detection
    # + tracking + team-affiliation pass instead of paying for it twice.
    seq_dir, frame_ids = _write_sequence(tmp_path)
    detector = FakeDetector(_detections())

    records = run_sequence_pre_calibration(str(seq_dir), detector)

    assert records
    assert all(r.x_pitch is None and r.y_pitch is None for r in records)
    left = next(r for r in records if r.x_img in LEFT_XS)
    assert left.role == "player" and left.team == "left"


def test_run_group_pre_calibration_fixes_a_sequence_that_disagrees_with_the_group(tmp_path):
    # seq_a: red jersey on screen-left (independently resolves red="left", matching the
    # usual convention). seq_b: the SAME two kit colors, but painted with red on
    # screen-RIGHT instead -- its own independent per-clip naming would call red="right",
    # disagreeing with seq_a even though it's the same physical team/color across the
    # group. Group reconciliation should flip seq_b back in line with the majority (seq_a).
    seq_a_dir, _ = _write_sequence(tmp_path, name="seq_a", swapped=False)
    seq_b_dir, _ = _write_sequence(tmp_path, name="seq_b", swapped=True)
    detector = FakeDetector(_detections())

    [records_a, records_b] = run_group_pre_calibration([str(seq_a_dir), str(seq_b_dir)], detector)

    # seq_a's own boxes sit at the usual LEFT_XS/RIGHT_XS, so its resolution is unaffected.
    red_a = next(r for r in records_a if r.x_img in LEFT_XS)
    assert red_a.team == "left"

    # seq_b's red boxes sit at RIGHT_XS (swapped=True), but after reconciliation they
    # must carry the SAME team label as seq_a's red boxes -- "left", not "right".
    red_b = next(r for r in records_b if r.x_img in RIGHT_XS and r.role == "player")
    assert red_b.team == "left"
    blue_b = next(r for r in records_b if r.x_img in LEFT_XS and r.role == "player")
    assert blue_b.team == "right"
