from gsr.detection.yolo_detector import Detection
from gsr.tracking.bytetrack_tracker import SequenceTracker


def _det(frame_id, x, y, w=20, h=40, conf=0.9):
    return Detection(frame_id=frame_id, role="person", confidence=conf, x1=x, y1=y, x2=x + w, y2=y + h)


def test_track_id_persists_across_a_short_detection_gap():
    tracker = SequenceTracker()
    box_b_ids = []

    for i in range(7):
        dets = [_det(f"f{i}", x=10 + i * 5, y=10)]  # box A: always present
        if i != 3:  # box B: dropped out for one frame (simulated missed detection)
            dets.append(_det(f"f{i}", x=300 + i * 5, y=10))

        records = sorted(tracker.update(f"f{i}", dets, role="person"), key=lambda r: r.x_img)
        if len(records) == 2:  # both boxes confirmed and present this frame
            box_b_ids.append(records[-1].track_id)

    assert len(box_b_ids) >= 2  # the gap didn't prevent box B from reappearing as confirmed
    assert len(set(box_b_ids)) == 1  # same track_id before and after the gap


def test_low_confidence_detections_can_still_confirm_a_track():
    # The detector is deliberately run at conf=0.1 (see yolo_detector.py) to favor
    # recall -- but ByteTrackTracker's stock defaults (track_activation_threshold=0.7,
    # high_conf_det_threshold=0.6) sit well above that floor, so most of those
    # low-confidence-but-real detections could never start, or even extend, a track at
    # all. A track must still get confirmed from detections at that same low confidence.
    tracker = SequenceTracker()
    confirmed = []
    for i in range(3):
        records = tracker.update(f"f{i}", [_det(f"f{i}", x=10 + i * 5, y=10, conf=0.15)], role="person")
        confirmed.extend(records)

    assert len(confirmed) >= 2


def test_records_carry_no_pitch_coordinates_yet():
    tracker = SequenceTracker()
    tracker.update("f0", [_det("f0", x=10, y=10)], role="person")
    records = tracker.update("f1", [_det("f1", x=12, y=10)], role="person")  # 2nd frame: now confirmed

    assert records[0].x_pitch is None
    assert records[0].y_pitch is None
    assert records[0].team is None
