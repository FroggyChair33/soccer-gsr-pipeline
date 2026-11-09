from gsr.detection.yolo_detector import YoloDetector

FRAME_PATH = "SoccerNetData/SoccerNet/SN-GSR-2025/valid/SNGS-033/img1/000001.jpg"


def test_detects_many_people_on_a_real_broadcast_frame():
    detector = YoloDetector()

    detections = detector.detect(FRAME_PATH, frame_id="2033000001")

    people = [d for d in detections if d.role == "person"]
    assert len(people) >= 10  # a broadcast frame has ~20+ players/refs visible
    for d in people:
        assert 0.0 <= d.confidence <= 1.0
        assert d.x1 < d.x2
        assert d.y1 < d.y2


def test_only_emits_person_and_ball_roles():
    detector = YoloDetector()

    detections = detector.detect(FRAME_PATH, frame_id="2033000001")

    assert all(d.role in {"person", "ball"} for d in detections)
