from gsr.ingest.gamestate_parser import parse_labels_file

SEQ_PATH = "SoccerNetData/SoccerNet/SN-GSR-2025/valid/SNGS-033/Labels-GameState.json"


def test_parses_known_referee_and_ball_detections_on_first_frame():
    records = parse_labels_file(SEQ_PATH)

    first_frame = [r for r in records if r.frame_id == "2033000001"]
    referee = next(r for r in first_frame if r.track_id == 1)
    ball = next(r for r in first_frame if r.track_id == 4)

    assert referee.role == "referee"
    assert referee.team is None
    assert referee.x_img == 1472.0  # bbox_image.x_center
    assert referee.y_img == 938.0  # bbox_image.y + h = 798 + 140
    assert referee.w_img == 62.0
    assert referee.h_img == 140.0
    assert referee.x_pitch == 18.2822622968887  # bbox_pitch.x_bottom_middle
    assert referee.y_pitch == 34.475176364049915  # bbox_pitch.y_bottom_middle

    assert ball.role == "ball"
    assert ball.jersey is None


def test_ignores_pitch_and_camera_annotations():
    records = parse_labels_file(SEQ_PATH)

    assert all(r.role in {"player", "goalkeeper", "referee", "ball", "other"} for r in records)
