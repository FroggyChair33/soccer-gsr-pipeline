import json

from gsr.schema import FrameRecord
from gsr.reconstruct.writer import write_predictions


def test_writes_predictions_in_sn_trackeval_schema(tmp_path):
    records = [
        FrameRecord(frame_id="2033000001", track_id=1, role="referee", team=None, jersey=None,
                    x_img=1472.0, y_img=938.0, w_img=62.0, h_img=140.0, x_pitch=18.28, y_pitch=34.48),
        FrameRecord(frame_id="2033000001", track_id=7, role="player", team="left", jersey=None,
                    x_img=500.0, y_img=600.0, w_img=40.0, h_img=100.0, x_pitch=10.0, y_pitch=20.0),
    ]
    path = tmp_path / "SNGS-033.json"

    write_predictions(records, path)

    data = json.loads(path.read_text())
    preds = data["predictions"]
    assert len(preds) == 2

    referee = next(p for p in preds if p["track_id"] == 1)
    assert referee["supercategory"] == "object"
    assert referee["category_id"] == 3  # referee
    assert referee["image_id"] == "2033000001"
    assert referee["attributes"] == {"role": "referee", "team": None, "jersey": None}
    assert referee["bbox_pitch"]["x_bottom_middle"] == 18.28
    assert referee["bbox_pitch"]["y_bottom_middle"] == 34.48
    # shortcut: no detection box width yet, so left/right collapse onto the middle point
    assert referee["bbox_pitch"]["x_bottom_left"] == referee["bbox_pitch"]["x_bottom_right"] == 18.28

    assert referee["bbox_image"] == {"x": 1441.0, "y": 798.0, "w": 62.0, "h": 140.0}

    player = next(p for p in preds if p["track_id"] == 7)
    assert player["category_id"] == 1  # player
    assert player["attributes"]["team"] == "left"


def test_provisional_person_role_writes_a_valid_category_id(tmp_path):
    records = [
        FrameRecord(frame_id="f0", track_id=9, role="person", team=None, jersey=None,
                    x_img=100.0, y_img=200.0, w_img=40.0, h_img=100.0, x_pitch=None, y_pitch=None),
    ]
    path = tmp_path / "pre_team_affiliation.json"

    write_predictions(records, path)

    pred = json.loads(path.read_text())["predictions"][0]
    assert pred["attributes"]["role"] == "person"
    assert isinstance(pred["category_id"], int)


def test_missing_pitch_coordinates_write_as_null(tmp_path):
    records = [
        FrameRecord(frame_id="f0", track_id=1, role="player", team=None, jersey=None,
                    x_img=100.0, y_img=200.0, w_img=40.0, h_img=100.0, x_pitch=None, y_pitch=None),
    ]
    path = tmp_path / "pre_calibration.json"

    write_predictions(records, path)

    pred = json.loads(path.read_text())["predictions"][0]
    assert pred["bbox_pitch"] is None
    assert pred["bbox_image"] == {"x": 80.0, "y": 100.0, "w": 40.0, "h": 100.0}
