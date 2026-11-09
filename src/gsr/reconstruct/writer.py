"""Writes FrameRecords into sn-trackeval's SoccerNet-GSR prediction JSON schema."""
import json

from gsr.schema import FrameRecord

ROLE_TO_CATEGORY_ID = {
    "player": 1, "goalkeeper": 2, "referee": 3, "ball": 4, "other": 7,
    "person": 1,  # provisional role from detection/tracking, before stage 4 resolves it
}


def write_predictions(records: list[FrameRecord], path) -> None:
    predictions = []
    for r in records:
        bbox_image = {
            "x": r.x_img - r.w_img / 2, "y": r.y_img - r.h_img,
            "w": r.w_img, "h": r.h_img,
        }
        bbox_pitch = None
        if r.x_pitch is not None:
            # shortcut: no detection box width is tracked in pitch space yet, so left/right
            # collapse onto the middle point. Fine for now: the default (gaussian) similarity
            # metric only reads the middle point. Upgrade when stage 6 projects real box
            # width to pitch space.
            bbox_pitch = {
                "x_bottom_left": r.x_pitch, "x_bottom_middle": r.x_pitch, "x_bottom_right": r.x_pitch,
                "y_bottom_left": r.y_pitch, "y_bottom_middle": r.y_pitch, "y_bottom_right": r.y_pitch,
            }
        predictions.append({
            "image_id": r.frame_id,
            "track_id": r.track_id,
            "supercategory": "object",
            "category_id": ROLE_TO_CATEGORY_ID[r.role],
            "attributes": {"role": r.role, "team": r.team, "jersey": r.jersey},
            "bbox_image": bbox_image,
            "bbox_pitch": bbox_pitch,
        })

    with open(path, "w") as f:
        json.dump({"predictions": predictions}, f)
