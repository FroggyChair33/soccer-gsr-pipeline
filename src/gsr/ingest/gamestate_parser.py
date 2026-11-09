"""Parses a SoccerNet-GSR Labels-GameState.json file into FrameRecords."""
import json

from gsr.schema import FrameRecord


def parse_labels_file(path) -> list[FrameRecord]:
    with open(path) as f:
        data = json.load(f)

    records = []
    for anno in data["annotations"]:
        if anno["supercategory"] != "object":  # skip pitch/camera annotations
            continue
        bbox_image = anno["bbox_image"]
        bbox_pitch = anno["bbox_pitch"]
        attrs = anno["attributes"]
        records.append(FrameRecord(
            frame_id=anno["image_id"],
            track_id=anno["track_id"],
            role=attrs["role"],
            team=attrs["team"],
            jersey=attrs["jersey"],
            x_img=bbox_image["x_center"],
            y_img=bbox_image["y"] + bbox_image["h"],
            w_img=bbox_image["w"],
            h_img=bbox_image["h"],
            x_pitch=bbox_pitch["x_bottom_middle"] if bbox_pitch else None,
            y_pitch=bbox_pitch["y_bottom_middle"] if bbox_pitch else None,
        ))
    return records
