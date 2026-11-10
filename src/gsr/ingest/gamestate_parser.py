"""Parses a SoccerNet-GSR Labels-GameState.json file into FrameRecords."""
import json
from pathlib import Path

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


def parse_pitch_lines(path) -> dict[str, dict[str, list[dict]]]:
    """Per-frame named pitch-line annotations, in normalized [0,1] image coords."""
    with open(path) as f:
        data = json.load(f)

    lines_by_frame = {}
    for anno in data["annotations"]:
        if anno["supercategory"] == "pitch":
            lines_by_frame[anno["image_id"]] = anno["lines"]
    return lines_by_frame


def parse_image_sizes(path) -> dict[str, tuple[int, int]]:
    """Per-frame (width, height) in pixels."""
    with open(path) as f:
        data = json.load(f)

    return {img["image_id"]: (img["width"], img["height"]) for img in data["images"]}


def parse_game_half(path) -> tuple[str, str]:
    """(game_id, half) this sequence's clip was taken from, e.g. ("2", "1") -- clips
    sharing both share the same two kits and fixed camera framing, the basis for
    cross-clip team-label reconciliation (see gsr.team.group_reconcile)."""
    with open(path) as f:
        info = json.load(f)["info"]
    half = info["game_time_start"].split(" - ")[0].strip()
    return info["game_id"], half


def list_sequence_frames(sequence_dir) -> list[tuple[str, str]]:
    """(frame_id, image_path) pairs for every frame in a real sequence, in frame order."""
    labels_path = Path(sequence_dir) / "Labels-GameState.json"
    with open(labels_path) as f:
        info = json.load(f)["info"]
    sizes = parse_image_sizes(str(labels_path))
    im_dir = Path(sequence_dir) / info["im_dir"]
    ext = info["im_ext"]
    return [
        (frame_id, str(im_dir / f"{int(frame_id[-6:]):06d}{ext}"))
        for frame_id in sorted(sizes, key=int)
    ]
