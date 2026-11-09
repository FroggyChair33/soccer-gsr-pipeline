"""FrameRecord: the per-detection interchange format shared by every pipeline stage."""
import json
from dataclasses import asdict, dataclass


@dataclass
class FrameRecord:
    frame_id: str  # SoccerNet-GSR's own image_id string, e.g. "2033000001"
    track_id: int
    role: str  # player | goalkeeper | referee | ball | other
    team: str | None  # "left" | "right" | None
    jersey: int | None  # always None in this project (jersey recognition dropped)
    x_img: float  # box center x
    y_img: float  # box bottom y
    w_img: float
    h_img: float
    x_pitch: float | None
    y_pitch: float | None


def write_jsonl(records: list[FrameRecord], path) -> None:
    with open(path, "w") as f:
        for record in records:
            f.write(json.dumps(asdict(record)) + "\n")


def read_jsonl(path) -> list[FrameRecord]:
    with open(path) as f:
        return [FrameRecord(**json.loads(line)) for line in f if line.strip()]
