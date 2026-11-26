"""Generic person/ball detection via a pretrained (COCO) YOLO checkpoint.

No fine-tuning, no player/goalkeeper/referee class head: role (player vs goalkeeper vs
referee) is resolved downstream in the team-affiliation stage via jersey-color clustering,
not here. See the project plan for the reasoning.
"""
from dataclasses import dataclass

from ultralytics import YOLO

COCO_CLASS_TO_ROLE = {0: "person", 32: "ball"}


@dataclass
class Detection:
    frame_id: str
    role: str  # "person" | "ball" -- refined into player/goalkeeper/referee in stage 4
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float


class YoloDetector:
    def __init__(self, weights="yolo11l.pt", conf=0.1):
        # conf=0.1 (lower than ultralytics' 0.25 default) trades precision for recall,
        # matching this stage's target metric (recall on visible outfield players).
        self.model = YOLO(weights)
        self.conf = conf

    def detect(self, image_path, frame_id: str) -> list[Detection]:
        result = self.model.predict(
            image_path, conf=self.conf, classes=list(COCO_CLASS_TO_ROLE), verbose=False
        )[0]
        detections = []
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            detections.append(Detection(
                frame_id=frame_id,
                role=COCO_CLASS_TO_ROLE[int(box.cls[0])],
                confidence=float(box.conf[0]),
                x1=x1, y1=y1, x2=x2, y2=y2,
            ))
        return detections
