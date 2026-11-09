"""Assigns persistent track IDs to a stream of per-frame detections via ByteTrack.

ByteTrack specifically (over a plain IoU tracker) matters here because broadcast footage
has real occlusion: players cross paths and the ball disappears behind bodies. ByteTrack's
two-stage association keeps a track alive on low-confidence/absent detections for a short
buffer, bridging exactly that kind of gap instead of starting a new ID.
"""
import numpy as np
import supervision as sv
from trackers import ByteTrackTracker

from gsr.detection.yolo_detector import Detection
from gsr.schema import FrameRecord


class SequenceTracker:
    """Tracks one object class across a sequence's frames, called once per frame in order.

    One instance per role (person, ball): they are different populations of objects and
    must never share a track-ID space.
    """

    def __init__(self):
        self._tracker = ByteTrackTracker()

    def update(self, frame_id: str, detections: list[Detection], role: str) -> list[FrameRecord]:
        if detections:
            xyxy = np.array([[d.x1, d.y1, d.x2, d.y2] for d in detections], dtype=float)
            confidence = np.array([d.confidence for d in detections], dtype=float)
        else:
            xyxy = np.empty((0, 4))
            confidence = np.empty((0,))

        tracked = self._tracker.update(sv.Detections(xyxy=xyxy, confidence=confidence))

        records = []
        for (x1, y1, x2, y2), track_id in zip(tracked.xyxy, tracked.tracker_id):
            if track_id == -1:
                continue  # not yet confirmed (fewer than minimum_consecutive_frames seen)
            records.append(FrameRecord(
                frame_id=frame_id,
                track_id=int(track_id),
                role=role,
                team=None,
                jersey=None,
                x_img=(x1 + x2) / 2,
                y_img=y2,
                w_img=x2 - x1,
                h_img=y2 - y1,
                x_pitch=None,
                y_pitch=None,
            ))
        return records
