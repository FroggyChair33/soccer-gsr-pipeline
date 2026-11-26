"""Orchestrates one real sequence through detection -> tracking -> team
affiliation -> pitch calibration, end to end, producing final per-frame records.

frame_keypoints is injected rather than computed here so this module stays
agnostic to which calibration arm (GT line annotations vs the trained model)
produced it -- matching how resolve_pitch_calibration itself is arm-agnostic.
"""
import cv2

from gsr.calibration.apply import resolve_pitch_calibration
from gsr.ingest.gamestate_parser import list_sequence_frames
from gsr.schema import FrameRecord
from gsr.team.affiliation import assign_roles_and_teams
from gsr.team.apply import apply_role_team, compute_track_features, resolve_team_affiliation
from gsr.team.group_reconcile import reconcile_group_team_labels
from gsr.tracking.bytetrack_tracker import SequenceTracker


def _run_detection_and_tracking(sequence_dir, detector) -> list[FrameRecord]:
    """Detection -> tracking only, role person/ball, team unset."""
    frames = list_sequence_frames(sequence_dir)

    # separate trackers: person and ball are different populations and must
    # never share a track-id space (see bytetrack_tracker.py).
    person_tracker = SequenceTracker()
    ball_tracker = SequenceTracker()
    records: list[FrameRecord] = []
    for frame_id, image_path in frames:
        detections = detector.detect(image_path, frame_id)
        person_dets = [d for d in detections if d.role == "person"]
        ball_dets = [d for d in detections if d.role == "ball"]
        records += person_tracker.update(frame_id, person_dets, role="person")
        records += ball_tracker.update(frame_id, ball_dets, role="ball")
    return records


def _image_loader(sequence_dir):
    """compute_track_features only ever slices a tiny torso crop out of whatever
    this returns, and discards the rest -- caching full decoded frames here was
    measured retaining 2.27GB for a single real sequence (365 unique full-res
    frames, most only ever read once or twice across different tracks), which
    is almost certainly what's been triggering the host's memory-pressure
    killer. Re-reading from disk on each call trades a little redundant decode
    time (each frame typically requested by only ~1-2 tracks) for keeping
    memory bounded to one frame at a time."""
    frame_paths = dict(list_sequence_frames(sequence_dir))
    return lambda frame_id: cv2.imread(frame_paths[frame_id])


def run_sequence_pre_calibration(sequence_dir, detector) -> list[FrameRecord]:
    """Detection -> tracking -> team affiliation only, x_pitch/y_pitch left unset.

    Split out from calibration so both ablation arms (GT line annotations vs the
    trained keypoint model) can share this expensive pass once per sequence,
    instead of re-running detection and tracking for each arm.
    """
    records = _run_detection_and_tracking(sequence_dir, detector)
    return resolve_team_affiliation(records, _image_loader(sequence_dir))


def run_group_pre_calibration(sequence_dirs: list[str], detector) -> list[list[FrameRecord]]:
    """Same as run_sequence_pre_calibration, but for every sequence in one (game, half)
    group together, so the left/right naming -- too ambiguous to trust from a single
    ~30s clip alone (see gsr.team.group_reconcile) -- is reconciled once across every
    clip that shares the same two kits and camera framing, instead of independently
    per clip.
    """
    per_seq_records, per_seq_features = [], []
    for sequence_dir in sequence_dirs:
        records = _run_detection_and_tracking(sequence_dir, detector)
        track_features, track_mean_x = compute_track_features(records, _image_loader(sequence_dir))
        role_team = assign_roles_and_teams(track_features, track_mean_x)
        per_seq_records.append(apply_role_team(records, role_team))
        per_seq_features.append(track_features)
    return reconcile_group_team_labels(per_seq_records, per_seq_features)


def run_sequence(sequence_dir, detector, frame_keypoints: dict) -> list[FrameRecord]:
    records = run_sequence_pre_calibration(sequence_dir, detector)
    return resolve_pitch_calibration(records, frame_keypoints)
