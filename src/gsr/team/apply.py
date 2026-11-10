"""Glue: pools jersey color per track from real frames, then resolves role/team per track."""
from dataclasses import replace

import numpy as np

from gsr.schema import FrameRecord
from gsr.team.affiliation import assign_roles_and_teams
from gsr.team.color import hsv_feature, torso_crop

MAX_SAMPLES_PER_TRACK = 15
MIN_BOX_AREA = 225  # ~15x15px: below this, a crop is mostly compression/background noise


def resolve_team_affiliation(records: list[FrameRecord], frame_image_loader) -> list[FrameRecord]:
    """records: every FrameRecord for one sequence (role "person" or "ball").
    frame_image_loader(frame_id) -> BGR image for that frame, read lazily as needed.
    Returns new records with role/team resolved for person tracks; ball records pass through.
    """
    track_features, track_mean_x = compute_track_features(records, frame_image_loader)
    role_team = assign_roles_and_teams(track_features, track_mean_x)
    return apply_role_team(records, role_team)


def compute_track_features(
    records: list[FrameRecord], frame_image_loader
) -> tuple[dict[int, np.ndarray], dict[int, float]]:
    """Per-track pooled color feature + mean on-screen x, for every "person" track.

    Exposed separately from resolve_team_affiliation so a cross-clip caller (see
    gsr.team.group_reconcile) can inspect a sequence's own color clusters before/instead
    of committing to this sequence's own (possibly noisy) left/right naming decision."""
    by_track: dict[int, list[FrameRecord]] = {}
    for r in records:
        if r.role == "person":
            by_track.setdefault(r.track_id, []).append(r)

    track_features, track_mean_x = {}, {}
    for track_id, track_records in by_track.items():
        # Prefer the frames where this track's box is largest (closest to camera): small,
        # distant boxes are a handful of pixels and easily dominated by background/grass
        # bleed, which pollutes the pooled color estimate far more than it helps. A hard
        # floor matters here, not just ranking -- otherwise a track with mostly-tiny boxes
        # still gets backfilled with noise once the few good frames run out.
        candidates = [r for r in track_records if r.w_img * r.h_img >= MIN_BOX_AREA] or track_records
        sample = sorted(candidates, key=lambda r: r.w_img * r.h_img, reverse=True)
        sample = sample[:MAX_SAMPLES_PER_TRACK]
        crops = [
            torso_crop(frame_image_loader(r.frame_id), r.x_img, r.y_img, r.w_img, r.h_img)
            for r in sample
        ]
        track_features[track_id] = hsv_feature(crops)
        track_mean_x[track_id] = float(np.mean([r.x_img for r in track_records]))

    return track_features, track_mean_x


def apply_role_team(records: list[FrameRecord], role_team: dict[int, tuple[str, str | None]]) -> list[FrameRecord]:
    """Maps a resolved {track_id: (role, team)} dict back onto a record list; ball
    records (absent from role_team) pass through unchanged."""
    resolved = []
    for r in records:
        if r.role != "person":
            resolved.append(r)
            continue
        role, team = role_team[r.track_id]
        resolved.append(replace(r, role=role, team=team))
    return resolved
