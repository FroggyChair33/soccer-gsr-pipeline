"""Cross-clip left/right reconciliation for sequences sharing the same game+half.

Each sequence independently names its two color clusters "left"/"right" from that one
clip's own mean on-screen player position (see gsr.team.affiliation) -- a signal that's
often too weak to trust alone: SoccerNet-GSR clips are centered on notable actions (e.g.
a shot on target), so both teams are frequently bunched near the same goal for the whole
clip, making the two clusters' mean x nearly tied. Every clip in a (game, half) group
shares the same two kits and the same fixed camera framing, so a sequence whose color
clusters don't match the rest of the group's naming convention is almost certainly the
one that got the coin flip wrong, not the majority.
"""
import numpy as np
from dataclasses import replace

from gsr.schema import FrameRecord

_FLIP = {"left": "right", "right": "left"}


def _team_centroids(records: list[FrameRecord], track_features: dict[int, np.ndarray]):
    track_to_team = {r.track_id: r.team for r in records if r.role == "player"}
    left = [track_features[t] for t, team in track_to_team.items() if team == "left"]
    right = [track_features[t] for t, team in track_to_team.items() if team == "right"]
    return (
        np.mean(left, axis=0) if left else None,
        np.mean(right, axis=0) if right else None,
    )


def reconcile_group_team_labels(
    per_sequence_records: list[list[FrameRecord]],
    per_sequence_track_features: list[dict[int, np.ndarray]],
) -> list[list[FrameRecord]]:
    """per_sequence_records: each sequence's already-resolved records (see
    gsr.team.apply.apply_role_team) -- one sequence's worth of "left"/"right" team
    labels, independently decided. per_sequence_track_features: that same sequence's
    {track_id: pooled color feature}, as returned by apply.compute_track_features.

    Flips whichever sequences disagree with the group's majority color->name mapping.
    A sequence with fewer than two teams present (nothing to compare) is left as-is.
    """
    centroids = [
        _team_centroids(records, features)
        for records, features in zip(per_sequence_records, per_sequence_track_features)
    ]
    comparable = [left is not None and right is not None for left, right in centroids]

    ref_idx = next((i for i, ok in enumerate(comparable) if ok), None)
    if ref_idx is None:
        return per_sequence_records
    ref_left, ref_right = centroids[ref_idx]

    agrees = []
    for ok, (left, right) in zip(comparable, centroids):
        if not ok:
            agrees.append(None)
            continue
        same = np.linalg.norm(left - ref_left) + np.linalg.norm(right - ref_right)
        swapped = np.linalg.norm(left - ref_right) + np.linalg.norm(right - ref_left)
        agrees.append(same <= swapped)

    known = [a for a in agrees if a is not None]
    n_agree = sum(known)
    # shortcut: an exact 50/50 split has no real majority to defer to -- default to
    # "agree" (leave the reference's own orientation as the group's convention).
    majority_is_agree = n_agree >= (len(known) - n_agree)

    result = []
    for records, agree in zip(per_sequence_records, agrees):
        if agree is None or agree == majority_is_agree:
            result.append(records)
        else:
            result.append([
                replace(r, team=_FLIP[r.team]) if r.team in _FLIP else r for r in records
            ])
    return result
