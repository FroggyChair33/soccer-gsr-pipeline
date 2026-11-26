"""Durable progress for chunked evaluation runs, so a run killed mid-split (e.g. by a
host memory-pressure reaper) can resume at the next unfinished (game, half) group
instead of redoing the whole validation split from scratch.
"""
import json
from pathlib import Path

_DEFAULT = {"completed_groups": [], "team_correct": 0, "team_total": 0}


def load_progress(path) -> dict:
    path = Path(path)
    if not path.exists():
        return dict(_DEFAULT)
    with open(path) as f:
        return json.load(f)


def save_progress(path, completed_groups, team_correct, team_total) -> None:
    """Writes to a temp file and renames over the target, so a kill mid-write
    never leaves a half-written progress.json for the next run to trip over."""
    path = Path(path)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    data = {
        "completed_groups": [list(g) for g in completed_groups],
        "team_correct": team_correct,
        "team_total": team_total,
    }
    with open(tmp_path, "w") as f:
        json.dump(data, f)
    tmp_path.replace(path)
