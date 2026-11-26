from pathlib import Path

from gsr.eval.progress import load_progress, save_progress


def test_load_progress_missing_file_returns_defaults(tmp_path):
    progress = load_progress(tmp_path / "progress.json")

    assert progress == {"completed_groups": [], "team_correct": 0, "team_total": 0}


def test_save_then_load_round_trips_completed_groups_and_counts(tmp_path):
    path = tmp_path / "progress.json"

    save_progress(path, completed_groups=[("2", "1"), ("2", "2")], team_correct=42, team_total=50)
    progress = load_progress(path)

    assert progress == {"completed_groups": [["2", "1"], ["2", "2"]], "team_correct": 42, "team_total": 50}


def test_save_does_not_leave_a_tmp_file_behind(tmp_path):
    path = tmp_path / "progress.json"

    save_progress(path, completed_groups=[], team_correct=0, team_total=0)

    assert not Path(str(path) + ".tmp").exists()
