"""The highest-leverage test in the project: feed ground truth straight through the
output path (bypassing every model) and confirm sn-trackeval scores it near-perfect.
This proves annotation parsing, the internal schema, the writer, and the trackeval
invocation are all correct before any model exists.
"""
import numpy as np

from gsr.ingest.gamestate_parser import parse_labels_file
from gsr.reconstruct.writer import write_predictions
from gsr.eval.run_trackeval import run_gs_hota

DATASET_ROOT = "SoccerNetData/SoccerNet/SN-GSR-2025"
TEST_SEQS = ["SNGS-033", "SNGS-034"]


def test_gt_passthrough_scores_near_perfect_gs_hota(tmp_path):
    tracker_name = "gt_passthrough"
    data_dir = tmp_path / "SoccerNetGS-valid" / tracker_name / "data"
    data_dir.mkdir(parents=True)

    for seq in TEST_SEQS:
        records = parse_labels_file(f"{DATASET_ROOT}/valid/{seq}/Labels-GameState.json")
        write_predictions(records, data_dir / f"{seq}.json")

    result = run_gs_hota(
        gt_folder=DATASET_ROOT,
        trackers_folder=tmp_path,
        tracker_name=tracker_name,
        split="valid",
        seqs=TEST_SEQS,
    )

    assert np.mean(result["HOTA"]) > 0.99


def test_gt_passthrough_scores_near_perfect_image_space_hota(tmp_path):
    """Image-space HOTA is how tracking quality (milestone 3) is graded, independent of
    calibration (stage 5 doesn't exist yet). Same passthrough idea, different eval space."""
    tracker_name = "gt_passthrough"
    data_dir = tmp_path / "SoccerNetGS-valid" / tracker_name / "data"
    data_dir.mkdir(parents=True)

    for seq in TEST_SEQS:
        records = parse_labels_file(f"{DATASET_ROOT}/valid/{seq}/Labels-GameState.json")
        write_predictions(records, data_dir / f"{seq}.json")

    result = run_gs_hota(
        gt_folder=DATASET_ROOT,
        trackers_folder=tmp_path,
        tracker_name=tracker_name,
        split="valid",
        seqs=TEST_SEQS,
        eval_space="image",
    )

    assert np.mean(result["HOTA"]) > 0.99
