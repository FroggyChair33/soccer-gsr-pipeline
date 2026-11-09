"""Invokes the official sn-trackeval GS-HOTA scoring on a predictions folder."""
import sys
from pathlib import Path

_TRACKEVAL_ROOT = Path(__file__).resolve().parents[3] / "third_party" / "sn-trackeval"
if str(_TRACKEVAL_ROOT) not in sys.path:
    sys.path.insert(0, str(_TRACKEVAL_ROOT))

import trackeval  # noqa: E402


def run_gs_hota(gt_folder, trackers_folder, tracker_name, split="valid", seqs=None,
                 eval_space="pitch", use_roles=True, use_teams=True):
    """Returns the combined-sequence HOTA result dict (res['COMBINED_SEQ']['person']['HOTA']).

    eval_space="image" scores IoU over image-space boxes -- independent of calibration, used
    to grade tracking quality (milestone 3) before stage 5 (calibration) exists.
    eval_space="pitch" (default) is the official GS-HOTA space used for the final/ablation score.

    use_roles/use_teams default True (the official config) but must be set False to grade
    tracking in isolation, before stage 4 (team affiliation) has resolved role/team at all --
    otherwise every comparison fails to match on an attribute this stage doesn't produce yet.
    """
    dataset_config = trackeval.datasets.SoccerNetGS.get_default_dataset_config()
    dataset_config.update({
        "GT_FOLDER": str(gt_folder),
        "TRACKERS_FOLDER": str(trackers_folder),
        "SPLIT_TO_EVAL": split,
        "TRACKERS_TO_EVAL": [tracker_name],
        "USE_JERSEY_NUMBERS": False,  # jersey-number recognition is out of scope for this project
        "USE_ROLES": use_roles,
        "USE_TEAMS": use_teams,
        "EVAL_SPACE": eval_space,
        "PRINT_CONFIG": False,
    })
    if seqs is not None:
        dataset_config["SEQ_INFO"] = {seq: None for seq in seqs}

    eval_config = trackeval.Evaluator.get_default_eval_config()
    eval_config["PRINT_RESULTS"] = False
    eval_config["PRINT_CONFIG"] = False

    evaluator = trackeval.Evaluator(eval_config)
    dataset = trackeval.datasets.SoccerNetGS(dataset_config)
    metrics = [trackeval.metrics.HOTA({"THRESHOLD": 0.5})]

    output_res, _ = evaluator.evaluate([dataset], metrics)
    return output_res["SoccerNetGS"][tracker_name]["COMBINED_SEQ"]["person"]["HOTA"]
