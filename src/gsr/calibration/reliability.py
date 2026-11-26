"""Measures which canonical keypoint ids a given checkpoint predicts accurately,
so RELIABLE_KEYPOINT_IDS (predict.py) can be re-derived per checkpoint instead of
carried over stale from whichever checkpoint it was last measured against."""
import math
import statistics


def per_id_pixel_errors(predicted: dict, gt: dict) -> dict:
    """Euclidean pixel distance per keypoint id present in both dicts."""
    return {
        kp_id: math.dist(predicted[kp_id], gt[kp_id])
        for kp_id in predicted.keys() & gt.keys()
    }


def select_reliable_ids(id_errors: dict, max_median_error: float, min_samples: int = 1) -> set:
    """Ids whose median pixel error is under the threshold, measured from at
    least min_samples observations (too few samples is a noisy, untrustworthy
    median, not a genuinely reliable id)."""
    return {
        kp_id for kp_id, errors in id_errors.items()
        if len(errors) >= min_samples and statistics.median(errors) < max_median_error
    }
