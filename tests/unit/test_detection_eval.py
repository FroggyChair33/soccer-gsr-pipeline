from gsr.detection.evaluate import match_recall_precision


def test_perfect_match_scores_full_recall_and_precision():
    gt = [(0, 0, 10, 10), (20, 20, 30, 30)]
    pred = [(0, 0, 10, 10), (20, 20, 30, 30)]
    recall, precision = match_recall_precision(gt, pred, iou_threshold=0.5)
    assert recall == 1.0
    assert precision == 1.0


def test_missed_detection_lowers_recall_not_precision():
    gt = [(0, 0, 10, 10), (20, 20, 30, 30)]
    pred = [(0, 0, 10, 10)]
    recall, precision = match_recall_precision(gt, pred, iou_threshold=0.5)
    assert recall == 0.5
    assert precision == 1.0


def test_false_positive_lowers_precision_not_recall():
    gt = [(0, 0, 10, 10)]
    pred = [(0, 0, 10, 10), (50, 50, 60, 60)]
    recall, precision = match_recall_precision(gt, pred, iou_threshold=0.5)
    assert recall == 1.0
    assert precision == 0.5


def test_low_overlap_box_does_not_count_as_a_match():
    gt = [(0, 0, 10, 10)]
    pred = [(5, 5, 15, 15)]  # overlaps but below iou_threshold
    recall, precision = match_recall_precision(gt, pred, iou_threshold=0.5)
    assert recall == 0.0
    assert precision == 0.0
