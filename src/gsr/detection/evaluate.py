"""IoU-based greedy matching between ground-truth and predicted boxes, for recall/precision."""
import numpy as np


def _iou_matrix(boxes_a, boxes_b):
    a = np.array(boxes_a, dtype=float)
    b = np.array(boxes_b, dtype=float)
    inter_x1 = np.maximum(a[:, 0:1], b[:, 0])
    inter_y1 = np.maximum(a[:, 1:2], b[:, 1])
    inter_x2 = np.minimum(a[:, 2:3], b[:, 2])
    inter_y2 = np.minimum(a[:, 3:4], b[:, 3])
    inter_area = np.clip(inter_x2 - inter_x1, 0, None) * np.clip(inter_y2 - inter_y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter_area
    return inter_area / np.where(union == 0, 1, union)


def match_recall_precision(gt_boxes, pred_boxes, iou_threshold=0.5):
    """gt_boxes/pred_boxes: lists of (x1, y1, x2, y2). Greedy one-to-one IoU matching."""
    if not gt_boxes and not pred_boxes:
        return 1.0, 1.0
    if not gt_boxes:
        return 1.0, 0.0
    if not pred_boxes:
        return 0.0, 1.0

    ious = _iou_matrix(gt_boxes, pred_boxes)
    pairs = sorted(
        ((ious[i, j], i, j) for i in range(len(gt_boxes)) for j in range(len(pred_boxes))),
        reverse=True,
    )
    matched_gt, matched_pred = set(), set()
    for iou, i, j in pairs:
        if iou < iou_threshold:
            break
        if i in matched_gt or j in matched_pred:
            continue
        matched_gt.add(i)
        matched_pred.add(j)

    return len(matched_gt) / len(gt_boxes), len(matched_pred) / len(pred_boxes)
