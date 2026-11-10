"""Full-split team-affiliation accuracy: how often a predicted track's team label
matches ground truth, among real IoU-matched detections."""
from gsr.detection.evaluate import _iou_matrix


def _to_box(r):
    return (r.x_img - r.w_img / 2, r.y_img - r.h_img, r.x_img + r.w_img / 2, r.y_img)


def team_accuracy(gt_records, pred_records, iou_threshold: float = 0.5) -> tuple[float, int]:
    """gt_records/pred_records: FrameRecords for one or more sequences. See
    team_accuracy_counts for the matching rules; this just turns its counts into a ratio."""
    n_correct, n_total = team_accuracy_counts(gt_records, pred_records, iou_threshold)
    return (n_correct / n_total if n_total else float("nan")), n_total


def team_accuracy_counts(gt_records, pred_records, iou_threshold: float = 0.5) -> tuple[int, int]:
    """Same matching as team_accuracy, but returns raw (n_correct, n_total) instead of a
    ratio, so counts from many sequences can be summed before dividing once -- letting a
    caller score one sequence at a time instead of holding every sequence's records in
    memory for the whole split just to compute one final accuracy.

    Only ground-truth detections with a team label (player, and goalkeeper per the real
    schema) count -- referees/ball have no team to be right or wrong about. An unmatched
    ground-truth detection counts against accuracy (a missed track is not a correct team
    call)."""
    gt_by_frame: dict[str, list] = {}
    for r in gt_records:
        if r.team is not None:
            gt_by_frame.setdefault(r.frame_id, []).append(r)
    pred_by_frame: dict[str, list] = {}
    for r in pred_records:
        pred_by_frame.setdefault(r.frame_id, []).append(r)

    n_correct, n_total = 0, 0
    for frame_id, gts in gt_by_frame.items():
        preds = pred_by_frame.get(frame_id, [])
        matched_gt = set()
        if preds:
            ious = _iou_matrix([_to_box(r) for r in gts], [_to_box(r) for r in preds])
            pairs = sorted(
                ((ious[i, j], i, j) for i in range(len(gts)) for j in range(len(preds))),
                reverse=True,
            )
            matched_pred = set()
            for iou, i, j in pairs:
                if iou < iou_threshold:
                    break
                if i in matched_gt or j in matched_pred:
                    continue
                matched_gt.add(i)
                matched_pred.add(j)
                n_total += 1
                if preds[j].team == gts[i].team:
                    n_correct += 1
        n_total += len(gts) - len(matched_gt)

    return n_correct, n_total
