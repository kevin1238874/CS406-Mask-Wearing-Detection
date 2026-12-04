"""Deterministic operating-point metrics and diagnostics for mask detection."""

from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from decimal import Decimal
from fractions import Fraction

import numpy as np

from .data import crowd_bin, size_bin

CLASSES = ("with_mask", "without_mask")
RAW_LABELS = (*CLASSES, "mask_weared_incorrect")
SIZE_BINS = {"tiny": 0.001, "small": 0.005, "medium_large": None}
CROWD_BINS = {"1-5": 5, "6-20": 20, ">20": None}
MATCH_IOU = 0.50
LOW_IOU = 0.10
RAW_CONF = 0.01
NMS_IOU = 0.50
IMGSZ = 640
MAX_DET = 300


def predict_image(model, source, conf: float, nms_iou: float = NMS_IOU,
                  imgsz: int = IMGSZ, max_det: int = MAX_DET):
    """Use identical single-image preprocessing and NMS for all inference."""
    return model.predict(
        source=source, device="cpu", conf=conf, iou=nms_iou, imgsz=imgsz,
        max_det=max_det, verbose=False, save=False,
    )[0]


def prediction_boxes(result) -> list[dict]:
    return [
        {"xyxy": xyxy, "conf": conf, "class_id": int(class_id)}
        for xyxy, conf, class_id in zip(
            result.boxes.xyxy.cpu().tolist(),
            result.boxes.conf.cpu().tolist(),
            result.boxes.cls.cpu().tolist(),
        )
    ]


def _class(box: dict) -> str:
    value = box["class_id"]
    if value in CLASSES:
        return value
    if value in (0, 1):
        return CLASSES[int(value)]
    raise ValueError(f"Unsupported class_id: {value!r}")


def _iou_matrix(gt_boxes: Sequence[dict], pred_boxes: Sequence[dict]) -> np.ndarray:
    gt = np.asarray([box["xyxy"] for box in gt_boxes], dtype=float).reshape(-1, 4)
    pred = np.asarray([box["xyxy"] for box in pred_boxes], dtype=float).reshape(-1, 4)
    intersection = (
        np.minimum(gt[:, None, 2:], pred[None, :, 2:])
        - np.maximum(gt[:, None, :2], pred[None, :, :2])
    ).clip(min=0).prod(axis=2)
    gt_area = (gt[:, 2:] - gt[:, :2]).clip(min=0).prod(axis=1)
    pred_area = (pred[:, 2:] - pred[:, :2]).clip(min=0).prod(axis=1)
    union = gt_area[:, None] + pred_area[None, :] - intersection
    return np.divide(intersection, union, out=np.zeros_like(union), where=union > 0)


def match_image_detections(
    gt_boxes: Sequence[dict],
    pred_boxes: Sequence[dict],
    match_iou: float = MATCH_IOU,
    low_iou: float = LOW_IOU,
    *,
    conf_opt: float | None = None,
    raw_predictions: Sequence[dict] | None = None,
) -> list[dict]:
    """Match box dicts with pixel xyxy and class_id (0/1 or class name).

    Predictions carry conf, and GT may carry raw_label. With conf_opt set,
    predictions below it are excluded from matching; raw_predictions can
    supply a separate candidate pool for FN hints. Indices refer to the input
    lists, even when filtering. An FN hint never consumes a prediction.
    """
    if not 0 <= low_iou <= match_iou <= 1:
        raise ValueError("Expected 0 <= low_iou <= match_iou <= 1")

    kept = [j for j, pred in enumerate(pred_boxes)
            if conf_opt is None or pred["conf"] >= conf_opt]
    predictions = [pred_boxes[j] for j in kept]
    overlaps = _iou_matrix(gt_boxes, predictions)
    gt_classes = [_class(box) for box in gt_boxes]
    pred_classes = [_class(box) for box in predictions]
    same = np.equal.outer(np.asarray(gt_classes, dtype=str), np.asarray(pred_classes, dtype=str))
    confidences = [float(box["conf"]) for box in predictions]
    unmatched_gt = set(range(len(gt_boxes)))
    unmatched_pred = set(range(len(predictions)))
    events = []

    def event(kind: str, i: int | None, j: int | None, iou: float | None) -> dict:
        gt = gt_boxes[i] if i is not None else None
        pred = predictions[j] if j is not None else None
        gt_class = gt_classes[i] if i is not None else None
        pred_class = pred_classes[j] if j is not None else None
        return {
            "type": kind,
            "gt_index": i, "pred_index": kept[j] if j is not None else None,
            "gt_xyxy": list(gt["xyxy"]) if gt is not None else None,
            "pred_xyxy": list(pred["xyxy"]) if pred is not None else None,
            "gt_class": gt_class, "pred_class": pred_class,
            "raw_label": gt.get("raw_label", gt_class) if gt is not None else None,
            "same_class": gt_class == pred_class if gt is not None and pred is not None else None,
            "conf": confidences[j] if j is not None else None, "iou": iou,
            "subthreshold_candidate_conf": None,
        }

    high_overlap = overlaps >= match_iou
    passes = (
        ("TP", high_overlap & same),
        ("CLASS_CONFUSION", high_overlap & ~same),
        ("LOCALIZATION_ERROR", (overlaps >= low_iou) & ~high_overlap),
    )
    for kind, eligible in passes:
        pairs = ((i, j) for i, j in zip(*np.nonzero(eligible))
                 if i in unmatched_gt and j in unmatched_pred)
        for i, j in sorted(pairs, key=lambda pair: (
            -overlaps[pair], -confidences[pair[1]], pair[0], pair[1]
        )):
            if i in unmatched_gt and j in unmatched_pred:
                events.append(event(kind, int(i), int(j), float(overlaps[i, j])))
                unmatched_gt.remove(i)
                unmatched_pred.remove(j)

    misses = sorted(unmatched_gt)
    raw = pred_boxes if raw_predictions is None else raw_predictions
    candidates = [pred for pred in raw if conf_opt is not None and 0.05 <= pred["conf"] < conf_opt]
    candidate_ious = _iou_matrix([gt_boxes[i] for i in misses], candidates)
    for row, i in enumerate(misses):
        miss = event("FALSE_NEGATIVE", i, None, None)
        possible = np.flatnonzero(candidate_ious[row] >= 0.40)
        if possible.size:
            k = max(possible, key=lambda index: (
                candidates[index]["conf"], candidate_ious[row, index], -index,
            ))
            candidate = candidates[k]
            miss.update(
                subthreshold_candidate_conf=float(candidate["conf"]),
                subthreshold_candidate_xyxy=list(candidate["xyxy"]),
                subthreshold_candidate_class=_class(candidate),
                subthreshold_candidate_iou=float(candidate_ious[row, k]),
            )
        events.append(miss)

    for j in sorted(unmatched_pred):
        max_iou = float(overlaps[:, j].max(initial=0))
        extra = event("FALSE_POSITIVE", None, j, max_iou)
        extra.update(max_iou_any_gt=max_iou, duplicate_near_gt=max_iou >= 0.30)
        if max_iou > 0:
            nearest = int(overlaps[:, j].argmax())
            extra.update(
                nearest_gt_xyxy=list(gt_boxes[nearest]["xyxy"]),
                nearest_gt_raw_label=gt_boxes[nearest].get("raw_label", gt_classes[nearest]),
            )
        events.append(extra)
    return events


def _confusion_matrix(events: Iterable[dict]) -> list[list[int]]:
    # Rows are ground truth, columns are predictions, index 2 is background.
    index = {name: i for i, name in enumerate((*CLASSES, None))}
    matrix = [[0] * 3 for _ in range(3)]
    for event in events:
        i = index[event["gt_class"]]
        j = index[event["pred_class"]]
        if event["type"] == "LOCALIZATION_ERROR":
            matrix[i][2] += 1
            matrix[2][j] += 1
        else:
            matrix[i][j] += 1
    return matrix


def _counts(matrix: list[list[int]], i: int) -> tuple[int, int, int]:
    tp = matrix[i][i]
    fp = sum(row[i] for row in matrix) - tp
    fn = sum(matrix[i]) - tp
    return tp, fp, fn


def _ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def operating_metrics(events: Iterable[dict]) -> dict:
    """Count class confusions and localization errors as both an FP and an FN."""
    matrix = _confusion_matrix(events)
    per_class = {}
    totals = Counter()
    for i, name in enumerate(CLASSES):
        tp, fp, fn = _counts(matrix, i)
        counts = {"TP": tp, "FP": fp, "FN": fn}
        totals.update(counts)
        per_class[name] = {
            **counts, "precision": _ratio(tp, tp + fp), "recall": _ratio(tp, tp + fn),
            "f1": _ratio(2 * tp, 2 * tp + fp + fn),
        }
    return {
        **totals,
        "per_class": per_class,
        "macro_f1": sum(metrics["f1"] for metrics in per_class.values()) / len(CLASSES),
        "confusion_matrix": {"labels": [*CLASSES, "background"], "counts": matrix},
    }


def _events_at_threshold(records: Iterable[dict], conf: float) -> Iterable[dict]:
    for record in records:
        yield from match_image_detections(
            record["gt_boxes"], record["pred_boxes"], conf_opt=conf,
        )


def select_operating_threshold(val_records: Iterable[dict], candidate_confs: Iterable[float]) -> float:
    """Return the confidence maximizing validation macro-F1 at 0.50 IoU.

    Records carry gt_boxes and raw pred_boxes. Resolve ties by bare/improper
    recall and distance to 0.35, with lower confidence as the final tie-break.
    """
    records = list(val_records)
    candidates = sorted(set(float(conf) for conf in candidate_confs))
    if not candidates or any(not RAW_CONF <= conf <= 1 for conf in candidates):
        raise ValueError("Provide candidate confidences between 0.01 and 1")

    def score(conf: float) -> tuple:
        matrix = _confusion_matrix(_events_at_threshold(records, conf))
        masked, unmasked = (_counts(matrix, i) for i in range(len(CLASSES)))
        f1_sum = sum(Fraction(2 * tp, 2 * tp + fp + fn or 1)
                     for tp, fp, fn in (masked, unmasked))
        tp, _, fn = unmasked
        return f1_sum, Fraction(tp, tp + fn or 1), -abs(Decimal(str(conf)) - Decimal("0.35")), -conf

    return max(candidates, key=score)


def diagnose_split(records: Iterable[dict], conf_opt: float) -> dict[str, list[dict]]:
    """Attach image and object metadata to all diagnostic events."""
    by_image = {}
    for record in records:
        crowd_count = len(record["gt_boxes"])
        width, height = record["width"], record["height"]
        events = []
        for event in match_image_detections(
            record["gt_boxes"], record["pred_boxes"], conf_opt=conf_opt,
        ):
            x1, y1, x2, y2 = event["gt_xyxy"] or event["pred_xyxy"]
            box_w, box_h = x2 - x1, y2 - y1
            rel_area = box_w * box_h / (width * height)
            events.append({
                **event, "image_id": record["image_id"], "image_path": record["image_path"],
                "image_width": width, "image_height": height,
                "box_w_px": box_w, "box_h_px": box_h, "rel_area": rel_area,
                "size_bin": size_bin(rel_area, SIZE_BINS), "crowd_count": crowd_count,
                "crowd_bin": crowd_bin(crowd_count, CROWD_BINS),
            })
        by_image[record["image_id"]] = events
    return by_image


def summarize_split(events_by_image: dict[str, list[dict]]) -> dict:
    events = [event for image_events in events_by_image.values() for event in image_events]
    return {
        "image_count": len(events_by_image),
        "box_count": sum(event["gt_index"] is not None for event in events),
        **operating_metrics(events),
    }


def summarize_subgroups(events_by_image: dict[str, list[dict]]) -> dict:
    """Summarize annotated faces; detection recall includes class confusions."""
    gt_events = [event for events in events_by_image.values() for event in events
                 if event["gt_index"] is not None]
    improper_images = {event["image_id"] for event in gt_events
                       if event["raw_label"] == "mask_weared_incorrect"}

    def by_group(key: str, groups: Iterable[str]) -> dict:
        bins = defaultdict(Counter)
        for event in gt_events:
            bins[event[key]][event["type"]] += 1
        summary = {}
        for group in groups:
            counts = {kind: bins[group][kind] for kind in (
                "TP", "CLASS_CONFUSION", "LOCALIZATION_ERROR", "FALSE_NEGATIVE",
            )}
            count = sum(counts.values())
            tp, confusion = counts["TP"], counts["CLASS_CONFUSION"]
            summary[group] = {
                "count": count, **counts,
                "detection_recall": _ratio(tp + confusion, count),
                "class_correct_recall": _ratio(tp, count),
                "class_confusion_rate": _ratio(confusion, count),
            }
        return summary

    return {
        "by_raw_label": by_group("raw_label", RAW_LABELS),
        "by_size_bin": by_group("size_bin", SIZE_BINS),
        "by_crowd_bin": by_group("crowd_bin", CROWD_BINS),
        "strict_clean_two_class": {
            "images_excluded": len(improper_images),
            **summarize_split({image_id: events for image_id, events in events_by_image.items()
                               if image_id not in improper_images}),
        },
    }
