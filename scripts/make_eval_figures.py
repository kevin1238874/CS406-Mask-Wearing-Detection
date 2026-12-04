"""Render five evaluation figures at 300 DPI for the report."""

import math
import textwrap
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
import numpy as np
from PIL import Image, ImageOps

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import PercentFormatter

from evaluate import EXPORT, MANIFESTS, ROOT, best_epoch, read_json, read_training_history
from maskdet.data import publish_outputs
from maskdet.eval import CLASSES, CROWD_BINS, SIZE_BINS

FIGURES = ROOT / "report/figures"
INK = "#192d3c"
GRID = "#d8e2e8"
TEAL = "#27836b"
BLUE = "#437894"
ROSE = "#b94155"
GOLD = "#c5833c"
PRED_COLORS = ("#43e49d", "#ff6475")
GT_COLOR = "#ffce65"
LABELS = {"with_mask": "With mask", "without_mask": "Without mask", "background": "Background"}
EXTERNAL_LABELS = {
    "proper_mask": "Properly worn mask", "bare_face": "Bare faces",
    "masked_crowd": "Masked crowd", "improper_mask": "Improperly worn mask",
    "occluded_or_profile": "Occluded or profile face", "hard_negative": "No faces",
}
EXTERNAL_PANEL_IDS = {"masked_crowd": "masked_commuters"}
STYLE = {
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
    "axes.labelcolor": INK, "axes.titlecolor": INK, "axes.titlesize": 11,
    "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False,
    "axes.spines.right": False, "axes.edgecolor": GRID, "axes.axisbelow": True,
}


def save(fig, path: Path) -> None:
    options = {}
    if path.suffix == ".jpg":
        options["pil_kwargs"] = {"quality": 98, "subsampling": 0, "optimize": True, "progressive": True}
    fig.savefig(path, dpi=300, facecolor="white", **options)
    plt.close(fig)


def training_curves(history: list[dict], epoch: int, path: Path) -> None:
    fig, (loss, validation) = plt.subplots(1, 2, figsize=(11.7, 4.1), layout="constrained")
    fig.suptitle("YOLO11s training and validation", fontsize=16, fontweight="bold")
    epochs = [row["epoch"] for row in history]
    for axis, title, series in (
        (loss, "A   Training losses", (
            ("train/box_loss", "Box", BLUE), ("train/cls_loss", "Classification", ROSE),
            ("train/dfl_loss", "Distribution focal", TEAL),
        )),
        (validation, "B   Validation metrics", (
            ("metrics/precision(B)", "Precision", BLUE), ("metrics/recall(B)", "Recall", GOLD),
            ("metrics/mAP50(B)", "mAP@0.5", TEAL), ("metrics/mAP50-95(B)", "mAP@0.5:0.95", ROSE),
        )),
    ):
        for key, label, color in series:
            axis.plot(epochs, [row[key] for row in history], color=color, lw=1.6, label=label)
        axis.axvline(epoch, color=INK, linestyle="--", lw=1, label=f"Best epoch ({epoch})")
        axis.set_title(title, loc="left", fontweight="bold")
        axis.set_xlabel("Epoch")
        axis.grid(axis="y", color=GRID, lw=0.7)
        axis.legend(loc="best", frameon=True, edgecolor="white", framealpha=0.9, fontsize=8)
    loss.set_ylabel("Loss")
    validation.set_ylim(0, 1.02)
    validation.yaxis.set_major_formatter(PercentFormatter(1))
    save(fig, path)


def subgroup_figure(summary: dict, path: Path) -> None:
    test = summary["operating_point"]["test"]
    subgroups = summary["test_subgroups"]
    fig = plt.figure(figsize=(13.8, 5.15), layout="constrained")
    fig.suptitle(f"Test performance at confidence {summary['conf_opt']:g} and IoU 0.50",
                 fontsize=16, fontweight="bold")
    outer = fig.add_gridspec(1, 3, width_ratios=(1.08, 1.2, 1.1))
    at_point = outer[0].subgridspec(2, 1, height_ratios=(4, 1.25))
    matrix_ax = fig.add_subplot(at_point[0])
    table_ax = fig.add_subplot(at_point[1])
    raw_ax = fig.add_subplot(outer[1])
    bins_ax = fig.add_subplot(outer[2])

    confusion = test["confusion_matrix"]
    matrix = np.asarray(confusion["counts"])
    matrix_ax.imshow(matrix, cmap="Blues", vmin=0, vmax=max(1, matrix.max()))
    matrix_ax.set_anchor("N")
    tick_labels = [LABELS[name].replace(" ", "\n") for name in confusion["labels"]]
    matrix_ax.set_xticks(range(3), tick_labels, fontsize=9)
    matrix_ax.set_yticks(range(3), tick_labels, fontsize=9)
    matrix_ax.set(xlabel="Predicted class", ylabel="Ground-truth class")
    matrix_ax.set_title("A   Operating point", loc="left", fontweight="bold")
    for i, j in np.ndindex(matrix.shape):
        color = "white" if matrix[i, j] > 0.55 * matrix.max() else INK
        matrix_ax.text(j, i, str(matrix[i, j]), ha="center", va="center", color=color, fontsize=11)
    table_ax.axis("off")
    cell_text = [[LABELS[name], *(f"{test['per_class'][name][key]:.1%}"
                                 for key in ("precision", "recall", "f1"))] for name in CLASSES]
    table = table_ax.table(cellText=cell_text, colLabels=["Class", "Precision", "Recall", "F1"],
                           cellLoc="center", colWidths=[0.36, 0.24, 0.20, 0.20], bbox=[0, 0, 1, 1])
    table.auto_set_font_size(False)
    table.set_fontsize(8.3)
    for (row, _), cell in table.get_celld().items():
        cell.set(edgecolor="white", facecolor="#e9f1f5" if row == 0 else "#f6fafb")

    raw = subgroups["by_raw_label"]
    raw_names = (*CLASSES, "mask_weared_incorrect")
    labels = ("With mask", "Bare face", "Improper wear")
    positions = np.arange(len(raw_names))
    correct = [raw[name]["class_correct_recall"] for name in raw_names]
    confused = [raw[name]["class_confusion_rate"] for name in raw_names]
    raw_ax.barh(positions, correct, color=TEAL, height=0.42, label="Class-correct recall")
    raw_ax.barh(positions, confused, left=correct, color=GOLD, height=0.42, label="Class-confusion rate")
    for y, (total, group) in enumerate(zip(np.add(correct, confused), raw_names)):
        raw_ax.text(total + 0.023, y, f"{total:.1%}", ha="left", va="center", fontsize=9)
        if confused[y] >= 0.085:
            raw_ax.text(correct[y] + confused[y] / 2, y, f"{confused[y]:.0%}",
                        ha="center", va="center", fontsize=8, color="white", fontweight="bold")
    raw_ax.set_yticks(positions, [f"{label}\n(n={raw[key]['count']})"
                                 for label, key in zip(labels, raw_names)], fontsize=9)
    raw_ax.set(xlim=(0, 1.18), ylim=(2.65, -1.05), xlabel="Detection recall (both segments)")
    raw_ax.set_title("B   Recall by annotation label", loc="left", fontweight="bold")
    raw_ax.legend(loc="upper left", bbox_to_anchor=(0, 0.99), frameon=False, fontsize=8)

    bins = [*map(subgroups["by_size_bin"].get, SIZE_BINS), *map(subgroups["by_crowd_bin"].get, CROWD_BINS)]
    bins_labels = ("<0.1%", "0.1–0.5%", "≥0.5%", "1–5 faces", "6–20 faces", ">20 faces")
    y = np.array([0, 1, 2, 3.5, 4.5, 5.5])
    for metric, label, marker, color, offset in (
        ("detection_recall", "Detection recall", "o", BLUE, -0.13),
        ("class_correct_recall", "Class-correct recall", "D", TEAL, 0.13),
    ):
        bins_ax.scatter([item[metric] for item in bins], y + offset, s=32, marker=marker,
                        color=color, label=label, zorder=3)
    bins_ax.axhline(2.75, color=GRID, lw=1)
    bins_ax.set_yticks(y, [f"{label}  (n={item['count']})" for label, item in zip(bins_labels, bins)],
                       fontsize=9)
    bins_ax.set(xlim=(0, 1.06), ylim=(6.0, -1.6), xlabel="Recall")
    bins_ax.set_title("C   Recall by face area and crowd size", loc="left", fontweight="bold")
    bins_ax.legend(loc="upper left", bbox_to_anchor=(0, 0.99), frameon=False, fontsize=8)
    for ax in (raw_ax, bins_ax):
        ax.set_xticks(np.arange(0, 1.01, 0.25))
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(axis="x", color=GRID, lw=0.7)
        ax.tick_params(length=0, pad=5)
        ax.spines["left"].set_visible(False)
    save(fig, path)


def open_image(record: dict) -> Image.Image:
    with Image.open(ROOT / record["image_path"]) as source:
        return ImageOps.exif_transpose(source).convert("RGB")


def display_image(ax, image: Image.Image, origin: tuple[int, int] = (0, 0)) -> None:
    x, y = origin
    ax.imshow(image, extent=(x, x + image.width, y + image.height, y), interpolation="nearest")
    ax.set_axis_off()


def draw_box(ax, xyxy, color: str, *, linestyle: str = "-", linewidth: float = 1.25,
             label: str | None = None) -> None:
    x1, y1, x2, y2 = xyxy
    ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=color,
                           lw=linewidth, ls=linestyle))
    if label:
        bottom, top = ax.get_ylim()
        near_top = y1 - top < 0.06 * (bottom - top)
        ax.annotate(label, (x1, y1), xytext=(0, -2 if near_top else 2), textcoords="offset points",
                    fontsize=6.4, color="white", clip_on=True, va="top" if near_top else "bottom",
                    bbox={"facecolor": INK, "edgecolor": "none", "alpha": 0.85, "pad": 1.2})


def choose_test_examples(records: list[dict]) -> list[tuple[str, dict]]:
    def area(record):
        return max(((x2 - x1) * (y2 - y1) / (record["width"] * record["height"])
                    for x1, y1, x2, y2 in (box["xyxy"] for box in record["gt_boxes"])), default=0)

    def count(record):
        return len(record["gt_boxes"])

    def labels(record):
        return {box["raw_label"] for box in record["gt_boxes"]}

    rules = (
        ("Masked close-up", lambda r: labels(r) == {"with_mask"} and count(r) <= 2, area),
        ("Bare faces", lambda r: labels(r) == {"without_mask"}, area),
        ("Mixed group", lambda r: set(CLASSES) <= labels(r) and 2 <= count(r) <= 10, area),
        ("Dense crowd", lambda r: count(r) > 20, count),
        ("Improper mask wear", lambda r: "mask_weared_incorrect" in labels(r), area),
        ("Medium crowd", lambda r: 6 <= count(r) <= 20, count),
    )
    remaining = list(records)
    selected = []
    for title, qualifies, score in rules:
        if not remaining:
            break
        pool = [record for record in remaining if qualifies(record)]
        record = max(pool or remaining, key=score)
        selected.append((title if pool else "Test scene", record))
        remaining.remove(record)
    return selected


def prediction_grid(examples: list[tuple[str, dict]], heading: str, path: Path,
                    *, external: bool = False) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.6 if external else 7), layout="constrained")
    footer = "Green boxes = with mask  ·  Red boxes = without mask"
    if external:
        footer += "  ·  Compliance is the share of detections classified as with mask"
    fig.suptitle(heading, fontsize=16, fontweight="bold")
    fig.supxlabel(footer, fontsize=9)
    for ax in axes.flat:
        ax.set_axis_off()
    for ax, (title, record) in zip(axes.flat, examples):
        display_image(ax, open_image(record))
        predictions = record["pred_boxes"]
        for box in predictions:
            class_id = box["class_id"]
            draw_box(ax, box["xyxy"], PRED_COLORS[class_id],
                     label=f"{box['conf']:.2f}" if len(predictions) <= 12 else None)
        counts = [sum(box["class_id"] == i for box in predictions) for i in range(len(CLASSES))]
        sequence = f"{counts[0]} with mask  ·  {counts[1]} without mask"
        if external:
            rate = record["compliance_rate"]
            sequence += f"  ·  {rate:.0%} compliance" if rate is not None else "  ·  Compliance n/a"
            credit = f"{record['attribution']} / Wikimedia Commons / {record['license']}"
        else:
            annotated = len(record["gt_boxes"])
            faces = "face" if annotated == 1 else "faces"
            credit = f"{record['image_id']}  ·  {annotated} annotated {faces}"
        title_artist = ax.set_title(title, loc="left", fontweight="bold", pad=7)
        title_artist.set_fontsize(11)
        ax.text(0.5, -0.028, sequence, ha="center", va="top", transform=ax.transAxes, fontsize=9)
        ax.text(0.5, -0.105, "\n".join(textwrap.wrap(credit, width=58)),
                ha="center", va="top", transform=ax.transAxes, fontsize=7.2, color="#40586a")
    save(fig, path)


def crop_bounds(image: Image.Image, boxes: list[list[float]], padding: float = 0.6) -> tuple[int, ...]:
    x1 = min(box[0] for box in boxes)
    y1 = min(box[1] for box in boxes)
    x2 = max(box[2] for box in boxes)
    y2 = max(box[3] for box in boxes)
    pad = max(7, padding * max(x2 - x1, y2 - y1))
    width = x2 - x1 + 2 * pad
    height = y2 - y1 + 2 * pad
    minimum = max(36, max(width, height) * 2 / 3)
    width = min(image.width, math.ceil(max(width, minimum)))
    height = min(image.height, math.ceil(max(height, minimum)))
    left = max(0, min(image.width - width, math.floor((x1 + x2 - width) / 2)))
    top = max(0, min(image.height - height, math.floor((y1 + y2 - height) / 2)))
    return left, top, left + width, top + height


def face_evidence(events: list[dict]) -> dict[tuple, set[str]]:
    """Use face cascades as ranking cues for gallery review."""
    try:
        import cv2
    except ImportError:
        return {}
    if not hasattr(cv2, "CascadeClassifier"):
        return {}
    cascade_dir = Path(cv2.data.haarcascades)
    frontal = cv2.CascadeClassifier(str(cascade_dir / "haarcascade_frontalface_default.xml"))
    profile = cv2.CascadeClassifier(str(cascade_dir / "haarcascade_profileface.xml"))
    if frontal.empty() or profile.empty():
        return {}
    evidence = {}
    scenes = {}
    for event in events:
        box = event["gt_xyxy"] or event["pred_xyxy"]
        w, h = event["box_w_px"], event["box_h_px"]
        if min(w, h) < 12:
            continue
        image_id = event["image_id"]
        if image_id not in scenes:
            scenes[image_id] = open_image(event)
        image = scenes[image_id]
        left, top, right, bottom = crop_bounds(image, [box], padding=0.32)
        gray = np.asarray(image.crop((left, top, right, bottom)).convert("L"))
        scale = min(3, 180 / max(gray.shape))
        gray = cv2.resize(gray, None, fx=scale, fy=scale)
        min_size = (max(12, int(w * scale * 0.44)), max(12, int(h * scale * 0.44)))
        cues = set()
        for name, detector, sample, flipped in (
            ("frontal", frontal, gray, False), ("profile", profile, gray, False),
            ("profile", profile, cv2.flip(gray, 1), True),
        ):
            for x, y, dw, dh in detector.detectMultiScale(
                sample, scaleFactor=1.1, minNeighbors=3, minSize=min_size,
            ):
                center_x = x + dw / 2
                if flipped:
                    center_x = sample.shape[1] - center_x
                center_x = left + center_x / scale
                center_y = top + (y + dh / 2) / scale
                if box[0] <= center_x <= box[2] and box[1] <= center_y <= box[3]:
                    cues.add(name)
        evidence[(event["image_id"], event["gt_index"], event["pred_index"])] = cues
    return evidence


def annotation_overlap(event: dict, gt_boxes: list[dict]) -> float:
    x1, y1, x2, y2 = event["gt_xyxy"]
    other_boxes = (box["xyxy"] for i, box in enumerate(gt_boxes) if i != event["gt_index"])
    intersections = [max(0, min(x2, c) - max(x1, a)) * max(0, min(y2, d) - max(y1, b))
                     for a, b, c, d in other_boxes]
    return max(intersections, default=0) / max(1, (x2 - x1) * (y2 - y1))


def face_context(event: dict, gt_boxes: list[dict]) -> float:
    """Rank unpaired predictions by proximity and scale relative to annotated faces."""
    x1, y1, x2, y2 = event["pred_xyxy"]
    scale = math.sqrt(max(1, event["box_w_px"] * event["box_h_px"]))
    scores = []
    for box in gt_boxes:
        a, b, c, d = box["xyxy"]
        gt_scale = math.sqrt(max(1, (c - a) * (d - b)))
        distance = math.hypot(x1 + x2 - a - c, y1 + y2 - b - d) / 2
        scores.append(min(scale, gt_scale) / max(scale, gt_scale) / (1 + distance / gt_scale))
    return max(scores, default=0.0)


def interior_prediction(event: dict) -> bool:
    x1, y1, x2, y2 = event["pred_xyxy"]
    return (min(event["box_w_px"], event["box_h_px"]) >= 10
            and min(x1, y1, event["image_width"] - x2, event["image_height"] - y2) >= 1)


def choose_failures(events: list[dict], test_images: list[dict]) -> list[tuple[str, dict]]:
    selected = []
    used = set()
    images = set()
    annotations = {record["image_id"]: record["gt_boxes"] for record in test_images}

    def identity(event):
        return event["image_id"], event["gt_index"], event["pred_index"]

    def pick(title, pool, score):
        if available := [event for event in pool if identity(event) not in used]:
            event = max(available, key=lambda e: (e["image_id"] not in images, score(e)))
            selected.append((title, event))
            used.add(identity(event))
            images.add(event["image_id"])
            return True
        return False

    misses = [e for e in events if e["type"] == "FALSE_NEGATIVE"]
    confusions = [e for e in events if e["type"] == "CLASS_CONFUSION"]
    drift = [e for e in events if e["type"] == "LOCALIZATION_ERROR"]
    false_positives = [e for e in events if e["type"] == "FALSE_POSITIVE" and interior_prediction(e)]
    extras = [e for e in false_positives if e["max_iou_any_gt"] < 0.10]
    visually_reviewable = [e for e in misses + confusions if e["size_bin"] != "tiny"
                           and e["raw_label"] != "mask_weared_incorrect"
                           and e.get("subthreshold_candidate_xyxy") is None]
    evidence = face_evidence(visually_reviewable + extras)

    pick("Tiny face missed in a crowd",
         [e for e in misses if e["size_bin"] == "tiny" and e["crowd_count"] >= 6],
         lambda e: (e["crowd_count"], e["box_w_px"] * e["box_h_px"]))
    pick("Improper mask classified as with_mask",
         [e for e in confusions if e["raw_label"] == "mask_weared_incorrect"
          and e["pred_class"] == "with_mask"], lambda e: (e["iou"], e["conf"]))
    overlap = {identity(e): annotation_overlap(e, annotations[e["image_id"]])
               for e in visually_reviewable}
    if not pick("Possible profile-related error",
                [e for e in visually_reviewable if evidence.get(identity(e)) == {"profile"}],
                lambda e: (e["rel_area"], e["type"] == "FALSE_NEGATIVE")):
        pick("Possible profile or occlusion in a crowd",
             [e for e in visually_reviewable if overlap[identity(e)] >= 0.1],
             lambda e: (overlap[identity(e)], e["rel_area"]))

    pick("Face detected below the confidence threshold",
         [e for e in misses if e.get("subthreshold_candidate_xyxy") is not None],
         lambda e: (e["subthreshold_candidate_class"] == e["gt_class"],
                    e["subthreshold_candidate_iou"] >= 0.50, e["box_w_px"] * e["box_h_px"]))

    context = {identity(e): face_context(e, annotations[e["image_id"]]) for e in extras}
    pick("Possible unlabeled face",
         [e for e in extras if evidence.get(identity(e)) or context[identity(e)] >= 0.15],
         lambda e: (e["max_iou_any_gt"] == 0, e["conf"], context[identity(e)]))

    pick("Localization drift", drift,
         lambda e: (e["size_bin"] == "medium_large" and e["iou"] <= 0.45,
                    e["same_class"], e["iou"] <= 0.45, e["rel_area"], -e["iou"]))
    fallbacks = (
        ("Overlapping extra prediction", [e for e in false_positives if e.get("duplicate_near_gt")],
         lambda e: (e["max_iou_any_gt"], e["conf"])),
        ("Annotated face missed", misses, lambda e: e["rel_area"]),
        ("Class confusion", confusions, lambda e: e["iou"]),
        ("Unmatched prediction", extras, lambda e: e["conf"]),
        ("Localization error", drift, lambda e: e["conf"]),
    )
    for title, pool, score in fallbacks:
        if len(selected) >= 6:
            break
        pick(title, pool, score)
    return selected


def format_iou(iou: float) -> str:
    label = f"{iou:.2f}"
    if iou < 0.50 and label == "0.50":
        label = f"{iou:.3f}"
        return "<0.500" if label == "0.500" else label
    return label


def failure_gallery(events: list[dict], test_images: list[dict], path: Path) -> None:
    examples = choose_failures(events, test_images)
    rows = max(1, math.ceil(len(examples) / 2))
    fig = plt.figure(figsize=(13.3, 3.1 * rows + 1), layout="constrained")
    fig.suptitle("Detection failure cases on the held-out test split", fontsize=16, fontweight="bold")
    legend = ["Dashed gold = ground truth", "Solid green/red = prediction"]
    if any(event.get("subthreshold_candidate_xyxy") is not None for _, event in examples):
        legend.append("Dotted = below threshold")
    fig.supxlabel("  ·  ".join(legend), fontsize=9)
    if not examples:
        fig.text(0.5, 0.5, "No diagnostic failures at the selected operating point.", ha="center")
    for (title, event), card in zip(examples, fig.subfigures(rows, 2, squeeze=False).flat):
        scene_ax, crop_ax = card.subplots(1, 2, gridspec_kw={"width_ratios": [1.15, 1]})
        card.suptitle(title, fontsize=11.5, fontweight="bold")
        scene = open_image(event)
        matched_gt = event["gt_xyxy"]
        gt = event.get("nearest_gt_xyxy") if event.get("duplicate_near_gt") else matched_gt
        pred = event["pred_xyxy"]
        candidate = event.get("subthreshold_candidate_xyxy")
        bounds = crop_bounds(scene, [box for box in (gt, pred, candidate) if box is not None])
        display_image(scene_ax, scene)
        draw_box(scene_ax, bounds, "white", linewidth=2.8)
        draw_box(scene_ax, bounds, "#252c35", linestyle="--", linewidth=1.2)
        scene_ax.set_title(f"Full scene  ·  {event['image_id']}", fontsize=8)
        display_image(crop_ax, scene.crop(bounds), bounds[:2])
        crop_ax.set_title("Crop at locator", fontsize=8)
        pred_text = "Prediction: none at threshold"
        if pred is not None:
            draw_box(crop_ax, pred, PRED_COLORS[CLASSES.index(event["pred_class"])], linewidth=2.1)
            iou_label = "IoU" if matched_gt else "max GT IoU"
            pred_text = (f"Pred: {event['pred_class']}  ·  conf {event['conf']:.2f}"
                         f"  ·  {iou_label} {format_iou(event['iou'])}")
            if matched_gt is None:
                pred_text += f"  ·  {event['box_w_px']:.0f} × {event['box_h_px']:.0f} px"
        if candidate is not None:
            name = event["subthreshold_candidate_class"]
            draw_box(crop_ax, candidate, PRED_COLORS[CLASSES.index(name)], linestyle=":", linewidth=2.1)
            pred_text = (f"Below threshold: {name}  ·  conf {event['subthreshold_candidate_conf']:.2f}"
                         f"  ·  IoU {format_iou(event['subthreshold_candidate_iou'])}")
        gt_text = "GT: no matched annotation"
        if gt is not None:
            draw_box(crop_ax, gt, GT_COLOR, linestyle="--", linewidth=1.2)
            origin = "GT" if matched_gt else "Nearest GT"
            label = event["raw_label"] if matched_gt else event["nearest_gt_raw_label"]
            x1, y1, x2, y2 = gt
            gt_text = f"{origin}: {label}  ({x2 - x1:g} × {y2 - y1:g} px)"
        card.supxlabel(f"{gt_text}\n{pred_text}", fontsize=8.7)
    save(fig, path)


def main() -> None:
    files = [MANIFESTS / name for name in ("evaluation_summary.json", "error_catalog.json", "external_eval.json")]
    csv_path = EXPORT / "results.csv"
    missing = [str(path.relative_to(ROOT)) for path in [*files, csv_path] if not path.is_file()]
    if missing:
        print("Waiting for figure inputs: " + ", ".join(missing))
        return
    summary, errors, external = map(read_json, files)
    if any((data["weight_sha256"], data["conf_opt"]) != (summary["weight_sha256"], summary["conf_opt"])
           for data in (errors, external)) or external["nms_iou"] != summary["nms_iou"]:
        raise SystemExit("Figure inputs came from different checkpoints or operating points. Rerun evaluation.")
    history = read_training_history(csv_path)
    if not history:
        raise SystemExit("Kaggle results.csv has no training epochs.")
    external_examples = []
    for category, label in EXTERNAL_LABELS.items():
        image_id = EXTERNAL_PANEL_IDS.get(category)
        record = next((image for image in external["images"] if image["category"] == category
                       and (image_id is None or image["image_id"] == image_id)), None)
        if record is None:
            raise SystemExit(f"Missing external figure example for {image_id or category}. Rerun external acquisition and inference.")
        external_examples.append((label, record))
    FIGURES.mkdir(parents=True, exist_ok=True)
    names = (
        "fig03_training_curves.png", "fig04_subgroup_and_pr_analysis.png",
        "fig05_test_predictions.png", "fig06_unseen_external_predictions.jpg",
        "fig07_failure_cases_zoom.png",
    )
    with TemporaryDirectory(dir=FIGURES) as directory, plt.rc_context(STYLE):
        staged = Path(directory)
        training_curves(history, summary["best_epoch"] or best_epoch(history), staged / names[0])
        subgroup_figure(summary, staged / names[1])
        prediction_grid(choose_test_examples(summary["test_images"]), "Predictions on held-out test scenes",
                        staged / names[2])
        prediction_grid(external_examples, "Predictions on unseen Wikimedia Commons photographs",
                        staged / names[3], external=True)
        failure_gallery(errors["events"], summary["test_images"], staged / names[4])
        publish_outputs([(staged / name, FIGURES / name) for name in names], [])
    print(f"Wrote {len(names)} figures at 300 DPI to {FIGURES}.")


if __name__ == "__main__":
    main()
