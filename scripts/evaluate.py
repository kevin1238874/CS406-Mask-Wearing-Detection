"""Evaluate the exported YOLO11s checkpoint on the frozen val and test splits."""

import csv
import hashlib
import json
import math
import platform
import statistics
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from maskdet.data import publish_outputs, write_json
from maskdet.eval import (
    CLASSES, IMGSZ, LOW_IOU, MATCH_IOU, MAX_DET, NMS_IOU, RAW_CONF,
    diagnose_split, predict_image, prediction_boxes, select_operating_threshold,
    summarize_split, summarize_subgroups,
)

WEIGHTS = ROOT / "weights/best.pt"
EXPORT = ROOT / "outputs/kaggle_output/export"
MANIFESTS = ROOT / "manifests"
DATASET = ROOT / "data/processed/yolo_mask_det/dataset.yaml"
CANDIDATE_CONFS = [step / 40 for step in range(2, 39)]
AP_FIELDS = {
    "precision": "metrics/precision(B)", "recall": "metrics/recall(B)",
    "mAP50": "metrics/mAP50(B)", "mAP50_95": "metrics/mAP50-95(B)",
}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_split(split: str) -> list[dict]:
    image_ids = read_json(MANIFESTS / "splits.json")["splits"][split]
    records = {}
    for image_id in image_ids:
        path = DATASET.parent / "images" / split / f"{image_id}.png"
        with Image.open(path) as image:
            width, height = image.size
        records[image_id] = {
            "image_id": image_id, "image_path": path.relative_to(ROOT).as_posix(),
            "width": width, "height": height, "gt_boxes": [],
        }
    with (MANIFESTS / "objects_manifest.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["split"] != split:
                continue
            records[row["image_id"]]["gt_boxes"].append({
                "xyxy": [float(row[key]) for key in ("xmin", "ymin", "xmax", "ymax")],
                "class_id": int(row["target_class_id"]), "raw_label": row["raw_label"],
            })
    return list(records.values())


def collect_predictions(model, records: list[dict]) -> None:
    for record in records:
        result = predict_image(model, str(ROOT / record["image_path"]), RAW_CONF)
        record["pred_boxes"] = prediction_boxes(result)


def benchmark_cpu(model, records: list[dict], conf: float) -> dict:
    sample_count, warmups = 25, 3
    if len(records) < sample_count:
        raise ValueError(f"CPU benchmark needs {sample_count} test images")
    indices = np.linspace(0, len(records) - 1, sample_count, dtype=int)
    images = []
    for index in indices:
        with Image.open(ROOT / records[index]["image_path"]) as image:
            images.append(np.asarray(image.convert("RGB"))[:, :, ::-1].copy())
    for image in images[:warmups]:
        predict_image(model, image, conf)
    elapsed = []
    for image in images:
        start = perf_counter()
        predict_image(model, image, conf)
        elapsed.append((perf_counter() - start) * 1000)
    return {
        "cpu_latency_ms_mean": statistics.mean(elapsed),
        "cpu_latency_ms_median": statistics.median(elapsed),
        "cpu_benchmark_images": sample_count, "cpu_benchmark_warmups": warmups,
        "cpu_name": platform.processor() or platform.machine(),
        "cpu_benchmark_scope": "batch-1, decoded image through preprocessing, inference and NMS",
    }


def official_metrics(model, split: str) -> dict:
    path = EXPORT / f"{split}_metrics.json"
    if path.is_file():
        values = read_json(path)
        source = path.relative_to(ROOT).as_posix()
    else:
        print(f"{path.name} is missing. Computing official AP on local CPU ({split}).", flush=True)
        metrics = model.val(
            data=str(DATASET), split=split, imgsz=IMGSZ, conf=0.001, iou=NMS_IOU,
            max_det=MAX_DET, plots=False, batch=16, device="cpu", workers=0,
            project=str(ROOT / "outputs/runs/evaluation"), name=split, exist_ok=True,
        )
        values = dict(metrics.results_dict)
        values["per_class"] = {
            metrics.names[int(class_id)]: {
                "precision": metrics.box.p[i], "recall": metrics.box.r[i],
                "ap50": metrics.box.ap50[i], "ap50_95": metrics.box.ap[i],
            }
            for i, class_id in enumerate(metrics.box.ap_class_index)
        }
        source = "local_ultralytics_val"
    per_class = {}
    fields = {"precision": "precision", "recall": "recall", "mAP50": "ap50", "mAP50_95": "ap50_95"}
    for name in CLASSES:
        item = values["per_class"].get(name, {})
        per_class[name] = {key: float(item.get(field, 0)) for key, field in fields.items()}
    return {"source": source, **{key: float(values[name]) for key, name in AP_FIELDS.items()},
            "per_class": per_class}


def read_training_history(path: Path) -> list[dict[str, float]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return [
            {key.strip(): float(value) for key, value in row.items()
             if key and value is not None and value.strip()}
            for row in csv.DictReader(stream)
        ]


def best_epoch(history: list[dict[str, float]], checkpoint: dict | None = None) -> int:
    """Locate the checkpoint epoch, accounting for stripped Ultralytics exports."""
    checkpoint = checkpoint or {}
    saved_epoch = checkpoint.get("epoch", -1)
    if saved_epoch >= 0 and any(row["epoch"] == saved_epoch + 1 for row in history):
        return saved_epoch + 1
    metrics = checkpoint.get("train_metrics") or {}
    if all(key in metrics for key in AP_FIELDS.values()):
        matching = [int(row["epoch"]) for row in history if all(
            math.isclose(row[key], metrics[key], rel_tol=1e-5, abs_tol=1e-7)
            for key in AP_FIELDS.values()
        )]
        if matching:
            return max(matching)
    # Current detection fitness is box mAP50-95. Equal fitness can overwrite best.pt.
    scored = (row for row in history if math.isfinite(row["metrics/mAP50-95(B)"]))
    return int(max(scored, key=lambda row: (row["metrics/mAP50-95(B)"], row["epoch"]))["epoch"])


def main() -> None:
    if not WEIGHTS.is_file():
        print(f"Waiting for the Kaggle checkpoint. Copy best.pt to {WEIGHTS} before evaluating.")
        return

    from ultralytics import YOLO

    weight_sha256 = file_sha256(WEIGHTS)
    exported_weights = EXPORT / "best.pt"
    if exported_weights.is_file() and file_sha256(exported_weights) != weight_sha256:
        raise SystemExit("weights/best.pt differs from the Kaggle export checkpoint.")
    model = YOLO(str(WEIGHTS))
    if tuple(model.names[i] for i in range(len(model.names))) != CLASSES:
        raise SystemExit("Checkpoint classes differ from the Lab 05 class mapping.")
    params = sum(parameter.numel() for parameter in model.model.parameters())

    print("Collecting validation predictions at confidence 0.01.", flush=True)
    val = load_split("val")
    collect_predictions(model, val)
    conf_opt = select_operating_threshold(val, CANDIDATE_CONFS)
    val_events = diagnose_split(val, conf_opt)
    print(f"Frozen threshold {conf_opt:g} and NMS IoU {NMS_IOU:g}. Evaluating test.", flush=True)
    test = load_split("test")
    collect_predictions(model, test)
    test_events = diagnose_split(test, conf_opt)

    training_file = EXPORT / "training_time.json"
    training = read_json(training_file) if training_file.is_file() else {}
    csv_path = EXPORT / "results.csv"
    history = read_training_history(csv_path) if csv_path.is_file() else []
    summary = {
        "model_name": "YOLO11s", "params": params, "weight_mb": WEIGHTS.stat().st_size / 1e6,
        "weight_sha256": weight_sha256, "kaggle_gpu": training.get("gpu"),
        "kaggle_train_seconds": training.get("training_wall_seconds"),
        "best_epoch": best_epoch(history, model.ckpt) if history else None,
        "training_results_csv": csv_path.relative_to(ROOT).as_posix() if history else None,
        **benchmark_cpu(model, test, conf_opt),
        "conf_opt": conf_opt, "nms_iou": NMS_IOU, "imgsz": IMGSZ, "max_det": MAX_DET,
        "match_iou": MATCH_IOU, "low_iou": LOW_IOU, "raw_conf": RAW_CONF,
        "threshold_selection": {"split": "val", "objective": "macro_f1",
                                "candidate_confs": CANDIDATE_CONFS},
        "official_metrics": {split: official_metrics(model, split) for split in ("val", "test")},
        "operating_point": {"val": summarize_split(val_events), "test": summarize_split(test_events)},
        "test_subgroups": summarize_subgroups(test_events),
        "test_images": [
            {**record, "pred_boxes": [box for box in record["pred_boxes"] if box["conf"] >= conf_opt]}
            for record in test
        ],
    }
    errors = {
        "split": "test", "weight_sha256": weight_sha256, "conf_opt": conf_opt,
        "events": [event for events in test_events.values() for event in events if event["type"] != "TP"],
    }
    outputs = {"evaluation_summary.json": summary, "error_catalog.json": errors}
    with TemporaryDirectory(dir=MANIFESTS) as directory:
        staged = Path(directory)
        for name, payload in outputs.items():
            write_json(staged / name, payload)
        publish_outputs([(staged / name, MANIFESTS / name) for name in outputs], [])
    test_metrics = summary["operating_point"]["test"]
    print(f"Evaluated {test_metrics['image_count']} test images and {test_metrics['box_count']} boxes.")
    print(f"Test macro-F1 {test_metrics['macro_f1']:.4f}. Wrote evaluation summary and error catalog.")


if __name__ == "__main__":
    main()
