"""Run the frozen mask detector on the verified external Wikimedia suite."""

from pathlib import Path
from tempfile import TemporaryDirectory

from evaluate import MANIFESTS, ROOT, WEIGHTS, file_sha256, read_json
from fetch_unseen_images import verify_manifest
from maskdet.data import write_json
from maskdet.eval import CLASSES, predict_image, prediction_boxes


def main() -> None:
    summary_path = MANIFESTS / "evaluation_summary.json"
    images_path = MANIFESTS / "external_images.json"
    if not WEIGHTS.is_file():
        print(f"Waiting for the Kaggle checkpoint at {WEIGHTS}.")
        return
    if not summary_path.is_file():
        raise SystemExit("Run scripts/evaluate.py to obtain the frozen operating point first.")
    if not images_path.is_file():
        raise SystemExit("Run scripts/fetch_unseen_images.py to build the Wikimedia suite first.")

    from ultralytics import YOLO

    summary = read_json(summary_path)
    weight_sha256 = file_sha256(WEIGHTS)
    if weight_sha256 != summary["weight_sha256"]:
        raise SystemExit("Checkpoint SHA-256 differs from evaluation_summary.json. Rerun scripts/evaluate.py.")
    try:
        images = verify_manifest(read_json(images_path), ROOT)
    except (ValueError, KeyError, OSError) as error:
        raise SystemExit(f"External image verification failed: {error}") from None
    conf_opt, nms_iou = summary["conf_opt"], summary["nms_iou"]
    imgsz, max_det = summary["imgsz"], summary["max_det"]
    model = YOLO(str(WEIGHTS))
    records = []
    for image in images:
        result = predict_image(
            model, str(ROOT / image["image_path"]), summary["raw_conf"], nms_iou, imgsz, max_det,
        )
        predictions = [box for box in prediction_boxes(result) if box["conf"] >= conf_opt]
        counts = {name: sum(box["class_id"] == i for box in predictions)
                  for i, name in enumerate(CLASSES)}
        records.append({
            **image, "pred_boxes": predictions, "counts": counts, "total_detections": len(predictions),
            "compliance_rate": counts["with_mask"] / len(predictions) if predictions else None,
        })
    report = {
        "model_name": summary["model_name"], "weight_sha256": weight_sha256,
        "external_manifest_sha256": file_sha256(images_path),
        "conf_opt": conf_opt, "nms_iou": nms_iou, "imgsz": imgsz, "max_det": max_det,
        "compliance_definition": "Fraction of detected faces predicted as with_mask",
        "images": records,
    }
    with TemporaryDirectory(dir=MANIFESTS) as directory:
        staged = Path(directory) / "external_eval.json"
        write_json(staged, report)
        staged.replace(MANIFESTS / staged.name)
    print(f"Inferred {len(records)} external images. Wrote manifests/external_eval.json.")


if __name__ == "__main__":
    main()
