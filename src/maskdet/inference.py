"""Checkpoint loading and single-image inference for the mask detection demo."""

import hashlib
import json
from collections.abc import Callable
from http.client import HTTPException
from math import ceil, floor
from pathlib import Path
from re import fullmatch
from tempfile import TemporaryDirectory
from threading import Lock
from time import perf_counter
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .eval import CLASSES, IMGSZ, MAX_DET, NMS_IOU, predict_image, prediction_boxes

ROOT = Path(__file__).resolve().parents[2]
WEIGHTS = ROOT / "weights/best.pt"
EVALUATION_SUMMARY = ROOT / "manifests/evaluation_summary.json"
RELEASE_URL = "https://github.com/kevin1238874/CS406-Mask-Wearing-Detection/releases/download/v1.0.0/best.pt"
RELEASE_API = "https://api.github.com/repos/kevin1238874/CS406-Mask-Wearing-Detection/releases/tags/v1.0.0"

DETECTION_COLUMNS = ("ID", "Class", "Status (VN)", "Confidence", "Box [x1,y1,x2,y2]", "Size (WxH px)")
_COLORS = {"with_mask": "#2dd5a0", "without_mask": "#ff8076"}
_STATUSES = {"with_mask": "Đeo đúng quy cách", "without_mask": "Không đeo / đeo sai quy cách"}
_INK = "#101923"
_BLOCK_SIZE = 1024 * 1024
_MODEL_LOCK = Lock()
_model = None

Progress = Callable[[float | None, str], None]


class CheckpointError(RuntimeError):
    """The selected checkpoint could not be verified or loaded."""


def _evaluation_summary() -> dict:
    try:
        return json.loads(EVALUATION_SUMMARY.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}


def inference_defaults() -> dict:
    """Read the frozen validation settings, with provisional defaults before evaluation."""
    summary = _evaluation_summary()
    return {
        "conf": summary.get("conf_opt", 0.35),
        "nms_iou": summary.get("nms_iou", NMS_IOU),
        "imgsz": summary.get("imgsz", IMGSZ),
        "max_det": summary.get("max_det", MAX_DET),
    }


def _sha256_hex(value: str) -> str:
    if not isinstance(value, str) or not fullmatch(r"[0-9a-fA-F]{64}", value):
        raise CheckpointError("Expected a 64-character SHA-256 digest for best.pt.")
    return value.lower()


def _verify_checkpoint(path: Path, expected: str) -> None:
    digest = hashlib.sha256()
    with path.open("rb") as checkpoint:
        for block in iter(lambda: checkpoint.read(_BLOCK_SIZE), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise CheckpointError("SHA-256 mismatch for best.pt.")


def _release_digest() -> str:
    request = Request(RELEASE_API, headers={"Accept": "application/vnd.github+json"})
    with urlopen(request, timeout=30) as response:
        release = json.load(response)
    for asset in release.get("assets", []):
        if asset.get("browser_download_url") == RELEASE_URL:
            return _sha256_hex((asset.get("digest") or "").removeprefix("sha256:"))
    raise CheckpointError("GitHub Release v1.0.0 has no SHA-256 digest for best.pt.")


def _status(progress: Progress | None, fraction: float | None, message: str) -> None:
    if progress is None:
        print(message, flush=True)
    else:
        progress(fraction, message)


def ensure_checkpoint(progress: Progress | None = None) -> Path:
    """Resolve best.pt, verify the frozen digest, and stage downloads before publishing."""
    try:
        expected = _evaluation_summary().get("weight_sha256")
        if expected is not None:
            expected = _sha256_hex(expected)
        if WEIGHTS.is_file():
            if expected is not None:
                _verify_checkpoint(WEIGHTS, expected)
            else:
                _status(progress, None, "Using local weights/best.pt before an evaluation SHA-256 is available.")
            return WEIGHTS

        _status(progress, 0, "weights/best.pt is missing. Fetching the GitHub Release checkpoint…")
        expected = expected or _release_digest()
        WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=WEIGHTS.parent) as directory:
            staged = Path(directory) / WEIGHTS.name
            with urlopen(RELEASE_URL, timeout=30) as response, staged.open("wb") as checkpoint:
                total = int(response.headers.get("Content-Length") or 0)
                downloaded = 0
                for block in iter(lambda: response.read(_BLOCK_SIZE), b""):
                    checkpoint.write(block)
                    downloaded += len(block)
                    if progress is not None:
                        fraction = min(downloaded / total, 1) if total else None
                        progress(fraction, f"Downloading best.pt · {downloaded / _BLOCK_SIZE:.1f} MiB")
            _verify_checkpoint(staged, expected)
            staged.replace(WEIGHTS)
        _status(progress, 1, "Downloaded weights/best.pt and verified its SHA-256.")
        return WEIGHTS
    except (CheckpointError, HTTPException, OSError, ValueError) as error:
        raise CheckpointError(
            f"{error} Place the trusted checkpoint at weights/best.pt and retry. "
            "When evaluation_summary.json is present, the file must match its SHA-256."
        ) from error


def _load_model(progress: Progress | None):
    global _model
    if _model is None:
        path = ensure_checkpoint(progress)
        try:
            from ultralytics import YOLO

            model = YOLO(str(path))
            if model.names != dict(enumerate(CLASSES)):
                raise CheckpointError(f"The checkpoint must use the classes {CLASSES} in that order.")
        except Exception as error:
            raise CheckpointError(f"Could not load weights/best.pt. {error}") from error
        _model = model
    return _model


def _draw_detection(draw, box, label, color, font, line_width, image_size, show_labels=False):
    x1, y1, x2, y2 = box
    width, height = image_size
    rectangle = (x1, y1, x2 - 1, y2 - 1)
    stroke = min(line_width, x2 - x1, y2 - y1)
    draw.rectangle(rectangle, outline=color, width=stroke)

    if not show_labels:
        return
    left, top, right, bottom = font.getbbox(label)
    pad_x, pad_y = max(3, font.size // 4), max(1, font.size // 6)
    label_width = right - left + 2 * pad_x
    label_height = bottom - top + 2 * pad_y
    x = min(x1, max(0, width - label_width))
    y = y1 - label_height if y1 >= label_height else min(y1, max(0, height - label_height))
    draw.rounded_rectangle(
        (x, y, x + label_width - 1, y + label_height - 1),
        radius=label_height // 2, fill=color, outline=_INK,
    )
    draw.text((x + pad_x - left, y + pad_y - top), label, font=font, fill=_INK)


def run_inference(
    image: Image.Image | np.ndarray,
    conf: float | None = None,
    nms_iou: float | None = None,
    imgsz: int | None = None,
    *,
    show_labels: bool = False,
    model=None,
    progress: Progress | None = None,
) -> tuple[np.ndarray, dict, list[tuple[np.ndarray, str]], list[list]]:
    """Accept an RGB array or PIL image and return annotation, summary, crops, and rows.

    Rows use half-open pixel coordinates and IDs shared with the annotation and gallery.
    Compliance is undefined when no faces are detected.
    """
    settings = inference_defaults()
    conf = settings["conf"] if conf is None else conf
    nms_iou = settings["nms_iou"] if nms_iou is None else nms_iou
    imgsz = settings["imgsz"] if imgsz is None else imgsz

    original = image.convert("RGB") if isinstance(image, Image.Image) else Image.fromarray(image).convert("RGB")
    rgb = np.asarray(original)
    width, height = original.size
    # Ultralytics treats ndarray inputs as BGR.
    bgr = np.ascontiguousarray(rgb[:, :, ::-1])
    with _MODEL_LOCK:
        detector = _load_model(progress) if model is None else model
        start = perf_counter()
        result = predict_image(detector, bgr, conf, nms_iou, imgsz, settings["max_det"])
        inference_ms = (perf_counter() - start) * 1000

    draw = ImageDraw.Draw(original)
    font_size = max(11, round(min(width, height) * 0.028))
    font = ImageFont.load_default(size=font_size)
    line_width = max(1, min(3, round(min(width, height) / 420)))
    rows, crops = [], []
    counts = dict.fromkeys(CLASSES, 0)
    for detection in prediction_boxes(result):
        left, top, right, bottom = detection["xyxy"]
        x1, y1 = max(0, floor(left)), max(0, floor(top))
        x2, y2 = min(width, ceil(right)), min(height, ceil(bottom))
        if x2 <= x1 or y2 <= y1:
            continue
        class_name = CLASSES[detection["class_id"]]
        score = detection["conf"]
        detection_id = len(rows) + 1
        label = f"#{detection_id} {class_name} {score:.2f}"
        _draw_detection(
            draw, (x1, y1, x2, y2), label, _COLORS[class_name], font, line_width, original.size,
            show_labels=show_labels,
        )
        rows.append([
            detection_id, class_name, _STATUSES[class_name], score,
            f"[{x1},{y1},{x2},{y2}]", f"{x2 - x1}×{y2 - y1}",
        ])
        crops.append((class_name == "with_mask", -score, rgb[y1:y2, x1:x2].copy(), label))
        counts[class_name] += 1

    total = len(rows)
    alert_status = "attention" if counts["without_mask"] else "compliant" if total else "no_faces"
    summary = {
        "total_faces": total,
        "with_mask_count": counts["with_mask"],
        "without_mask_count": counts["without_mask"],
        "compliance_rate_pct": 100 * counts["with_mask"] / total if total else None,
        "inference_ms": inference_ms,
        "alert_status": alert_status,
    }
    crops.sort(key=lambda crop: crop[:2])
    gallery = [(crop, label) for _, _, crop, label in crops]
    return np.array(original), summary, gallery, rows
