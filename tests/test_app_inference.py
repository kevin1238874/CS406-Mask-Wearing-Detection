import asyncio
import hashlib
import json
from io import BytesIO
from types import SimpleNamespace

import gradio as gr
import numpy as np
import pytest
from PIL import Image

from app import gradio_app
from maskdet import inference


class StubDetector:
    def __init__(self, xyxy=(), conf=(), classes=()):
        def tensor(values):
            return SimpleNamespace(cpu=lambda: np.asarray(values))

        self.boxes = SimpleNamespace(xyxy=tensor(xyxy), conf=tensor(conf), cls=tensor(classes))

    def predict(self, **options):
        self.options = options
        return [SimpleNamespace(boxes=self.boxes)]


def test_blank_image_has_no_detections():
    image = np.zeros((128, 192, 3), dtype=np.uint8)
    annotated, summary, gallery, rows = inference.run_inference(image, model=StubDetector())

    np.testing.assert_array_equal(annotated, image)
    assert summary.pop("inference_ms") >= 0
    assert summary == {
        "total_faces": 0,
        "with_mask_count": 0,
        "without_mask_count": 0,
        "compliance_rate_pct": None,
        "alert_status": "no_faces",
    }
    assert gallery == rows == []


def test_real_images_with_mixed_detections():
    with (
        Image.open(gradio_app.EXAMPLES / "masked.jpg") as masked,
        Image.open(gradio_app.EXAMPLES / "unmasked.jpg") as unmasked,
    ):
        pair = Image.new("RGB", (masked.width + unmasked.width, max(masked.height, unmasked.height)))
        pair.paste(masked, (0, 0))
        pair.paste(unmasked, (masked.width, 0))
        unmasked_left = masked.width + 180
    image = np.asarray(pair)
    unmasked_right = unmasked_left + 286
    model = StubDetector(
        xyxy=[[206, 116, 365, 285], [unmasked_left, 132, unmasked_right, 437]],
        conf=[0.94, 0.89], classes=[0, 1],
    )
    annotated, summary, gallery, rows = inference.run_inference(image, 0.4, 0.45, 512, model=model)

    assert annotated.shape == image.shape
    assert annotated.dtype == np.uint8
    assert annotated[118, 206].tolist() == [45, 213, 160]
    assert annotated[134, unmasked_left].tolist() == [255, 128, 118]
    np.testing.assert_array_equal(model.options["source"], image[:, :, ::-1])
    assert (model.options["conf"], model.options["iou"], model.options["imgsz"]) == (0.4, 0.45, 512)
    assert (summary["total_faces"], summary["with_mask_count"], summary["without_mask_count"]) == (2, 1, 1)
    assert summary["compliance_rate_pct"] == 50.0
    assert summary["alert_status"] == "attention"
    assert [caption for _, caption in gallery] == ["#2 without_mask 0.89", "#1 with_mask 0.94"]
    np.testing.assert_array_equal(gallery[0][0], image[132:437, unmasked_left:unmasked_right])
    assert rows[1] == [
        2, "without_mask", "Không đeo / đeo sai quy cách", 0.89,
        f"[{unmasked_left},132,{unmasked_right},437]", "286×305",
    ]


def test_build_demo_and_empty_result(tmp_path, monkeypatch):
    summary = tmp_path / "evaluation_summary.json"
    monkeypatch.setattr(inference, "EVALUATION_SUMMARY", summary)
    assert inference.inference_defaults() == {"conf": 0.35, "nms_iou": 0.50, "imgsz": 640, "max_det": 300}
    summary.write_text(json.dumps({"conf_opt": 0.375, "nms_iou": 0.55, "imgsz": 800}), encoding="utf-8")
    model = StubDetector()
    monkeypatch.setattr(inference, "_model", model)

    async def build_demo():
        return gradio_app.build_demo()

    # Gradio reuses the running loop when constructing its queue and routes.
    demo = asyncio.run(build_demo())
    try:
        assert isinstance(demo, gr.Blocks)
        assert not demo.is_running
        assert not hasattr(model, "options")
        detect = next(event for event in demo.fns.values() if event.api_name == "detect")
        image_input, *controls = detect.inputs
        assert image_input.sources == ["upload", "webcam", "clipboard"]
        assert [control.value for control in controls] == [0.375, 0.55, 800, False]
        assert isinstance(detect.outputs[-1], gr.Dataframe)

        blank = tmp_path / "blank.png"
        Image.new("RGB", (192, 128)).save(blank)
        _, status, gallery, table = demo(str(blank), 0.375, 0.55, 800, False, api_name="detect")
        assert "Không phát hiện khuôn mặt nào trong ảnh" in status
        assert gallery == []
        assert table["headers"] == list(inference.DETECTION_COLUMNS)
        assert table["data"] == []
    finally:
        demo.close()


@pytest.mark.parametrize("digest_source", ["manifest", "github", "mismatch"])
def test_download_verifies_digest_before_publishing(digest_source, tmp_path, monkeypatch):
    checkpoint = b"test asset bytes"
    digest = hashlib.sha256(checkpoint).hexdigest()
    weight_path = tmp_path / "weights/best.pt"
    summary = tmp_path / "evaluation_summary.json"
    monkeypatch.setattr(inference, "WEIGHTS", weight_path)
    monkeypatch.setattr(inference, "EVALUATION_SUMMARY", summary)
    if digest_source != "github":
        summary.write_text(json.dumps({"weight_sha256": digest}), encoding="utf-8")
    requests = []

    def open_url(request, *, timeout):
        url = request if isinstance(request, str) else request.full_url
        requests.append(url)
        if url == inference.RELEASE_API:
            return BytesIO(json.dumps({"assets": [{
                "browser_download_url": inference.RELEASE_URL, "digest": f"sha256:{digest}",
            }]}).encode())
        response = BytesIO(checkpoint if digest_source != "mismatch" else b"wrong asset")
        response.headers = {"Content-Length": str(len(response.getvalue()))}
        return response

    monkeypatch.setattr(inference, "urlopen", open_url)
    progress = []

    def record_progress(fraction, message):
        progress.append((fraction, message))

    if digest_source == "mismatch":
        with pytest.raises(inference.CheckpointError, match="SHA-256 mismatch.*weights/best.pt"):
            inference.ensure_checkpoint(record_progress)
        assert not weight_path.exists()
        assert list(weight_path.parent.iterdir()) == []
    else:
        assert inference.ensure_checkpoint(record_progress) == weight_path
        assert weight_path.read_bytes() == checkpoint
        assert progress[-1][0] == 1
        assert "verified" in progress[-1][1]
    expected = [inference.RELEASE_API] if digest_source == "github" else []
    assert requests == [*expected, inference.RELEASE_URL]


@pytest.mark.skipif(not inference.WEIGHTS.is_file(), reason="Requires the trained weights/best.pt checkpoint")
def test_trained_checkpoint_on_blank_and_real_face():
    blank = np.zeros((320, 320, 3), dtype=np.uint8)
    _, summary, gallery, rows = inference.run_inference(blank)
    assert summary["total_faces"] == 0
    assert not gallery and not rows

    for filename, count in (("masked.jpg", "with_mask_count"), ("unmasked.jpg", "without_mask_count")):
        with Image.open(gradio_app.EXAMPLES / filename) as face:
            annotated, summary, gallery, rows = inference.run_inference(face)
            assert annotated.shape == (face.height, face.width, 3)
        assert summary[count] >= 1, f"{filename} must produce a {count.removesuffix('_count')} detection"
        assert len(gallery) == len(rows) == summary["total_faces"]
