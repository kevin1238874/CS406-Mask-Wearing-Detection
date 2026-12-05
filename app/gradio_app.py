"""Launch the bilingual prototype with python -m app.gradio_app."""

import sys
from html import escape
from pathlib import Path

import gradio as gr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from maskdet.inference import DETECTION_COLUMNS, CheckpointError, inference_defaults, run_inference

TITLE = "CS406 Lab 05 — Hệ Thống Phát Hiện Đeo Khẩu Trang (Mask Wearing Detection)"
EXAMPLES = Path(__file__).with_name("examples")

CSS = """
.gradio-container { max-width: 1360px !important; }
#app-header {
    background: linear-gradient(114deg, #0c2928, #15483f 68%, #14584c);
    border-radius: 18px;
    padding: clamp(1.2rem, 3vw, 2.25rem);
    margin-bottom: .5rem;
}
#app-header h1 { color: #f0fdf7; margin: .2rem 0; text-wrap: balance; }
#app-header p { color: #c6ebdb; margin: 0; }
#app-header strong { color: #8be5c6; }
#mask-policy { padding: .45rem .8rem; border-inline-start: 3px solid #27a687; }
.legend-bar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: .85rem 1.25rem;
    padding: .5rem .8rem;
    border: 1px solid var(--border-color-primary);
    border-radius: 10px;
    background: var(--background-fill-secondary);
    font-size: .92rem;
}
.legend-item { display: inline-flex; align-items: center; gap: .45rem; }
.legend-swatch {
    width: 15px;
    height: 15px;
    border-radius: 3px;
    border: 2.5px solid;
    background: transparent;
    flex: none;
}
.legend-swatch.with-mask { border-color: #2dd5a0; }
.legend-swatch.without-mask { border-color: #ff8076; }
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: .55rem;
}
.kpi-card {
    padding: .6rem .75rem;
    border: 1px solid var(--border-color-primary);
    border-radius: 10px;
    background: var(--background-fill-secondary);
}
.kpi-card span { display: block; font-size: .87rem; line-height: 1.25; }
.kpi-card strong { font-size: 1.45rem; font-variant-numeric: tabular-nums; }
.kpi-card.with-mask { border-top: 3px solid #2dd5a0; }
.kpi-card.without-mask { border-top: 3px solid #ff8076; }
.result-status { display: flex; justify-content: space-between; gap: .7rem; flex-wrap: wrap; margin-top: .6rem; }
.latency { color: var(--body-text-color-subdued); }
@media (max-width: 620px) { .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
"""


def _kpis(summary):
    status = {
        "attention": "Phát hiện khuôn mặt không đeo hoặc đeo khẩu trang sai quy cách",
        "compliant": "Tất cả khuôn mặt phát hiện được đều đeo khẩu trang đúng quy cách",
        "no_faces": "Không phát hiện khuôn mặt nào trong ảnh",
    }[summary["alert_status"]]
    rate = summary["compliance_rate_pct"]
    compliance = "—" if rate is None else f"{rate:.1f}%"
    cards = (
        ("Tổng khuôn mặt", summary["total_faces"], ""),
        ("Đeo đúng", summary["with_mask_count"], "with-mask"),
        ("Không đeo / đeo sai", summary["without_mask_count"], "without-mask"),
        ("Tỷ lệ tuân thủ", compliance, ""),
    )
    grid = "".join(
        f'<div class="kpi-card {style}"><span>{label}</span><strong>{value}</strong></div>'
        for label, value, style in cards
    )
    return (
        f'<div class="kpi-grid">{grid}</div><div class="result-status" role="status">'
        f'<strong>{status}</strong><span class="latency">{summary["inference_ms"]:.1f} ms · Suy luận</span></div>'
    )


def _detect(image, conf, nms_iou, imgsz, show_labels=False, progress=gr.Progress()):
    table = {"headers": list(DETECTION_COLUMNS), "data": []}
    if image is None:
        return None, '<p role="status">Vui lòng chọn ảnh để phát hiện.</p>', [], table

    def report_progress(fraction, message):
        progress((0, None) if fraction is None else fraction, desc=message)

    try:
        annotated, summary, gallery, rows = run_inference(
            image, conf, nms_iou, imgsz, show_labels=bool(show_labels), progress=report_progress,
        )
    except CheckpointError as error:
        status = (
            '<p role="alert"><strong>Không thể tải mô hình / Model unavailable.</strong> '
            f"{escape(str(error))}</p>"
        )
        return None, status, [], table
    table["data"] = [[*row[:3], round(row[3], 3), *row[4:]] for row in rows]
    return annotated, _kpis(summary), gallery, table


def build_demo() -> gr.Blocks:
    """Construct the UI without launching the server or loading the model."""
    defaults = inference_defaults()
    with gr.Blocks(title=TITLE, analytics_enabled=False) as demo:
        gr.Markdown(
            "**CS406 Lab 05**\n\n# Hệ Thống Phát Hiện Đeo Khẩu Trang\n\nMask Wearing Detection",
            elem_id="app-header",
        )
        with gr.Row(equal_height=False):
            with gr.Column(scale=1, min_width=300):
                image = gr.Image(
                    label="Ảnh đầu vào / Input image", sources=["upload", "webcam", "clipboard"],
                    image_mode="RGB", type="numpy", format="png", height=340,
                )
                gr.Examples(
                    [[str(EXAMPLES / name)] for name in ("masked.jpg", "unmasked.jpg", "group.jpg")],
                    inputs=image, label="Ảnh mẫu / Examples", cache_examples=False,
                    example_labels=["Đeo khẩu trang", "Không đeo khẩu trang", "Ảnh nhóm / Group photo"],
                )
                with gr.Accordion("Nguồn ảnh mẫu / Photo credits", open=False):
                    gr.Markdown((EXAMPLES / "ATTRIBUTION.md").read_text(encoding="utf-8"))
                button = gr.Button("Phát hiện / Detect", variant="primary")
                with gr.Accordion("Thiết lập / Inference settings"):
                    conf = gr.Slider(0.05, 0.95, value=defaults["conf"], step=0.005, label="Confidence Threshold")
                    nms = gr.Slider(0.10, 0.90, value=defaults["nms_iou"], step=0.01, label="NMS Overlap IoU")
                    size = gr.Radio([512, 640, 800], value=defaults["imgsz"], label="Inference Resolution (imgsz)")
                    show_labels = gr.Checkbox(value=False, label="Hiển thị nhãn trên ảnh / Show labels on image")
            with gr.Column(scale=2, min_width=300):
                annotated = gr.Image(label="Ảnh kết quả / Annotated image", format="png", height=340, interactive=False)
                gr.HTML(
                    '<div class="legend-bar" aria-label="Chú thích màu khung">'
                    '<span class="legend-item"><span class="legend-swatch with-mask"></span>'
                    '<strong>Khung xanh (with_mask):</strong> Có đeo khẩu trang đúng</span>'
                    '<span class="legend-item"><span class="legend-swatch without-mask"></span>'
                    '<strong>Khung đỏ (without_mask):</strong> Không đeo / đeo sai (hở mũi, kéo xuống cằm)</span>'
                    "</div>"
                )
                kpis = gr.HTML()
                gallery = gr.Gallery(
                    label="Khuôn mặt đã cắt / Face crops", columns=4, object_fit="contain", interactive=False,
                )
                table = gr.Dataframe(
                    value={"headers": list(DETECTION_COLUMNS), "data": []}, headers=list(DETECTION_COLUMNS),
                    label="Chi tiết phát hiện / Detections", interactive=False,
                    datatype=["number", "str", "str", "number", "str", "str"], wrap=True,
                )
        button.click(_detect, [image, conf, nms, size, show_labels], [annotated, kpis, gallery, table], api_name="detect")
    return demo


if __name__ == "__main__":
    build_demo().queue().launch(
        theme=gr.themes.Soft(primary_hue="teal", neutral_hue="slate"), css=CSS,
    )
