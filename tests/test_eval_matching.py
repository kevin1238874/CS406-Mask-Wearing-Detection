"""Exercise diagnostic matching and the external dataset integrity checks."""

import hashlib
import io
import json
import runpy
from pathlib import Path

import pytest
from PIL import Image

from maskdet.eval import (
    diagnose_split, match_image_detections, operating_metrics, select_operating_threshold,
    summarize_subgroups,
)

ROOT = Path(__file__).resolve().parents[1]


def box(x, y, label=0, *, width=10, height=10, conf=None, raw_label=None):
    item = {"xyxy": [x, y, x + width, y + height], "class_id": label}
    if conf is not None:
        item["conf"] = conf
    if raw_label is not None:
        item["raw_label"] = raw_label
    return item


def test_all_five_passes_and_subthreshold_hints():
    gt = [
        box(0, 0),
        box(20, 0, 1, raw_label="mask_weared_incorrect"),
        box(40, 0, 1),
        box(60, 0, 1),
        box(80, 0),
    ]
    pred = [
        box(0, 0, 1, conf=0.95),  # Same-class match gets first use of this GT.
        box(0, 0, conf=0.60),
        box(20, 0, conf=0.82),
        box(45, 0, 1, conf=0.65),
        box(100, 0, conf=0.80),
        box(60, 0, 1, conf=0.05),
        box(60, 0, conf=0.49, width=4),
        box(80, 0, conf=0.049),
    ]

    events = match_image_detections(gt, pred, conf_opt=0.5)
    assert [(event["type"], event["gt_index"], event["pred_index"]) for event in events] == [
        ("TP", 0, 1), ("CLASS_CONFUSION", 1, 2), ("LOCALIZATION_ERROR", 2, 3),
        ("FALSE_NEGATIVE", 3, None), ("FALSE_NEGATIVE", 4, None),
        ("FALSE_POSITIVE", None, 0), ("FALSE_POSITIVE", None, 4),
    ]
    confusion = events[1]
    assert (confusion["gt_class"], confusion["pred_class"], confusion["raw_label"]) == (
        "without_mask", "with_mask", "mask_weared_incorrect",
    )
    assert (confusion["conf"], confusion["iou"], confusion["same_class"]) == (0.82, 1.0, False)
    assert events[2]["same_class"] is True
    assert events[2]["iou"] == pytest.approx(1 / 3)
    assert events[2]["conf"] == 0.65
    assert events[3]["subthreshold_candidate_conf"] == 0.49
    assert events[3]["subthreshold_candidate_iou"] == pytest.approx(0.40)
    assert events[3]["subthreshold_candidate_xyxy"] == [60, 0, 64, 10]
    assert events[4]["subthreshold_candidate_conf"] is None
    assert events[5]["duplicate_near_gt"] is True
    assert events[5]["max_iou_any_gt"] == 1.0
    assert events[6]["duplicate_near_gt"] is False
    assert events[6]["max_iou_any_gt"] == 0.0


def test_confidence_and_iou_edge_boundaries():
    gt = [box(x, 0) for x in (0, 20, 40, 60)]
    pred = [
        box(0, 0, conf=0.5, width=5),
        box(20, 0, 1, conf=0.5, width=1),
        box(0, 0, conf=0.5, width=3),
        box(40, 0, conf=0.5, width=0.9),
    ]
    raw = [box(60, 0, conf=0.05, width=4), box(60, 0, conf=0.49, width=3.9)]
    events = match_image_detections(gt, pred, conf_opt=0.5, raw_predictions=raw)
    assert events[0]["type"] == "TP" and events[0]["iou"] == 0.50
    assert events[1]["type"] == "LOCALIZATION_ERROR" and events[1]["iou"] == 0.10
    assert events[1]["same_class"] is False
    assert events[2]["type"] == "FALSE_NEGATIVE" and events[2]["gt_index"] == 2
    assert events[3]["subthreshold_candidate_conf"] == 0.05
    assert events[4]["max_iou_any_gt"] == 0.30 and events[4]["duplicate_near_gt"]
    assert not events[5]["duplicate_near_gt"]


def test_greedy_iou_before_confidence_and_stable_index_ties():
    gt = [box(0, 0), box(0, 0)]
    pred = [box(1, 0, conf=0.95), box(0, 0, conf=0.7),
            box(0, 0, conf=0.8), box(0, 0, conf=0.8)]
    events = match_image_detections(gt, pred)
    assert [(e["gt_index"], e["pred_index"]) for e in events if e["type"] == "TP"] == [(0, 2), (1, 3)]
    assert [(e["pred_index"], e["duplicate_near_gt"]) for e in events if e["type"] == "FALSE_POSITIVE"] == [
        (0, True), (1, True),
    ]


@pytest.mark.parametrize(("class_id", "width", "kind"), [
    (1, 10, "CLASS_CONFUSION"), (0, 4, "LOCALIZATION_ERROR"), (1, 4, "LOCALIZATION_ERROR"),
])
def test_remaining_pair_passes_break_ties_by_confidence_then_index(class_id, width, kind):
    gt = [box(0, 0), box(0, 0)]
    pred = [box(0, 0, class_id, width=width, conf=conf) for conf in (0.6, 0.8, 0.8)]
    events = match_image_detections(gt, pred)
    assert [(event["gt_index"], event["pred_index"]) for event in events if event["type"] == kind] == [
        (0, 1), (1, 2),
    ]


def test_dense_crowd_consumes_each_gt_and_prediction_once():
    gt = [box(8 * (i % 15), 8 * (i // 15), i % 2) for i in range(115)]
    reversed_predictions = [{**item, "conf": 0.9} for item in reversed(gt)]
    pred = reversed_predictions + [box(0, 0, conf=0.8), box(250, 250, 1, conf=0.7)]
    events = match_image_detections(gt, pred)
    assert [event["type"] for event in events] == ["TP"] * 115 + ["FALSE_POSITIVE"] * 2
    assert {event["gt_index"] for event in events[:115]} == set(range(115))
    assert {event["pred_index"] for event in events} == set(range(117))
    assert all(event["gt_index"] + event["pred_index"] == 114 for event in events[:115])


def test_empty_inputs_and_confusion_matrix_accounting():
    assert match_image_detections([], []) == []
    assert match_image_detections([], [box(0, 0, conf=0.7)])[0]["iou"] == 0.0
    assert match_image_detections([box(0, 0)], [])[0]["type"] == "FALSE_NEGATIVE"
    gt = [box(0, 0), box(20, 0, 1), box(40, 0, 1)]
    pred = [box(0, 0, conf=0.8), box(20, 0, conf=0.8), box(45, 0, 1, conf=0.8)]
    metrics = operating_metrics(match_image_detections(gt, pred))
    assert metrics["confusion_matrix"]["counts"] == [[1, 0, 0], [1, 0, 1], [0, 1, 0]]
    assert (metrics["TP"], metrics["FP"], metrics["FN"]) == (1, 2, 2)
    assert metrics["per_class"]["with_mask"] == {
        "TP": 1, "FP": 1, "FN": 0, "precision": 0.5, "recall": 1, "f1": 2 / 3,
    }
    assert metrics["macro_f1"] == pytest.approx(1 / 3)


def test_threshold_maximizes_macro_f1_on_validation():
    val = [{
        "gt_boxes": [box(0, 0), box(20, 0, 1)],
        "pred_boxes": [box(0, 0, conf=0.9), box(20, 0, 1, conf=0.45), box(60, 0, conf=0.19)],
    }]
    assert select_operating_threshold(iter(val), (0.8, 0.35, 0.1)) == 0.35
    with pytest.raises(ValueError, match="candidate"):
        select_operating_threshold(val, ())


def test_threshold_tiebreaks_by_without_mask_recall_then_distance():
    val = [{
        "gt_boxes": [box(0, 0), box(20, 0, 1), box(40, 0, 1)],
        "pred_boxes": [box(0, 0, conf=0.9), box(20, 0, 1, conf=0.9),
                       box(40, 0, 1, conf=0.22), box(60, 0, conf=0.22)],
    }]
    assert select_operating_threshold(val, (0.36, 0.2)) == 0.2
    assert select_operating_threshold(val, (0.65, 0.45, 0.35, 0.3)) == 0.35
    assert select_operating_threshold(val, (0.4, 0.3)) == 0.3


def test_subgroup_counts_and_clean_subset_exclude_whole_images():
    records = [
        {"image_id": "improper", "image_path": "mixed.png", "width": 400, "height": 400,
         "gt_boxes": [box(0, 0), box(20, 0, 1, raw_label="mask_weared_incorrect")],
         "pred_boxes": [box(0, 0, conf=0.9), box(20, 0, conf=0.8), box(100, 0, conf=0.8)]},
        {"image_id": "clean", "image_path": "clean.png", "width": 100, "height": 100,
         "gt_boxes": [box(0, 0, 1)], "pred_boxes": [box(0, 0, 1, conf=0.9)]},
    ]
    events = diagnose_split(records, 0.35)
    result = summarize_subgroups(events)
    assert result["by_raw_label"]["mask_weared_incorrect"] == {
        "count": 1, "TP": 0, "CLASS_CONFUSION": 1, "LOCALIZATION_ERROR": 0, "FALSE_NEGATIVE": 0,
        "detection_recall": 1, "class_correct_recall": 0, "class_confusion_rate": 1,
    }
    assert result["by_size_bin"]["tiny"]["count"] == 2
    assert result["by_size_bin"]["medium_large"]["count"] == 1
    assert result["by_crowd_bin"]["1-5"]["count"] == 3
    clean = result["strict_clean_two_class"]
    assert (clean["image_count"], clean["box_count"], clean["images_excluded"]) == (1, 1, 1)
    assert (clean["TP"], clean["FP"], clean["FN"]) == (1, 0, 0)


@pytest.fixture(scope="module")
def fetcher():
    return runpy.run_path(str(ROOT / "scripts/fetch_unseen_images.py"))


def test_commons_license_requires_an_open_license(fetcher):
    license_fields = fetcher["license_fields"]
    info = {
        "descriptionurl": "https://commons.wikimedia.org/wiki/File:Example.jpg",
        "extmetadata": {
            "Artist": {"value": '<a href="/wiki/User:Example">A &amp; B</a>'},
            "LicenseShortName": {"value": "CC BY-SA 4.0"},
            "LicenseUrl": {"value": "https://creativecommons.org/licenses/by-sa/4.0/"},
        },
    }
    assert license_fields(info)["author"] == "A & B"
    assert license_fields(info)["license"] == "CC BY-SA 4.0"
    info["extmetadata"]["LicenseUrl"]["value"] = "https://creativecommons.org/licenses/by-nc/4.0/"
    with pytest.raises(ValueError, match="open license"):
        license_fields(info)
    info["extmetadata"]["LicenseShortName"]["value"] = "Public domain"
    info["extmetadata"]["Copyrighted"] = {"value": "False"}
    assert license_fields(info)["license_url"].endswith("#Licensing")


def test_commons_rejects_graphics_even_with_jpeg_titles(fetcher):
    verify_photo_title = fetcher["verify_photo_title"]
    for title in ("File:Nose goes inside the mask! (6338555).jpg",
                  "File:Mask-illustration.jpg", "File:Wear_a_mask_PSA.jpg"):
        with pytest.raises(ValueError, match="illustration or promotional graphic"):
            verify_photo_title(title)
    verify_photo_title("File:Jimmy Moreland (cropped).jpg")


def test_verify_manifest_reads_rgb_checksums_and_categories(fetcher, tmp_path):
    images_dir = tmp_path / "data/external/images"
    images_dir.mkdir(parents=True)
    images = []
    for i, (image_id, category, _) in enumerate(fetcher["SUITE"]):
        path = images_dir / f"{image_id}.png"
        source = io.BytesIO()
        Image.new("L", (1290, 30), color=25 * i).save(source, format="JPEG")
        width, height = fetcher["decode_rgb"](source.getvalue(), path)
        assert width == 1280
        images.append({
            "image_id": image_id, "category": category, "title": f"File:{image_id}.jpg",
            "source_url": f"https://commons.wikimedia.org/wiki/File:{image_id}.jpg",
            "url": f"https://upload.wikimedia.org/{image_id}.jpg",
            "license": "CC BY 4.0", "license_url": "https://creativecommons.org/licenses/by/4.0/",
            "author": "Test fixture", "attribution": "Test fixture",
            "image_path": path.relative_to(tmp_path).as_posix(),
            "width": width, "height": height, "mode": "RGB",
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        })
    manifest = {"source": fetcher["API"], "max_width": fetcher["THUMB_WIDTH"], "images": images}
    manifest_path = tmp_path / "manifests/external_images.json"
    manifest_path.parent.mkdir()
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
    verify = fetcher["verify_manifest"]
    assert verify(loaded, tmp_path) == images
    loaded["images"][-1]["category"] = "bare_face"
    with pytest.raises(ValueError, match="categories"):
        verify(loaded, tmp_path)
    (tmp_path / images[0]["image_path"]).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="SHA-256"):
        verify(manifest, tmp_path)


def test_acquired_external_manifest(fetcher):
    manifest = ROOT / "manifests/external_images.json"
    if not manifest.exists() or not (ROOT / "data/external/images").is_dir():
        pytest.skip("Wikimedia external suite images have not been acquired locally yet")
    fetcher["verify_manifest"](json.loads(manifest.read_text(encoding="utf-8")), ROOT)
