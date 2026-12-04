"""Render the report's tables and numeric macros from the experiment manifests."""

import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFESTS = ROOT / "manifests"
EXPORT = ROOT / "outputs" / "kaggle_output" / "export"
TABLES = ROOT / "report" / "tables"

SPLITS = ("train", "val", "test")
LABELS = {
    "with_mask": r"\Mask",
    "without_mask": r"\NoMask",
    "mask_weared_incorrect": r"\BadMask",
    "background": "Nền",
}
SIZE_LABELS = (r"$<0{,}1$\%", r"$0{,}1$--$<0{,}5$\%", r"$\geq 0{,}5$\%")
EXTERNAL_LABELS = {
    "masked_portrait": "Đeo đúng, cận cảnh",
    "masked_medium": "Đeo đúng, trung cảnh",
    "bare_conversation": "Hai người trò chuyện",
    "bare_portrait": "Mặt trần, cận cảnh",
    "masked_street": "Đường phố",
    "masked_commuters": "Nhóm hành khách",
    "mask_on_chin": "Khẩu trang dưới cằm",
    "sunglasses": "Kính râm và tay che mặt",
    "mask_without_people": "Khẩu trang trên bàn",
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def tex(value):
    replacements = {
        "\\": r"\textbackslash{}", "{": r"\{", "}": r"\}", "&": r"\&",
        "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "^": r"\textasciicircum{}",
        "~": r"\textasciitilde{}",
    }
    return "".join(replacements.get(char, char) for char in str(value))


def number(value, places=0):
    return f"{value:,.{places}f}".replace(",", r"\,").replace(".", "{,}")


def percent(value, places=1):
    return number(100 * value, places)


def tabular(columns, headings, rows):
    row_end = " " + r"\\"
    return "\n".join([
        rf"\begin{{tabular}}{{{columns}}}", r"\toprule",
        " & ".join(headings) + row_end, r"\midrule",
        *(" & ".join(map(str, row)) + row_end for row in rows),
        r"\bottomrule", r"\end{tabular}",
    ])


def dataset_table(data):
    entries = [
        ("Ảnh", "images", None), ("Hộp giới hạn", "objects", None),
        ("Nhóm ảnh", "groups", None), ("Nhóm có nhiều ảnh", "multi_image_groups", None),
        ("Hộp cắt biên", "clipped_boxes", None),
        (r"\Mask", "boxes_by_raw_label", "with_mask"),
        (r"\NoMask{} (mặt trần)", "boxes_by_raw_label", "without_mask"),
        (r"\BadMask", "boxes_by_raw_label", "mask_weared_incorrect"),
        (r"\NoMask{} (sau gộp)", "boxes_by_target_class", "without_mask"),
        *[(label, "boxes_by_size_bin", key) for label, key in zip(
            (f"Hộp {area}" for area in SIZE_LABELS), ("tiny", "small", "medium_large"),
        )],
        *[(f"Ảnh có {label} mặt", "images_by_crowd_bin", key)
          for label, key in ((r"$1$--$5$", "1-5"), (r"$6$--$20$", "6-20"), (r"$>20$", ">20"))],
    ]
    splits = [data["splits"][split] for split in SPLITS] + [data["totals"]]
    rows = [(name, *(number(d[metric] if key is None else d[metric][key]) for d in splits))
            for name, metric, key in entries]
    return tabular("@{}lrrrr@{}", ("Thống kê", *SPLITS, "Tổng"), rows)


def training_table(config, gpu, seconds, best_epoch):
    def setting(key, places=0):
        value = config[key]
        if isinstance(value, bool):
            return "Có" if value else "Không"
        return tex(value) if isinstance(value, str) else number(value, places)

    rows = [
        ("Khởi tạo", rf"\texttt{{{setting('model')}}} (pretrained)",
         "Tăng cường Mosaic", setting("mosaic", 2)),
        (r"\texttt{imgsz}", setting("imgsz"), r"\texttt{close\_mosaic}", setting("close_mosaic")),
        (r"\texttt{epochs} / \texttt{patience}", f"{setting('epochs')} / {setting('patience')}",
         r"\texttt{cos\_lr}", setting("cos_lr")),
        ("Batch / optimizer", f"{setting('batch')} / {setting('optimizer')}",
         "Lật ngang / scale", f"{setting('fliplr', 2)} / {setting('scale', 2)}"),
        ("Seed / AMP", f"{setting('seed')} / {setting('amp')}",
         r"\texttt{max\_det} mỗi ảnh", setting("max_det")),
        ("GPU Kaggle", tex(gpu), "Thời gian (giây) / epoch tốt nhất",
         f"{number(seconds, 2)} / {number(best_epoch)}"),
    ]
    return tabular("@{}ll ll@{}", ("Thiết lập", "Giá trị", "Thiết lập", "Giá trị"), rows)


def official_table(evaluation):
    rows = []
    keys = ("precision", "recall", "mAP50", "mAP50_95")
    for split in ("val", "test"):
        metrics = evaluation["official_metrics"][split]
        for label, scope in [("Tổng thể", metrics), *(
            (LABELS[key], value) for key, value in metrics["per_class"].items()
        )]:
            rows.append((split, label, *(percent(scope[key], 2) for key in keys)))
    return tabular("@{}llrrrr@{}", (
        "Tập", "Lớp", "Precision", "Recall", "AP/mAP@0.5", "AP/mAP@0.5:0.95",
    ), rows)


def operating_table(evaluation):
    rows = []
    for split in ("val", "test"):
        metrics = evaluation["operating_point"][split]
        rows.append((split, *(metrics[key] for key in ("TP", "FP", "FN")),
                     percent(metrics["macro_f1"], 2)))
    return tabular("@{}lrrrr@{}", ("Tập", "TP", "FP", "FN", r"Macro-F1 (\%)"), rows)


def confusion_table(evaluation):
    matrix = evaluation["operating_point"]["test"]["confusion_matrix"]
    labels = [LABELS[label] for label in matrix["labels"]]
    return tabular("@{}lrrr@{}", (r"GT $\backslash$ Dự đoán", *labels),
                   [(label, *row) for label, row in zip(labels, matrix["counts"])])


def subgroup_table(evaluation):
    groups = evaluation["test_subgroups"]
    entries = (
        ("by_raw_label", zip(("with_mask", "without_mask", "mask_weared_incorrect"),
                             ("Đeo đúng", "Mặt trần", "Đeo sai quy cách"))),
        ("by_size_bin", zip(("tiny", "small", "medium_large"), SIZE_LABELS)),
        ("by_crowd_bin", zip(("1-5", "6-20", ">20"),
                            (r"$1$--$5$ mặt", r"$6$--$20$ mặt", r"$>20$ mặt"))),
    )
    rows = []
    for group, labels in entries:
        for key, label in labels:
            stats = groups[group][key]
            rows.append((label, stats["count"], stats["TP"], stats["CLASS_CONFUSION"],
                         stats["LOCALIZATION_ERROR"], stats["FALSE_NEGATIVE"],
                         percent(stats["detection_recall"]), percent(stats["class_correct_recall"]),
                         percent(stats["class_confusion_rate"])))
    return tabular("@{}lrrrrrrrr@{}", (
        "Nhóm con", "GT", "TP", "Nhầm", "Lệch", "Sót",
        r"$R_{\mathrm{det}}$", r"$R_{\mathrm{cls}}$", r"$E_{\mathrm{cls}}$",
    ), rows)


def external_table(images):
    rows = []
    for record in images:
        rate = record["compliance_rate"]
        author = record["author"].removeprefix("https://www.").removesuffix("/")
        credit = (rf"\href{{{tex(record['source_url'])}}}{{{tex(author)}}} "
                  rf"(\href{{{tex(record['license_url'])}}}{{{tex(record['license'])}}})")
        rows.append((EXTERNAL_LABELS[record["image_id"]], *(
            record["counts"][key] for key in ("with_mask", "without_mask")
        ), "--" if rate is None else percent(rate), credit))
    return tabular("@{}lrrrl@{}", (
        "Tình huống", "Đeo đúng", "Không/đeo sai", r"Tỷ lệ (\%)", "Tác giả và giấy phép",
    ), rows)


def report_facts(data, audit, run, evaluation, catalog, external):
    totals = data["totals"]
    subgroup = evaluation["test_subgroups"]
    history = run["history"]
    counts = Counter(event["type"] for event in catalog["events"])
    test_images = {record["image_id"]: record for record in evaluation["test_images"]}
    external_images = {record["image_id"]: record for record in external["images"]}

    def example(suffix, kind, size=None):
        event, = (e for e in catalog["events"]
                  if e["image_id"] == f"maksssksksss{suffix}" and e["type"] == kind
                  and (size is None or (e["box_w_px"], e["box_h_px"]) == size))
        return event

    tiny = example(518, "FALSE_NEGATIVE", (8, 9))
    wrong = example(253, "CLASS_CONFUSION")
    profile = example(453, "FALSE_NEGATIVE", (14, 12))
    threshold = example(523, "FALSE_NEGATIVE")
    unlabeled = example(53, "FALSE_POSITIVE")
    drift = example(349, "LOCALIZATION_ERROR")

    def dimensions(event):
        return (r"\ensuremath{" + number(event["box_w_px"]) + r"\times "
                + number(event["box_h_px"]) + "}")

    def example_id(event):
        return event["image_id"].removeprefix("maksssksksss")

    def rate(value, places=1):
        return percent(value, places) + r"\%"

    op = evaluation["operating_point"]
    official = evaluation["official_metrics"]
    confs = evaluation["threshold_selection"]["candidate_confs"]
    facts = {
        "ModelName": tex(evaluation["model_name"]),
        "ImageCount": number(data["raw_images"]),
        "XmlCount": number(data["raw_annotations"]),
        "BoxCount": number(data["raw_objects"]),
        "KeptRate": rate(totals["images"] / data["raw_images"], 0),
        "ExactPairs": number(data["exact_duplicate_groups"]),
        "NearPairs": number(data["near_duplicate_groups"]),
        "MultiGroups": number(totals["multi_image_groups"]),
        "ClipCount": number(data["clipped_boxes_logged"]),
        "SplitRatios": "/".join(percent(data["split_ratios"][key], 0) for key in SPLITS),
        "SplitImages": "/".join(number(data["splits"][key]["images"]) for key in SPLITS),
        "HashHamming": number(audit["near_duplicate_policy"]["max_hamming_distance"]),
        "HashAspect": rate(audit["near_duplicate_policy"]["max_aspect_ratio_difference"], 0),
        "MaskShare": rate(totals["boxes_by_raw_label"]["with_mask"] / totals["objects"]),
        "ImproperShare": rate(totals["boxes_by_raw_label"]["mask_weared_incorrect"] / totals["objects"]),
        "MedianFaces": number(totals["faces_per_image"]["median"]),
        "MaxFaces": number(totals["faces_per_image"]["max"]),
        "InputSize": number(evaluation["imgsz"]),
        "BestEpoch": number(evaluation["best_epoch"]),
        "FirstEpoch": number(history["first"]["epoch"]),
        "FinalEpoch": number(history["final"]["epoch"]),
        "FirstValAP": rate(history["first"]["val_map50_95"], 2),
        "BestValAP": rate(history["best"]["val_map50_95"], 2),
        "FinalValAP": rate(history["final"]["val_map50_95"], 2),
        "FirstClassLoss": number(history["first"]["class_loss"], 3),
        "FinalClassLoss": number(history["final"]["class_loss"], 3),
        "ChosenConf": number(evaluation["conf_opt"], 3),
        "RawConf": number(evaluation["raw_conf"], 2),
        "MinConf": number(confs[0], 2),
        "MaxConf": number(confs[-1], 2),
        "StepConf": number(confs[1] - confs[0], 3),
        "MatchIoU": number(evaluation["match_iou"], 2),
        "LowIoU": number(evaluation["low_iou"], 2),
        "NmsIoU": number(evaluation["nms_iou"], 2),
        "ValFone": rate(op["val"]["macro_f1"], 2),
        "TestFone": rate(op["test"]["macro_f1"], 2),
        "TestBoxCount": number(op["test"]["box_count"]),
        "TestAP": rate(official["test"]["mAP50"], 2),
        "TestStrictAP": rate(official["test"]["mAP50_95"], 2),
        "TestClassAPGap": percent(official["test"]["per_class"]["with_mask"]["mAP50"]
                                  - official["test"]["per_class"]["without_mask"]["mAP50"], 2),
        "CpuMean": number(evaluation["cpu_latency_ms_mean"], 1),
        "CpuMedian": number(evaluation["cpu_latency_ms_median"], 1),
        "CpuImages": number(evaluation["cpu_benchmark_images"]),
        "CpuWarmups": number(evaluation["cpu_benchmark_warmups"]),
        "TinyRecall": rate(subgroup["by_size_bin"]["tiny"]["detection_recall"]),
        "TinyLocCount": number(subgroup["by_size_bin"]["tiny"]["LOCALIZATION_ERROR"]),
        "LargeRecall": rate(subgroup["by_size_bin"]["medium_large"]["detection_recall"]),
        "CrowdRecall": rate(subgroup["by_crowd_bin"][">20"]["detection_recall"]),
        "CrowdCorrectRecall": rate(subgroup["by_crowd_bin"][">20"]["class_correct_recall"]),
        "CrowdImages": number(data["splits"]["test"]["images_by_crowd_bin"][">20"]),
        "ImproperConfusion": rate(subgroup["by_raw_label"]["mask_weared_incorrect"]["class_confusion_rate"]),
        "ImproperCount": number(subgroup["by_raw_label"]["mask_weared_incorrect"]["count"]),
        "ImproperErrors": number(subgroup["by_raw_label"]["mask_weared_incorrect"]["CLASS_CONFUSION"]),
        "UnmatchedPredictionCount": number(counts["FALSE_POSITIVE"]),
        "LocalizationCount": number(counts["LOCALIZATION_ERROR"]),
        "CandidateCount": number(sum(e["subthreshold_candidate_conf"] is not None for e in catalog["events"])),
        "MissCount": number(counts["FALSE_NEGATIVE"]),
        "CaseTiny": example_id(tiny), "TinyPixels": dimensions(tiny),
        "TinyCrowd": number(tiny["crowd_count"]),
        "CaseImproper": example_id(wrong), "ImproperScore": number(wrong["conf"], 3),
        "ImproperIoU": number(wrong["iou"], 3),
        "CaseProfile": example_id(profile), "ProfilePixels": dimensions(profile),
        "CaseThreshold": example_id(threshold), "ThresholdPixels": dimensions(threshold),
        "BelowThreshold": number(threshold["subthreshold_candidate_conf"], 3),
        "CaseUnlabeled": example_id(unlabeled), "UnlabeledScore": number(unlabeled["conf"], 3),
        "CaseDrift": example_id(drift), "DriftIoU": number(drift["iou"], 3),
        "CrowdPred": number(len(test_images[tiny["image_id"]]["pred_boxes"])),
        "ExternalImages": number(len(external_images)),
        "ExternalBoxes": number(sum(r["total_detections"] for r in external_images.values())),
        "ExternalChinScore": number(external_images["mask_on_chin"]["pred_boxes"][0]["conf"], 2),
        "ExternalMaskBoxes": number(external_images["mask_without_people"]["total_detections"]),
    }
    return "\n".join(rf"\newcommand{{\{name}}}{{{value}}}" for name, value in facts.items())


def render_tables():
    data = read_json(MANIFESTS / "dataset_summary.json")
    audit = read_json(MANIFESTS / "duplicates_audit.json")
    run = read_json(MANIFESTS / "training_run.json")
    evaluation = read_json(MANIFESTS / "evaluation_summary.json")
    catalog = read_json(MANIFESTS / "error_catalog.json")
    external = read_json(MANIFESTS / "external_eval.json")

    for source in (catalog, external):
        for key in ("weight_sha256", "conf_opt"):
            if source[key] != evaluation[key]:
                raise ValueError(f"Report sources disagree on {key}")
    if run["history"]["best"]["epoch"] != evaluation["best_epoch"]:
        raise ValueError("Training history and evaluation disagree on best epoch")

    # The evaluation manifest preserves these fields for checkouts without the Kaggle export.
    recorded_timing = {
        "gpu": evaluation["kaggle_gpu"], "training_wall_seconds": evaluation["kaggle_train_seconds"],
    }
    timing_path = EXPORT / "training_time.json"
    timing = read_json(timing_path) if timing_path.is_file() else recorded_timing
    if any(timing[key] != value for key, value in recorded_timing.items()):
        raise ValueError("Kaggle export and evaluation manifest disagree on GPU or training time")

    return {
        "facts.tex": report_facts(data, audit, run, evaluation, catalog, external),
        "dataset.tex": dataset_table(data),
        "training.tex": training_table(run["config"], timing["gpu"], timing["training_wall_seconds"],
                                       evaluation["best_epoch"]),
        "official_metrics.tex": official_table(evaluation),
        "operating_point.tex": operating_table(evaluation),
        "confusion.tex": confusion_table(evaluation),
        "subgroups.tex": subgroup_table(evaluation),
        "external.tex": external_table(external["images"]),
    }


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    for name, body in render_tables().items():
        (TABLES / name).write_text(
            "% Generated by scripts/make_report_tables.py. Do not edit.\n" + body + "\n",
            encoding="utf-8",
        )
    print(f"Generated LaTeX report tables in {TABLES}")


if __name__ == "__main__":
    main()
