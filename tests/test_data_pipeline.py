import csv
import json
import math
from collections import Counter, defaultdict
from hashlib import md5
from itertools import combinations
from pathlib import Path
from xml.etree import ElementTree

import pytest
import yaml

from maskdet.data import (
    SPLITS,
    Annotation,
    ImageRecord,
    audit_exact_duplicates,
    clip_box,
    crowd_bin,
    group_duplicates,
    size_bin,
    stratified_group_split,
    voc_to_yolo,
    yolo_to_voc,
)

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
DATASET = ROOT / "data/processed/yolo_mask_det"
MANIFESTS = ROOT / "manifests"
CLASS_IDS = {"with_mask": 0, "without_mask": 1, "mask_weared_incorrect": 1}
RAW_COUNTS = {"with_mask": 3232, "without_mask": 717, "mask_weared_incorrect": 123}
IMAGE_COUNT = 853
BOX_COUNT = 4072
COORDINATES = ("xmin", "ymin", "xmax", "ymax")


def read_json(name):
    return json.loads((MANIFESTS / name).read_text(encoding="utf-8"))


@pytest.mark.parametrize(("original", "size", "clipped", "expected"), [
    ((-7, -2, 401, 313), (400, 300), (0, 0, 400, 300), (0.5, 0.5, 1, 1)),
    ((1, 1, 2, 2), (400, 200), (1, 1, 2, 2), (0.00375, 0.0075, 0.0025, 0.005)),
    ((359.5, 2, 401, 42), (400, 200), (359.5, 2, 400, 42), (0.949375, 0.11, 0.10125, 0.2)),
])
def test_clip_and_voc_yolo_round_trip(original, size, clipped, expected):
    clipped_box = clip_box(original, *size)
    assert clipped_box == clipped
    assert all(isinstance(coordinate, float) for coordinate in clipped_box)
    normalized = voc_to_yolo(original, *size)
    assert normalized == pytest.approx(expected)
    assert yolo_to_voc(normalized, *size) == pytest.approx(clipped, abs=1e-10)


@pytest.mark.parametrize("box", [
    (-10, 10, -1, 20), (399.5, 10, 401, 20), (5, 199.1, 10, 210), (20, 10, 10, 20),
])
def test_conversion_rejects_degenerate_boxes(box):
    with pytest.raises(ValueError, match="shorter than one pixel"):
        voc_to_yolo(box, 400, 200)


def test_size_and_crowd_bin_boundaries():
    policy = yaml.safe_load((ROOT / "configs/dataset_policy.yaml").read_text(encoding="utf-8"))
    assert [size_bin(area, policy["size_bins"]) for area in (0.00099, 0.001, 0.00499, 0.005)] == [
        "tiny", "small", "small", "medium_large",
    ]
    assert [crowd_bin(count, policy["crowd_bins"]) for count in (1, 5, 6, 20, 21)] == [
        "1-5", "1-5", "6-20", "6-20", ">20",
    ]


def test_exact_duplicate_audit_prefers_valid_annotations_as_comparison_reference():
    a = ImageRecord(Path("maksssksksss1.png"), 100, 100, "same", (
        Annotation(0, "with_mask", (80, 20, 101, 35)),
    ))
    b = ImageRecord(Path("maksssksksss2.png"), 100, 100, "same", (
        Annotation(0, "with_mask", (80, 20, 100, 35)),
    ))
    entry, = audit_exact_duplicates([a, b], {a.image_id: a.image_id, b.image_id: a.image_id})
    assert entry["group_id"] == a.image_id
    assert entry["canonical_id"] == b.image_id
    assert [member["out_of_bounds_count"] for member in entry["members"]] == [0, 1]
    assert entry["comparisons"][0]["matched_boxes"][0]["delta_xyxy"] == [0, 0, 1, 0]


def test_combined_duplicate_components_are_transitive_and_aspect_cutoff_is_strict(monkeypatch):
    records = [
        ImageRecord(Path(f"maksssksksss{idx}.png"), width, 100, checksum, ())
        for idx, (width, checksum) in enumerate(((100, "same"), (100, "same"), (100, "b"), (105, "c")))
    ]
    hashes = dict(zip((record.path for record in records), (0, 0xfff, 0xff0, 0xff0)))
    monkeypatch.setattr("maskdet.data.dhash", hashes.__getitem__)
    groups, _, audit = group_duplicates(records, 4, 0.05)
    assert list(groups.values()) == ["maksssksksss0"] * 3 + ["maksssksksss3"]
    entry, = audit
    assert entry["image_ids"] == [record.image_id for record in records[:3]]
    edge, = entry["edges"]
    assert edge["image_ids"] == [records[1].image_id, records[2].image_id]
    assert edge["hamming_distance"] == 4


@pytest.fixture(scope="module")
def splits():
    return read_json("splits.json")


@pytest.mark.skipif(
    not (DATASET / "dataset.yaml").is_file() or not (RAW / "images").is_dir(),
    reason="Requires local raw and prepared dataset under data/",
)
def test_split_integrity_and_portable_dataset_config(splits):
    membership = splits["splits"]
    groups = splits["group_mapping"]
    metadata = splits["image_metadata"]
    assert splits["seed"] == 406
    assert splits["split_ratios"] == {"train": 0.70, "val": 0.15, "test": 0.15}
    assert list(membership) == list(SPLITS)
    assert [len(membership[split]) for split in SPLITS] == [597, 128, 128]
    expected_stems = {f"maksssksksss{idx}" for idx in range(IMAGE_COUNT)}

    config = yaml.safe_load((DATASET / "dataset.yaml").read_text(encoding="utf-8"))
    assert config["nc"] == 2
    assert config["names"] == {0: "with_mask", 1: "without_mask"}
    assert "path" not in config
    hashes_by_split, groups_by_split = {}, {}
    for split, stems in membership.items():
        assert config[split] == f"images/{split}"
        images = {path.stem: path for path in (DATASET / config[split]).glob("*.png")}
        labels = {path.stem for path in (DATASET / "labels" / split).glob("*.txt")}
        assert images.keys() == labels == set(stems)
        hashes = {}
        for stem, path in images.items():
            contents = path.read_bytes()
            assert contents == (RAW / "images" / path.name).read_bytes()
            hashes[stem] = md5(contents, usedforsecurity=False).hexdigest()
        assert hashes == {stem: metadata[stem]["md5"] for stem in stems}
        hashes_by_split[split] = set(hashes.values())
        groups_by_split[split] = {groups[stem] for stem in stems}
    assert set(groups) == set(metadata) == set().union(*map(set, membership.values())) == expected_stems
    for a, b in combinations(SPLITS, 2):
        assert hashes_by_split[a].isdisjoint(hashes_by_split[b])
        assert groups_by_split[a].isdisjoint(groups_by_split[b])


def test_multi_image_groups_are_proportionally_split(splits):
    groups = splits["group_mapping"]
    policy = yaml.safe_load((ROOT / "configs/dataset_policy.yaml").read_text(encoding="utf-8"))
    objects = {stem: [] for stem in groups}
    with (MANIFESTS / "objects_manifest.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            row["target_class_id"] = int(row["target_class_id"])
            objects[row["image_id"]].append(row)

    assignments = stratified_group_split(objects, groups, policy)
    group_sizes = Counter(groups.values())
    multi_image_groups = {group_id for group_id, size in group_sizes.items() if size >= 2}
    group_assignments = {
        (group_id, assignments[stem]) for stem, group_id in groups.items()
        if group_id in multi_image_groups
    }
    total = len(multi_image_groups)
    counts = Counter(split for _, split in group_assignments)
    summary = read_json("dataset_summary.json")
    assert total == summary["totals"]["multi_image_groups"] == 13
    assert all(counts[split] == summary["splits"][split]["multi_image_groups"] for split in SPLITS)
    assert sum(counts.values()) == total
    assert counts["train"] * 2 >= total
    for split in ("val", "test"):
        assert 1 <= counts[split] <= 2
    assert assignments == {
        stem: split for split, stems in splits["splits"].items() for stem in stems
    }


def test_duplicate_and_clipping_audits(splits):
    audit = read_json("duplicates_audit.json")
    assert audit["policy"] == "retain_all_group_by_similarity"
    groups = splits["group_mapping"]
    metadata = splits["image_metadata"]
    exact = audit["exact_duplicate_groups"]
    expected_pairs = [(13, 737), (146, 219), (410, 428), (653, 775), (656, 690)]
    assert len(exact) == len(expected_pairs)
    for entry, (reference, duplicate) in zip(exact, expected_pairs):
        a, b = f"maksssksksss{reference}", f"maksssksksss{duplicate}"
        assert entry["canonical_id"] == a
        assert [member["image_id"] for member in entry["members"]] == [a, b]
        assert metadata[a]["md5"] == metadata[b]["md5"] == entry["md5"]
        assert groups[a] == groups[b] == entry["group_id"]
        comparison, = entry["comparisons"]
        assert len(comparison["matched_boxes"]) == entry["members"][0]["object_count"]
        assert not comparison["unmatched_canonical_boxes"] and not comparison["unmatched_duplicate_boxes"]
        for match in comparison["matched_boxes"]:
            a, b = match["canonical"]["bbox_xyxy"], match["duplicate"]["bbox_xyxy"]
            assert match["delta_xyxy"] == [new - old for old, new in zip(a, b)]

    near = audit["near_duplicate_groups"]
    edges = {
        frozenset(edge["image_ids"])
        for group in near for edge in group["edges"]
    }
    assert len(near) == len(edges) == 8
    for group in near:
        assert {groups[stem] for stem in group["image_ids"]} == {group["group_id"]}
    near_features = [
        (stem, int(entry["dhash"], 16), entry["width"], entry["height"])
        for stem, entry in metadata.items()
    ]
    expected_edges = set()
    for (a, hash_a, w_a, h_a), (b, hash_b, w_b, h_b) in combinations(near_features, 2):
        wider, narrower = sorted((w_a * h_b, w_b * h_a), reverse=True)
        if (hash_a ^ hash_b).bit_count() <= 4 and (wider - narrower) * 20 < narrower:
            assert groups[a] == groups[b]
            if metadata[a]["md5"] != metadata[b]["md5"]:
                expected_edges.add(frozenset((a, b)))
    assert edges == expected_edges

    clipping = read_json("clipped_boxes.json")
    assert clipping["clipped_count"] == len(clipping["clipped_boxes"]) == 12
    assert clipping["rejected_count"] == 0
    for row in clipping["clipped_boxes"]:
        expected = row["clipped_bbox_xyxy"]
        assert expected != row["original_bbox_xyxy"]
        assert clip_box(row["original_bbox_xyxy"], row["img_w"], row["img_h"]) == tuple(expected)


@pytest.mark.skipif(
    not (DATASET / "labels").is_dir() or not (RAW / "annotations").is_dir(),
    reason="Requires local raw and prepared dataset under data/",
)
def test_yolo_labels_match_manifest_and_strata(splits):
    summary = read_json("dataset_summary.json")
    assert summary["raw_images"] == summary["raw_annotations"] == summary["verified_png_dimensions"] == IMAGE_COUNT
    assert summary["totals"]["images"] == IMAGE_COUNT
    assert summary["exact_duplicate_images_removed"] == 0
    policy = yaml.safe_load((ROOT / "configs/dataset_policy.yaml").read_text(encoding="utf-8"))
    with (MANIFESTS / "objects_manifest.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    by_image = defaultdict(list)
    for row in rows:
        by_image[row["image_id"]].append(row)
    assert by_image.keys() == splits["image_metadata"].keys()
    clipping = read_json("clipped_boxes.json")["clipped_boxes"]
    assert {(row["image_id"], int(row["obj_idx"])) for row in rows if row["was_clipped"] == "True"} == {
        (row["image_id"], row["obj_idx"]) for row in clipping
    }

    label_lines = 0
    all_counts = Counter()
    for split, stems in splits["splits"].items():
        subgroup_images = defaultdict(set)
        split_counts = Counter()
        sizes, crowds = Counter(), Counter()
        for stem in stems:
            labels = (DATASET / "labels" / split / f"{stem}.txt").read_text(encoding="utf-8").splitlines()
            objects = by_image[stem]
            raw_objects = ElementTree.parse(RAW / "annotations" / f"{stem}.xml").findall("object")
            assert len(labels) == len(objects) == len(raw_objects)
            label_lines += len(labels)
            crowds[crowd_bin(len(labels), policy["crowd_bins"])] += 1
            for idx, (line, row, original) in enumerate(zip(labels, objects, raw_objects)):
                class_id, *coords = line.split()
                label = row["raw_label"]
                assert int(row["obj_idx"]) == idx
                assert label == original.findtext("name")
                assert int(class_id) == int(row["target_class_id"]) == CLASS_IDS[label]
                assert row["target_class_name"] == ("with_mask", "without_mask")[int(class_id)]
                assert row["split"] == split
                assert row["group_id"] == splits["group_mapping"][stem]
                assert row["md5"] == splits["image_metadata"][stem]["md5"]
                normalized = tuple(map(float, coords))
                assert len(normalized) == 4
                assert all(math.isfinite(value) and 0 <= value <= 1 for value in normalized)
                assert normalized[2] > 0 and normalized[3] > 0
                assert normalized == pytest.approx(tuple(float(row[key]) for key in ("cx", "cy", "bw", "bh")),
                                                   abs=5.1e-11, rel=0)
                size = int(row["img_w"]), int(row["img_h"])
                raw_box = tuple(float(original.findtext(f"bndbox/{key}")) for key in COORDINATES)
                assert raw_box == tuple(float(row[f"orig_{key}"]) for key in COORDINATES)
                bbox = tuple(float(row[key]) for key in COORDINATES)
                assert bbox == clip_box(raw_box, *size)
                assert yolo_to_voc(normalized, *size) == pytest.approx(bbox, abs=max(size) * 1e-9, rel=0)
                assert 0 <= bbox[0] <= bbox[2] - 1 <= size[0] - 1
                assert 0 <= bbox[1] <= bbox[3] - 1 <= size[1] - 1
                subgroup_images[label].add(stem)
                split_counts[label] += 1
                sizes[row["size_bin"]] += 1
        counts = summary["splits"][split]
        assert len(stems) == counts["images"]
        assert sum(split_counts.values()) == counts["objects"]
        assert split_counts == counts["boxes_by_raw_label"]
        assert {label: len(stems) for label, stems in subgroup_images.items()} == counts["images_by_raw_label"]
        assert subgroup_images["without_mask"] and subgroup_images["mask_weared_incorrect"]
        assert crowds[">20"] > 0
        for label, images in subgroup_images.items():
            fraction = summary["totals"]["images_by_raw_label"][label] / IMAGE_COUNT
            assert len(images) / len(stems) == pytest.approx(fraction, abs=0.01)
        for key, observed, split_total, dataset_total in (
            ("boxes_by_size_bin", sizes, counts["objects"], BOX_COUNT),
            ("images_by_crowd_bin", crowds, len(stems), IMAGE_COUNT),
        ):
            for bin_name, total in summary["totals"][key].items():
                assert observed[bin_name] == counts[key][bin_name]
                assert observed[bin_name] / split_total == pytest.approx(total / dataset_total, abs=0.01)
        class_one_fraction = (split_counts["without_mask"] + split_counts["mask_weared_incorrect"])
        assert class_one_fraction / counts["objects"] == pytest.approx(840 / BOX_COUNT, abs=0.01)
        all_counts.update(split_counts)
    assert all_counts == RAW_COUNTS
    assert label_lines == len(rows) == summary["totals"]["objects"] == summary["raw_objects"] == BOX_COUNT
