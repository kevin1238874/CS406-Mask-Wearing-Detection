"""Audit Pascal VOC annotations and prepare a leak-resistant YOLO dataset."""

from __future__ import annotations

import csv
import json
import math
import re
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import md5
from itertools import combinations
from os import walk
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

import numpy as np
import yaml
from PIL import Image

Box = tuple[float, float, float, float]
SPLITS = ("train", "val", "test")
COORDINATES = ("xmin", "ymin", "xmax", "ymax")
YOLO_COORDINATES = ("cx", "cy", "bw", "bh")
MANIFEST_FIELDS = (
    "image_id", "split", "group_id", "obj_idx", "raw_label", "target_class_id",
    "target_class_name", "img_w", "img_h", *COORDINATES, "was_clipped",
    *YOLO_COORDINATES, "rel_area", "size_bin", "md5",
    "orig_xmin", "orig_ymin", "orig_xmax", "orig_ymax",
)


@dataclass(frozen=True)
class Annotation:
    obj_idx: int
    raw_label: str
    box: Box


@dataclass(frozen=True)
class ImageRecord:
    path: Path
    width: int
    height: int
    md5: str
    annotations: tuple[Annotation, ...]

    @property
    def image_id(self) -> str:
        return self.path.stem

    @property
    def clipped_indices(self) -> list[int]:
        return [
            obj.obj_idx for obj in self.annotations
            if clip_box(obj.box, self.width, self.height) != obj.box
        ]


def clip_box(box: Box, width: int, height: int) -> Box:
    """Clip continuous VOC edge coordinates to the decoded image bounds."""
    xmin, ymin, xmax, ymax = map(float, box)
    max_x, max_y = float(width), float(height)
    return (
        min(max(xmin, 0.0), max_x),
        min(max(ymin, 0.0), max_y),
        min(max(xmax, 0.0), max_x),
        min(max(ymax, 0.0), max_y),
    )


def voc_to_yolo(box: Box, width: int, height: int) -> Box:
    """Clip and normalize a box, rejecting any side shorter than one pixel."""
    xmin, ymin, xmax, ymax = clip_box(box, width, height)
    if xmax - xmin < 1.0 or ymax - ymin < 1.0:
        raise ValueError("Clipped bounding box has a side shorter than one pixel")
    return (
        (xmin + xmax) / (2 * width),
        (ymin + ymax) / (2 * height),
        (xmax - xmin) / width,
        (ymax - ymin) / height,
    )


def yolo_to_voc(box: Box, width: int, height: int) -> Box:
    """Convert normalized center/size to continuous pixel edges."""
    cx, cy, bw, bh = box
    return (
        (cx - bw / 2) * width,
        (cy - bh / 2) * height,
        (cx + bw / 2) * width,
        (cy + bh / 2) * height,
    )


def image_index(image_id: str) -> int:
    match = re.fullmatch(r"maksssksksss(\d+)", image_id)
    if match is None:
        raise ValueError(f"Expected a maksssksksss<N> image stem, got {image_id!r}")
    return int(match[1])


def read_dataset(raw_dir: Path, class_mapping: dict[str, int]) -> list[ImageRecord]:
    images = {path.stem: path for path in (raw_dir / "images").glob("*.png")}
    xmls = {path.stem: path for path in (raw_dir / "annotations").glob("*.xml")}
    if not images or images.keys() != xmls.keys():
        raise ValueError(
            f"Unpaired or missing inputs. PNG only: {sorted(images.keys() - xmls.keys())}; "
            f"XML only: {sorted(xmls.keys() - images.keys())}"
        )
    records = []
    for image_id in sorted(images, key=image_index):
        path = images[image_id]
        xml = ElementTree.parse(xmls[image_id]).getroot()
        with Image.open(path) as image:
            width, height = image.size
            if image.format != "PNG":
                raise ValueError(f"Expected a PNG at {path}")
            image.verify()
        xml_size = int(xml.findtext("size/width")), int(xml.findtext("size/height"))
        if (width, height) != xml_size or path.name != xml.findtext("filename"):
            raise ValueError(f"PNG name or dimensions do not match {xmls[image_id]}")
        annotations = []
        for idx, obj in enumerate(xml.findall("object")):
            label = obj.findtext("name")
            if label not in class_mapping:
                raise ValueError(f"Unmapped class {label!r} in {xmls[image_id]}")
            box = tuple(float(obj.findtext(f"bndbox/{coord}", "nan")) for coord in COORDINATES)
            if not all(math.isfinite(coord) for coord in box):
                raise ValueError(f"Missing or invalid bounding box {idx} in {xmls[image_id]}")
            annotations.append(Annotation(idx, label, box))
        checksum = md5(path.read_bytes(), usedforsecurity=False).hexdigest()
        records.append(ImageRecord(path, width, height, checksum, tuple(annotations)))
    return records


def box_iou(a: Box, b: Box) -> float:
    intersection = (
        max(0, min(a[2], b[2]) - max(a[0], b[0]))
        * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    )
    if not intersection:
        return 0.0
    return intersection / (
        (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    )


def compare_annotations(canonical: ImageRecord, duplicate: ImageRecord) -> dict:
    # Match faces by geometry so XML reordering does not inflate coordinate differences.
    candidates = [
        (box_iou(a.box, b.box), a.obj_idx, b.obj_idx)
        for a in canonical.annotations for b in duplicate.annotations
    ]
    matched_a, matched_b, matches = set(), set(), []
    for iou, i, j in sorted(candidates, key=lambda pair: (-pair[0], pair[1], pair[2])):
        if iou <= 0:
            break
        if i in matched_a or j in matched_b:
            continue
        a, b = canonical.annotations[i], duplicate.annotations[j]
        matched_a.add(i)
        matched_b.add(j)
        matches.append({
            "canonical": {"obj_idx": i, "raw_label": a.raw_label, "bbox_xyxy": a.box},
            "duplicate": {"obj_idx": j, "raw_label": b.raw_label, "bbox_xyxy": b.box},
            "delta_xyxy": [right - left for left, right in zip(a.box, b.box)],
            "iou": iou,
        })
    return {
        "canonical_id": canonical.image_id,
        "duplicate_id": duplicate.image_id,
        "matched_boxes": sorted(matches, key=lambda match: match["canonical"]["obj_idx"]),
        "unmatched_canonical_boxes": [
            {"obj_idx": obj.obj_idx, "raw_label": obj.raw_label, "bbox_xyxy": obj.box}
            for obj in canonical.annotations if obj.obj_idx not in matched_a
        ],
        "unmatched_duplicate_boxes": [
            {"obj_idx": obj.obj_idx, "raw_label": obj.raw_label, "bbox_xyxy": obj.box}
            for obj in duplicate.annotations if obj.obj_idx not in matched_b
        ],
    }


def audit_exact_duplicates(records: list[ImageRecord], groups: dict[str, str]) -> list[dict]:
    by_md5 = defaultdict(list)
    for record in records:
        by_md5[record.md5].append(record)
    audit = []
    for checksum, members in by_md5.items():
        if len(members) < 2:
            continue
        ranked = sorted(
            members, key=lambda item: (len(item.clipped_indices), image_index(item.image_id))
        )
        reference = ranked[0]
        audit.append({
            "md5": checksum,
            "group_id": groups[reference.image_id],
            "canonical_id": reference.image_id,
            "members": [
                {
                    "image_id": item.image_id,
                    "numeric_index": image_index(item.image_id),
                    "image_size": [item.width, item.height],
                    "object_count": len(item.annotations),
                    "out_of_bounds_count": len(item.clipped_indices),
                    "out_of_bounds_obj_indices": item.clipped_indices,
                    "raw_label_counts": dict(Counter(obj.raw_label for obj in item.annotations)),
                }
                for item in ranked
            ],
            "comparisons": [compare_annotations(reference, item) for item in ranked[1:]],
        })
    return audit


def dhash(path: Path) -> int:
    """Return the 64-bit horizontal difference hash, in row-major order."""
    with Image.open(path) as image:
        pixels = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
    return int.from_bytes(np.packbits(pixels[:, :-1] > pixels[:, 1:]).tobytes(), "big")


def group_duplicates(
    records: list[ImageRecord], max_hamming_distance: int, max_aspect_ratio_difference: float
) -> tuple[dict[str, str], dict[str, int], list[dict]]:
    """Connect exact MD5 matches and dHash matches in the same graph."""
    hashes = {record.image_id: dhash(record.path) for record in records}
    parents = {record.image_id: record.image_id for record in records}

    def root(image_id: str) -> str:
        while image_id != parents[image_id]:
            parents[image_id] = parents[parents[image_id]]
            image_id = parents[image_id]
        return image_id

    def connect(a: str, b: str) -> None:
        left, right = sorted((root(a), root(b)), key=image_index)
        parents[right] = left

    edges = []
    for a, b in combinations(records, 2):
        if a.md5 == b.md5:
            connect(a.image_id, b.image_id)
            continue
        distance = (hashes[a.image_id] ^ hashes[b.image_id]).bit_count()
        if distance > max_hamming_distance:
            continue
        cross_a, cross_b = a.width * b.height, b.width * a.height
        ratio_difference = abs(cross_a - cross_b) / min(cross_a, cross_b)
        if ratio_difference >= max_aspect_ratio_difference:
            continue
        connect(a.image_id, b.image_id)
        edges.append({
            "image_ids": [a.image_id, b.image_id],
            "hamming_distance": distance,
            "aspect_ratio_difference": ratio_difference,
        })

    groups = {image_id: root(image_id) for image_id in parents}
    members = defaultdict(list)
    group_edges = defaultdict(list)
    for image_id, group_id in groups.items():
        members[group_id].append(image_id)
    for edge in edges:
        group_edges[groups[edge["image_ids"][0]]].append(edge)
    audit = [
        {
            "group_id": group_id,
            "image_ids": members[group_id],
            "dhashes": {image_id: f"{hashes[image_id]:016x}" for image_id in members[group_id]},
            "edges": links,
        }
        for group_id, links in group_edges.items()
    ]
    return groups, hashes, audit


def size_bin(area: float, bins: dict[str, float | None]) -> str:
    return next(name for name, limit in bins.items() if limit is None or area < limit)


def crowd_bin(count: int, bins: dict[str, int | None]) -> str:
    if count == 0:
        return "0"
    return next(name for name, limit in bins.items() if limit is None or count <= limit)


def convert_annotations(records: list[ImageRecord], groups: dict[str, str], policy: dict):
    objects, clipped, rejected = {}, [], []
    for record in records:
        rows = []
        for obj in record.annotations:
            box = clip_box(obj.box, record.width, record.height)
            changed = box != obj.box
            audit_row = {
                "image_id": record.image_id, "obj_idx": obj.obj_idx, "raw_label": obj.raw_label,
                "img_w": record.width, "img_h": record.height,
                "original_bbox_xyxy": obj.box, "clipped_bbox_xyxy": box,
            }
            if changed:
                clipped.append(audit_row)
            try:
                yolo = voc_to_yolo(box, record.width, record.height)
            except ValueError as error:
                rejected.append({**audit_row, "reason": str(error)})
                continue
            class_id = policy["class_mapping"][obj.raw_label]
            area = (box[2] - box[0]) * (box[3] - box[1]) / (record.width * record.height)
            rows.append({
                "image_id": record.image_id, "group_id": groups[record.image_id],
                "obj_idx": obj.obj_idx, "raw_label": obj.raw_label,
                "target_class_id": class_id, "target_class_name": policy["target_names"][class_id],
                "img_w": record.width, "img_h": record.height, "was_clipped": changed,
                **dict(zip(COORDINATES, box)), **dict(zip(YOLO_COORDINATES, yolo)),
                "rel_area": area, "size_bin": size_bin(area, policy["size_bins"]),
                "md5": record.md5,
                **dict(zip(("orig_xmin", "orig_ymin", "orig_xmax", "orig_ymax"), obj.box)),
            })
        objects[record.image_id] = rows
    return objects, clipped, rejected


def split_capacities(total: int, ratios: list[float]) -> np.ndarray:
    desired = np.multiply(total, ratios)
    counts = np.floor(desired).astype(int)
    remainder = total - counts.sum()
    counts[np.argsort(-(desired - counts), kind="stable")[:remainder]] += 1
    return counts


def stratified_group_split(objects: dict, groups: dict[str, str], policy: dict) -> dict[str, str]:
    """Balance group-level feature totals under fixed image-count targets."""
    members = defaultdict(list)
    for image_id, group_id in groups.items():
        members[group_id].append(image_id)
    raw_labels = tuple(policy["class_mapping"])
    size_bins = tuple(policy["size_bins"])
    crowd_bins = tuple(policy["crowd_bins"])

    def image_features(rows: list[dict]) -> list[int]:
        raw = Counter(row["raw_label"] for row in rows)
        sizes = Counter(row["size_bin"] for row in rows)
        crowd = crowd_bin(len(rows), policy["crowd_bins"])
        target = Counter(row["target_class_id"] for row in rows)
        return [
            *(int(raw[label] > 0) for label in raw_labels),
            *(int(crowd == name) for name in crowd_bins),
            *(target[class_id] for class_id in policy["target_names"]),
            raw["mask_weared_incorrect"],
            *(sizes[name] for name in size_bins),
        ]

    group_ids = list(members)
    sizes = np.array([len(members[group_id]) for group_id in group_ids])
    features = np.array([
        np.sum([image_features(objects[image_id]) for image_id in members[group_id]], axis=0)
        for group_id in group_ids
    ])
    features = np.column_stack((features, sizes > 1))
    ratios = [policy["split_ratios"][split] for split in SPLITS]
    remaining = split_capacities(len(objects), ratios)
    split_fractions = (remaining / len(objects))[:, None]
    expected = split_fractions * features.sum(axis=0)
    # Capacity-weighted relative error gives each nonzero feature the same
    # initial gradient across splits, even for targets below one observation.
    weights = np.divide(
        split_fractions, expected**2, out=np.zeros_like(expected), where=expected > 0,
    )
    residual = -expected.copy()
    rng = np.random.default_rng(policy["seed"])
    order = sorted(
        rng.permutation(len(group_ids)),
        key=lambda idx: (-sizes[idx], -np.linalg.norm(features[idx] / np.maximum(expected[0], 1))),
    )
    assignment = np.full(len(group_ids), -1)
    for idx in order:
        eligible = rng.permutation(len(SPLITS))
        eligible = eligible[remaining[eligible] >= sizes[idx]]
        if not eligible.size:
            raise ValueError("Unable to meet image-count targets with intact groups")
        delta = ((2 * residual[eligible] + features[idx]) * features[idx] * weights[eligible])
        split = eligible[np.argmin(delta.sum(axis=1))]
        assignment[idx] = split
        remaining[split] -= sizes[idx]
        residual[split] += features[idx]

    # Each swap preserves image counts. Update only the two affected feature totals.
    group_sizes = sorted(set(sizes))
    while True:
        best_change, best_swap = -1e-12, None
        for left, right in combinations(range(len(SPLITS)), 2):
            for size in group_sizes:
                a = np.flatnonzero((assignment == left) & (sizes == size))
                b = np.flatnonzero((assignment == right) & (sizes == size))
                if not (a.size and b.size):
                    continue
                diff = features[b][None, :, :] - features[a][:, None, :]
                linear = 2 * (residual[left] * weights[left] - residual[right] * weights[right])
                change = np.sum(diff * (linear + diff * (weights[left] + weights[right])), axis=2)
                i, j = np.unravel_index(np.argmin(change), change.shape)
                if change[i, j] < best_change:
                    best_change, best_swap = change[i, j], (a[i], b[j], left, right)
        if best_swap is None:
            break
        i, j, left, right = best_swap
        assignment[i], assignment[j] = right, left
        diff = features[j] - features[i]
        residual[left] += diff
        residual[right] -= diff
    return {
        image_id: SPLITS[split]
        for group_id, split in zip(group_ids, assignment) for image_id in members[group_id]
    }


def summarize(records: list[ImageRecord], objects: dict, groups: dict[str, str], policy: dict) -> dict:
    rows = [row for record in records for row in objects[record.image_id]]
    raw_images, target_images, crowds = Counter(), Counter(), Counter()
    for record in records:
        annotated = objects[record.image_id]
        raw_images.update({row["raw_label"] for row in annotated})
        target_images.update({row["target_class_name"] for row in annotated})
        crowds[crowd_bin(len(annotated), policy["crowd_bins"])] += 1

    def counts(items, categories) -> dict:
        observed = Counter(items)
        return {name: observed[name] for name in categories}

    def stats(values) -> dict:
        if not values:
            return {}
        return {
            "min": min(values), "median": float(np.median(values)),
            "mean": float(np.mean(values)), "max": max(values),
        }

    raw = policy["class_mapping"]
    targets = policy["target_names"].values()
    group_sizes = Counter(groups[record.image_id] for record in records)
    return {
        "images": len(records),
        "objects": len(rows),
        "groups": len(group_sizes),
        "multi_image_groups": sum(size > 1 for size in group_sizes.values()),
        "clipped_boxes": sum(row["was_clipped"] for row in rows),
        "boxes_by_target_class": counts((row["target_class_name"] for row in rows), targets),
        "boxes_by_raw_label": counts((row["raw_label"] for row in rows), raw),
        "images_by_target_class": {name: target_images[name] for name in targets},
        "images_by_raw_label": {name: raw_images[name] for name in raw},
        "boxes_by_size_bin": counts((row["size_bin"] for row in rows), policy["size_bins"]),
        "images_by_crowd_bin": {name: crowds[name] for name in ("0", *policy["crowd_bins"])},
        "faces_per_image": stats([len(objects[record.image_id]) for record in records]),
        "resolution": {
            "width_px": stats([record.width for record in records]),
            "height_px": stats([record.height for record in records]),
            "pixel_area": stats([record.width * record.height for record in records]),
            "images_by_resolution": dict(sorted(
                Counter(f"{record.width}x{record.height}" for record in records).items()
            )),
        },
    }


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def publish_outputs(paths: list[tuple[Path, Path]], stale: list[tuple[Path, Path]]) -> None:
    """Replace generated outputs, restoring the prior run if publishing fails."""
    published = []
    try:
        for staged, destination in paths + stale:
            backup = staged.with_name(staged.name + ".previous")
            previous = destination.exists() or destination.is_symlink()
            if previous:
                destination.replace(backup)
            published.append((destination, backup if previous else None, staged))
            if staged.exists():
                staged.replace(destination)
    except OSError:
        for destination, backup, staged in reversed(published):
            if destination.exists():
                destination.replace(staged)
            if backup is not None:
                backup.replace(destination)
        raise


def prepare_dataset(raw_dir: Path, output_dir: Path, manifests_dir: Path, policy_path: Path) -> dict:
    """Build the YOLO tree and audit manifests from a paired PNG/VOC dataset."""
    raw_dir, output_dir, manifests_dir = (
        path.resolve() for path in (raw_dir, output_dir, manifests_dir)
    )
    for a, b in combinations((raw_dir, output_dir, manifests_dir), 2):
        if a.is_relative_to(b) or b.is_relative_to(a):
            raise ValueError("Raw, processed and manifest directories must be separate")
    policy = yaml.safe_load(policy_path.read_text(encoding="utf-8"))
    ratios = policy["split_ratios"]
    if set(ratios) != set(SPLITS) or min(ratios.values()) <= 0 or not math.isclose(sum(ratios.values()), 1):
        raise ValueError("Train, val and test ratios must be positive and sum to one")

    records = read_dataset(raw_dir, policy["class_mapping"])
    groups, hashes, near_audit = group_duplicates(records, **policy["near_duplicates"])
    exact_audit = audit_exact_duplicates(records, groups)
    objects, clipped, rejected = convert_annotations(records, groups, policy)
    assignments = stratified_group_split(objects, groups, policy)
    split_records = {
        split: [record for record in records if assignments[record.image_id] == split]
        for split in SPLITS
    }
    summary = {
        "raw_images": len(records),
        "raw_annotations": len(records),
        "raw_objects": sum(len(record.annotations) for record in records),
        "verified_png_dimensions": len(records),
        "exact_duplicate_groups": len(exact_audit),
        "exact_duplicate_images_removed": 0,
        "near_duplicate_groups": len(near_audit),
        "rejected_boxes": len(rejected),
        "clipped_boxes_logged": len(clipped),
        "seed": policy["seed"],
        "split_ratios": ratios,
        "totals": summarize(records, objects, groups, policy),
        "splits": {
            split: summarize(items, objects, groups, policy) for split, items in split_records.items()
        },
    }
    splits = {
        "seed": policy["seed"],
        "split_ratios": ratios,
        "splits": {split: [record.image_id for record in items] for split, items in split_records.items()},
        "group_mapping": groups,
        "image_metadata": {
            record.image_id: {
                "md5": record.md5, "dhash": f"{hashes[record.image_id]:016x}",
                "width": record.width, "height": record.height,
            }
            for record in records
        },
    }
    duplicate_audit = {
        "policy": "retain_all_group_by_similarity",
        "canonical_selection": ["fewest_out_of_bounds_boxes", "lowest_numeric_image_index"],
        "box_comparison": "Canonical IDs are annotation comparison references only. "
                          "Greedy descending IoU; delta is duplicate minus canonical in xyxy order.",
        "near_duplicate_policy": {
            "hash": "64-bit horizontal dHash (9x8 grayscale Lanczos, left > right)",
            "aspect_ratio_difference": "absolute difference divided by the smaller aspect ratio",
            "pairs": "Matching dHashes from images with different MD5 checksums",
            **policy["near_duplicates"],
        },
        "exact_duplicate_groups": exact_audit,
        "near_duplicate_groups": near_audit,
    }
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    manifests_dir.mkdir(parents=True, exist_ok=True)
    with (
        TemporaryDirectory(dir=output_dir.parent) as output_temp,
        TemporaryDirectory(dir=manifests_dir) as manifest_temp,
    ):
        stage, audits = Path(output_temp) / "dataset", Path(manifest_temp)
        for split, items in split_records.items():
            images, labels = stage / "images" / split, stage / "labels" / split
            images.mkdir(parents=True)
            labels.mkdir(parents=True)
            for record in items:
                shutil.copyfile(record.path, images / record.path.name)
                lines = []
                for row in objects[record.image_id]:
                    coords = " ".join(f"{row[key]:.10f}" for key in YOLO_COORDINATES)
                    lines.append(f"{row['target_class_id']} {coords}\n")
                (labels / f"{record.image_id}.txt").write_text("".join(lines), encoding="utf-8")

        dataset_yaml = {
            **{split: f"images/{split}" for split in SPLITS},
            "nc": len(policy["target_names"]), "names": policy["target_names"],
        }
        (stage / "dataset.yaml").write_text(yaml.safe_dump(dataset_yaml, sort_keys=False), encoding="utf-8")
        write_json(audits / "splits.json", splits)
        write_json(audits / "duplicates_audit.json", duplicate_audit)
        write_json(audits / "clipped_boxes.json", {
            "clipped_count": len(clipped), "clipped_boxes": clipped,
            "rejected_count": len(rejected), "rejected_boxes": rejected,
        })
        write_json(audits / "dataset_summary.json", summary)
        with (audits / "objects_manifest.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=MANIFEST_FIELDS)
            writer.writeheader()
            for record in records:
                writer.writerows(
                    {**row, "split": assignments[record.image_id]} for row in objects[record.image_id]
                )
        paths = [(artifact, manifests_dir / artifact.name) for artifact in sorted(audits.iterdir())]
        stale = []
        for root, subdirs, filenames in walk(stage):
            source = Path(root)
            destination = output_dir / source.relative_to(stage)
            if destination.resolve() != destination:
                raise ValueError(f"Invalid generated dataset directory: {destination}")
            destination.mkdir(parents=True, exist_ok=True)
            paths.extend((source / name, destination / name) for name in sorted(filenames))
            expected = set(subdirs) | set(filenames)
            for artifact in sorted(destination.iterdir()):
                if artifact.name in expected:
                    continue
                if not artifact.resolve().is_relative_to(output_dir):
                    raise ValueError(f"Stale entry resolves outside the processed dataset: {artifact}")
                stale.append((stage.parent / f"stale-{len(stale)}", artifact))
        publish_outputs(paths, stale)
    return summary
