"""Render the dataset distribution and annotated training examples at 300 DPI."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")

from matplotlib import patheffects
from matplotlib import pyplot as plt
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, StrMethodFormatter

ROOT = Path(__file__).resolve().parents[1]
MASK = "with_mask"
BARE = "without_mask"
IMPROPER = "mask_weared_incorrect"
INK = "#192d3c"
GRID = "#d8e2e8"
CLASS_COLORS = {MASK: "#27836b", BARE: "#b94155", IMPROPER: "#efac56"}
BOX_COLORS = {MASK: "#42e59a", BARE: "#ff5b68", IMPROPER: "#ffbf60"}
FONT = {
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
    "axes.labelcolor": INK, "axes.titlecolor": INK, "axes.titlesize": 11,
    "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False,
    "axes.spines.right": False, "axes.edgecolor": GRID, "hatch.linewidth": 0.7,
}


def read_objects(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for key in ("xmin", "ymin", "xmax", "ymax", "rel_area"):
            row[key] = float(row[key])
        for key in ("img_w", "img_h"):
            row[key] = int(row[key])
    return rows


def panel(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, loc="left", fontweight="bold", pad=11)
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=0.7)
    ax.tick_params(length=0, pad=5)


def make_distribution(rows: list[dict], split_images: dict, summary: dict, path: Path) -> None:
    split_order = ("train", "val", "test")
    fig = plt.figure(figsize=(10.8, 7.7), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=[1.1, 1])
    classes = fig.add_subplot(grid[0, :])
    areas = fig.add_subplot(grid[1, 0])
    crowds = fig.add_subplot(grid[1, 1])
    fig.suptitle("Mask detection dataset distributions", fontsize=17, fontweight="bold")

    counts = [summary["splits"][split]["boxes_by_raw_label"] for split in split_order]
    x = np.arange(len(counts))
    masks = np.array([entry[MASK] for entry in counts])
    bare = np.array([entry[BARE] for entry in counts])
    improper = np.array([entry[IMPROPER] for entry in counts])
    width = 0.26
    for label, values, positions, base, hatch in (
        (MASK, masks, x - width / 2, None, None),
        (BARE, bare, x + width / 2, None, None),
        (IMPROPER, improper, x + width / 2, bare, "////"),
    ):
        classes.bar(
            positions, values, width=width, bottom=base, color=CLASS_COLORS[label],
            hatch=hatch, linewidth=0.4, edgecolor=INK if hatch else "none", zorder=3,
        )
    for positions, heights in ((x - width / 2, masks), (x + width / 2, bare + improper)):
        for pos, height in zip(positions, heights):
            classes.annotate(
                f"{height:,}", (pos, height), xytext=(0, 4), textcoords="offset points",
                ha="center", va="bottom", fontsize=9,
            )
    panel(classes, "A   Target class counts by split", "", "Annotated faces")
    classes.set_xticks(x, [
        f"{split.title()}  ({len(split_images[split]):,} images)" for split in split_order
    ])
    classes.set(xlim=(-0.52, len(x) - 0.48), ylim=(0, max(masks) * 1.23))
    classes.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    classes.legend(
        handles=[
            Patch(facecolor=CLASS_COLORS[MASK], label="With mask · class 0"),
            Patch(facecolor=CLASS_COLORS[BARE], label="Bare face · class 1"),
            Patch(facecolor=CLASS_COLORS[IMPROPER], edgecolor=INK, hatch="////",
                  linewidth=0.4, label="Improper wear · class 1"),
        ],
        frameon=False, loc="upper right", ncols=3, fontsize=9,
    )

    relative_area = np.array([row["rel_area"] * 100 for row in rows])
    lo, hi = relative_area.min() * 0.84, relative_area.max() * 1.11
    boundaries = [lo, *(value for value in (0.1, 0.5) if lo < value < hi), hi]
    palette = ("#ad5170", "#c5833c", "#437894")
    bin_edges = np.unique(np.concatenate([
        np.geomspace(a, b, max(2, round(8 * np.log10(b / a)) + 1))
        for a, b in zip(boundaries, boundaries[1:])
    ]))
    values, _ = np.histogram(relative_area, bins=bin_edges)
    area_colors = [palette[int(a >= 0.1) + int(a >= 0.5)] for a in bin_edges[:-1]]
    areas.bar(bin_edges[:-1], values, width=np.diff(bin_edges), align="edge",
              color=area_colors, edgecolor="white", linewidth=0.6, zorder=3)
    for limit, color in ((0.1, palette[0]), (0.5, palette[1])):
        if lo < limit < hi:
            areas.axvspan(lo, limit, color=color, alpha=0.06, linewidth=0, zorder=0)
            areas.axvline(limit, color=color, linestyle=(0, (3, 3)), linewidth=1, zorder=4)
            areas.annotate(f"<{limit:g}%", xy=(limit, 0.97), xycoords=("data", "axes fraction"),
                           xytext=(-4, 0), textcoords="offset points", ha="right", va="top",
                           color=color, fontsize=9, fontweight="bold")
    areas.set(xscale="log", xlim=(lo, hi), ylim=(0, max(values) * 1.16))
    ticks = [tick for tick in (0.01, 0.1, 0.5, 1, 10, 100) if lo <= tick <= hi]
    areas.xaxis.set_major_locator(FixedLocator(ticks))
    areas.xaxis.set_major_formatter(FuncFormatter(lambda tick, _: f"{tick:g}"))
    areas.xaxis.set_minor_formatter(NullFormatter())
    panel(areas, "B   Relative bounding-box area", "Area (% of image, log scale)", "Annotated faces")

    face_counts = dict.fromkeys((stem for split in split_order for stem in split_images[split]), 0)
    for row in rows:
        face_counts[row["image_id"]] += 1
    max_faces = max(face_counts.values())
    ranges = [(1, 1), (2, 5), (6, 10), (11, 20), (21, 40), (41, 80), (81, max_faces)]
    ranges = [(a, min(b, max_faces)) for a, b in ranges if a <= max_faces]
    if min(face_counts.values()) == 0:
        ranges.insert(0, (0, 0))
    crowd_values = [sum(a <= count <= b for count in face_counts.values()) for a, b in ranges]
    positions = np.arange(len(ranges))
    crowds.bar(positions, crowd_values, width=0.7, color=[
        "#437894" if a <= 5 else "#27836b" if a <= 20 else "#c5833c" for a, _ in ranges
    ], zorder=3)
    for pos, count in zip(positions, crowd_values):
        if count:
            crowds.annotate(str(count), (pos, count), xytext=(0, 4), textcoords="offset points",
                            ha="center", va="bottom", fontsize=8)
    crowds.set(yscale="log", ylim=(0.75, max(crowd_values) * 1.9))
    crowds.set_xticks(positions, [str(a) if a == b else f"{a}–{b}" for a, b in ranges])
    crowds.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    crowds.tick_params(axis="x", labelsize=8)
    panel(crowds, "C   Faces per image", "Annotated faces per image", "Images (log scale)")

    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)


def select_training_examples(rows: list[dict]) -> tuple[tuple[str, str, list[dict]], ...]:
    train = defaultdict(list)
    for row in rows:
        if row["split"] == "train":
            train[row["image_id"]].append(row)

    def small_faces(items: list[dict]) -> int:
        return sum(row["size_bin"] == "tiny" for row in items)

    def aspect(items: list[dict]) -> float:
        return items[0]["img_w"] / items[0]["img_h"]

    dense_id = max(
        (stem for stem, items in train.items() if len(items) > 20),
        key=lambda stem: len(train[stem]),
    )
    # Choose a mixed-scale scene so the tiny faces have a visible foreground reference.
    tiny_id = max(
        (stem for stem, items in train.items()
         if stem != dense_id and 1.1 <= aspect(items) <= 2.5 and small_faces(items) >= 2),
        key=lambda stem: (
            any(row["rel_area"] >= 0.01 for row in train[stem]),
            max(row["rel_area"] for row in train[stem]),
            small_faces(train[stem]),
        ),
    )
    # Prefer visually reviewed examples with a clear subject and minimal text overlays.
    improper_id = max(
        (stem for stem, items in train.items()
         if stem not in (dense_id, tiny_id) and 1.1 <= aspect(items) <= 2.5 and len(items) <= 5
         and any(row["raw_label"] == IMPROPER for row in items)),
        key=lambda stem: (
            stem == "maksssksksss99",
            max(row["rel_area"] for row in train[stem] if row["raw_label"] == IMPROPER),
        ),
    )
    normal_id = max(
        (stem for stem, items in train.items()
         if stem not in (dense_id, tiny_id, improper_id) and 2 <= len(items) <= 5
         and {row["raw_label"] for row in items} == {MASK, BARE}),
        key=lambda stem: (
            stem == "maksssksksss523",
            1.35 <= aspect(train[stem]) <= 1.9,
            min(row["rel_area"] for row in train[stem]),
        ),
    )
    return tuple((title, stem, train[stem]) for title, stem in (
        ("A   Typical scene", normal_id), ("B   Dense crowd", dense_id),
        ("C   Tiny background faces", tiny_id), ("D   Improper mask wearing", improper_id),
    ))


def make_example_grid(rows: list[dict], images_dir: Path, path: Path) -> None:
    examples = select_training_examples(rows)
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.7), layout="constrained")
    fig.suptitle("Ground-truth annotations in the training split", fontsize=17, fontweight="bold")
    for ax, (title, stem, items) in zip(axes.flat, examples):
        with Image.open(images_dir / "train" / f"{stem}.png") as image:
            width, height = image.size
            ax.imshow(image.convert("RGB"), extent=(0, width, height, 0))
        ax.set(xlim=(0, width), ylim=(height, 0))
        ax.set_anchor("N")
        ax.set_axis_off()
        ax.set_title(title, loc="left", fontweight="bold", pad=8)
        count = len(items)
        subtitle = f"{stem}  ·  {count} {'face' if count == 1 else 'faces'}"
        if title.startswith("C"):
            subtitle += f"  ·  {sum(row['size_bin'] == 'tiny' for row in items)} below 0.1% area"
        ax.annotate(subtitle, (0, 0), xycoords="axes fraction", xytext=(0, -6),
                    textcoords="offset points", va="top", fontsize=8)
        for row in items:
            xmin, ymin, xmax, ymax = (row[key] for key in ("xmin", "ymin", "xmax", "ymax"))
            label = row["raw_label"]
            linewidth = 0.75 if count > 20 else 1.45
            ax.add_patch(Rectangle(
                (xmin, ymin), xmax - xmin, ymax - ymin, fill=False,
                edgecolor=BOX_COLORS[label], linewidth=linewidth,
                linestyle=(0, (4, 2)) if label == IMPROPER else "-",
                path_effects=[patheffects.withStroke(linewidth=linewidth + 1, foreground="#14222c")],
            ))
        if title.startswith("D"):
            target = max((row for row in items if row["raw_label"] == IMPROPER),
                         key=lambda row: row["rel_area"])
            midpoint = (target["xmin"] + target["xmax"]) / 2
            right = midpoint < width / 2
            ax.annotate(
                "Improper wear\nClass 1", xy=(midpoint, target["ymin"]),
                xytext=(0.97 if right else 0.03, 0.96), textcoords="axes fraction",
                ha="right" if right else "left", va="top", fontsize=8, color=BOX_COLORS[IMPROPER],
                bbox={"boxstyle": "round,pad=0.4", "facecolor": "#14222c", "edgecolor": "none"},
                arrowprops={"arrowstyle": "->", "color": BOX_COLORS[IMPROPER], "lw": 1.25},
            )
    captions = {MASK: "With mask · class 0", BARE: "Bare face · class 1",
                IMPROPER: "Improper wear · class 1"}
    fig.legend(handles=[
        Patch(facecolor="#14222c", edgecolor=color, linewidth=1.8, label=captions[label],
              linestyle=(0, (3, 2)) if label == IMPROPER else "-")
        for label, color in BOX_COLORS.items()
    ], loc="outside lower center", ncols=3, frameon=False, fontsize=9)
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifests-dir", type=Path, default=ROOT / "manifests")
    parser.add_argument("--dataset-dir", type=Path, default=ROOT / "data/processed/yolo_mask_det")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "report/figures")
    args = parser.parse_args()
    rows = read_objects(args.manifests_dir / "objects_manifest.csv")
    splits = json.loads((args.manifests_dir / "splits.json").read_text(encoding="utf-8"))
    summary = json.loads((args.manifests_dir / "dataset_summary.json").read_text(encoding="utf-8"))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    distribution = args.output_dir / "fig01_dataset_distribution.png"
    examples = args.output_dir / "fig02_sample_annotations.png"
    with plt.rc_context(FONT):
        make_distribution(rows, splits["splits"], summary, distribution)
        make_example_grid(rows, args.dataset_dir / "images", examples)
    print(f"Wrote {distribution}")
    print(f"Wrote {examples}")


if __name__ == "__main__":
    main()
