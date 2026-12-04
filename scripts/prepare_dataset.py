"""Prepare the local PNG/VOC dataset and write reproducible audit manifests."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from maskdet.data import prepare_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data/raw")
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "data/processed/yolo_mask_det",
        help="Dedicated dataset directory to replace with each successful build",
    )
    parser.add_argument("--manifests-dir", type=Path, default=ROOT / "manifests")
    parser.add_argument("--policy", type=Path, default=ROOT / "configs/dataset_policy.yaml")
    args = parser.parse_args()
    summary = prepare_dataset(args.raw_dir, args.output_dir, args.manifests_dir, args.policy)
    print(f"Verified {summary['raw_images']} PNG/XML pairs")
    print(f"Retained all {summary['totals']['images']} images. Grouped "
          f"{summary['exact_duplicate_groups']} exact MD5 matches and "
          f"{summary['near_duplicate_groups']} groups with dHash matches")
    print(f"Clipped {summary['clipped_boxes_logged']} boxes and rejected {summary['rejected_boxes']}")
    for split, counts in summary["splits"].items():
        print(f"{split}: {counts['images']} images, {counts['objects']} objects, "
              f"{counts['multi_image_groups']} multi-image groups")


if __name__ == "__main__":
    main()
