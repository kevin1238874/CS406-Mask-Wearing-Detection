"""Stage the processed dataset or training notebook for Kaggle CLI."""

import argparse
import shutil
import sys
from contextlib import contextmanager
from os import walk
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from maskdet.data import SPLITS, publish_outputs, write_json

STAGE = ROOT / "outputs/kaggle_stage"
DATASET = ROOT / "data/processed/yolo_mask_det"
NOTEBOOK = ROOT / "notebooks/kaggle_train_yolo11s.ipynb"
DATASET_ID = "kevin1238874/cs406-lab05-mask-detection"


@contextmanager
def staging_directory(destination: Path):
    destination = destination.absolute()
    if destination.resolve() != destination:
        raise ValueError(f"Staging destination must be a real directory: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temporary:
        staged = Path(temporary) / destination.name
        staged.mkdir()
        yield staged

        # Publish files individually because Windows can lock a populated directory during a rename.
        files, stale = [], []
        for root, subdirs, names in walk(staged):
            source = Path(root)
            target = destination / source.relative_to(staged)
            if target.resolve() != target:
                raise ValueError(f"Invalid staging directory: {target}")
            target.mkdir(parents=True, exist_ok=True)
            files.extend((source / name, target / name) for name in names)
            expected = set(subdirs) | set(names)
            for artifact in target.iterdir():
                if artifact.name not in expected:
                    if not artifact.resolve().is_relative_to(destination):
                        raise ValueError(f"Stale staging entry resolves outside the destination: {artifact}")
                    stale.append((staged.parent / f"stale-{len(stale)}", artifact))
        publish_outputs(files, stale)


def stage_dataset(source: Path, destination: Path) -> None:
    source, target = source.resolve(), destination.resolve()
    if source.is_relative_to(target) or target.is_relative_to(source):
        raise ValueError("Processed dataset and staging destinations must be separate")
    if not (source / "dataset.yaml").is_file() or not all(
        (source / folder / split).is_dir() for folder in ("images", "labels") for split in SPLITS
    ):
        raise FileNotFoundError(f"Incomplete dataset at {source}. Run scripts/prepare_dataset.py first.")

    with staging_directory(destination) as staged:
        shutil.copyfile(source / "dataset.yaml", staged / "dataset.yaml")
        for folder in ("images", "labels"):
            shutil.copytree(source / folder, staged / folder, ignore=shutil.ignore_patterns("*.cache", "*.npy"))
        write_json(staged / "dataset-metadata.json", {
            "id": DATASET_ID,
            "title": "CS406 Lab05 Mask Wearing Detection YOLO",
            "licenses": [{"name": "other"}],
        })


def stage_kernel(source: Path, destination: Path) -> None:
    with staging_directory(destination) as staged:
        shutil.copyfile(source, staged / NOTEBOOK.name)
        write_json(staged / "kernel-metadata.json", {
            "id": "kevin1238874/cs406-lab05-yolo11s-mask-training",
            "title": "CS406 Lab05 YOLO11s Mask Training",
            "code_file": NOTEBOOK.name,
            "language": "python",
            "kernel_type": "notebook",
            "is_private": True,
            "enable_gpu": True,
            "enable_internet": True,
            "dataset_sources": [DATASET_ID],
        })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("stage-dataset", "stage-kernel"))
    args = parser.parse_args()

    try:
        if args.command == "stage-dataset":
            destination = STAGE / "dataset"
            stage_dataset(DATASET, destination)
        else:
            destination = STAGE / "kernel"
            stage_kernel(NOTEBOOK, destination)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(destination)


if __name__ == "__main__":
    main()
