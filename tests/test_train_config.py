"""Check the YOLO11s settings, notebook source, and Kaggle staging."""

import ast
import json
import runpy
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks/kaggle_train_yolo11s.ipynb"
TRAIN_CONFIG = ROOT / "configs/train_yolo11s.yaml"


def test_train_config():
    assert yaml.safe_load(TRAIN_CONFIG.read_text(encoding="utf-8")) == {
        "model": "yolo11s.pt",
        "imgsz": 640,
        "seed": 406,
        "epochs": 80,
        "patience": 18,
        "batch": 16,
        "optimizer": "auto",
        "cos_lr": True,
        "mosaic": 0.30,
        "close_mosaic": 10,
        "fliplr": 0.5,
        "scale": 0.35,
        "max_det": 300,
    }


def test_notebook_code_parses_and_matches_training_config():
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    assert cells
    notebook_config = None
    for cell in cells:
        code = ast.parse("".join(cell["source"]), filename=f"{NOTEBOOK.name}:{cell['id']}")
        for statement in code.body:
            if isinstance(statement, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == "train_config" for target in statement.targets
            ):
                notebook_config = ast.literal_eval(statement.value)
    assert notebook_config == yaml.safe_load(TRAIN_CONFIG.read_text(encoding="utf-8"))


def test_stage_dataset(tmp_path):
    ops = runpy.run_path(str(ROOT / "scripts/kaggle_ops.py"))
    source = tmp_path / "processed"
    target = tmp_path / "kaggle_stage/dataset"
    for split in ("train", "val", "test"):
        (source / "images" / split).mkdir(parents=True)
        (source / "labels" / split).mkdir(parents=True)
    (source / "dataset.yaml").write_text("train: images/train\n", encoding="utf-8")
    image = source / "images/train/sample.png"
    image.write_bytes(b"image fixture")
    label = source / "labels/train/sample.txt"
    label.write_text("0 0.5 0.5 0.1 0.1\n", encoding="utf-8")
    (source / "labels/train.cache").write_bytes(b"cache fixture")

    ops["stage_dataset"](source, target)
    metadata = json.loads((target / "dataset-metadata.json").read_text(encoding="utf-8"))
    assert metadata == {
        "id": "kevin1238874/cs406-lab05-mask-detection",
        "title": "CS406 Lab05 Mask Wearing Detection YOLO",
        "licenses": [{"name": "other"}],
    }
    assert (target / "dataset.yaml").read_bytes() == (source / "dataset.yaml").read_bytes()
    assert (target / "images/train/sample.png").read_bytes() == image.read_bytes()
    assert (target / "labels/train/sample.txt").read_bytes() == label.read_bytes()
    assert not (target / "labels/train.cache").exists()

    image.unlink()
    label.unlink()
    ops["stage_dataset"](source, target)
    assert not (target / "images/train/sample.png").exists()
    assert not (target / "labels/train/sample.txt").exists()


def test_stage_kernel(tmp_path):
    ops = runpy.run_path(str(ROOT / "scripts/kaggle_ops.py"))
    target = tmp_path / "kaggle_stage/kernel"
    ops["stage_kernel"](NOTEBOOK, target)
    metadata = json.loads((target / "kernel-metadata.json").read_text(encoding="utf-8"))
    assert metadata == {
        "id": "kevin1238874/cs406-lab05-yolo11s-mask-training",
        "title": "CS406 Lab05 YOLO11s Mask Training",
        "code_file": "kaggle_train_yolo11s.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": ["kevin1238874/cs406-lab05-mask-detection"],
    }
    assert (target / metadata["code_file"]).read_bytes() == NOTEBOOK.read_bytes()
