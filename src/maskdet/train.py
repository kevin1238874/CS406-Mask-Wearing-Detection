"""Train YOLO11s on the prepared mask detection dataset."""

import argparse
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/train_yolo11s.yaml"
DATASET = ROOT / "data/processed/yolo_mask_det/dataset.yaml"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, help="Override the configured epoch limit")
    parser.add_argument("--batch", type=int, help="Override the configured batch size")
    parser.add_argument("--device", help="Ultralytics device, for example 0 or cpu")
    parser.add_argument("--imgsz", type=int, help="Override the configured image size")
    args = parser.parse_args()

    if not DATASET.is_file():
        parser.error(f"Dataset is missing: {DATASET}. Run scripts/prepare_dataset.py first.")
    try:
        from ultralytics import YOLO
    except ModuleNotFoundError as exc:
        if exc.name != "ultralytics":
            raise
        parser.error('Install the training extra with python -m pip install -e ".[train]".')

    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    checkpoint = ROOT / "weights" / config.pop("model")
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    config.update({key: value for key, value in vars(args).items() if value is not None})
    model = YOLO(str(checkpoint))
    model.train(
        data=str(DATASET),
        project=str(ROOT / "outputs/runs"),
        name="yolo11s",
        **config,
    )
    print(f"Best checkpoint: {model.trainer.best}")


if __name__ == "__main__":
    main()
