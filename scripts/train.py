"""Launch the local YOLO11s trainer from a repository checkout."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from maskdet.train import main


if __name__ == "__main__":
    main()
