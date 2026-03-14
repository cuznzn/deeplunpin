"""Root entrypoint wrapper for deepluning/trainer_cli.py."""

from pathlib import Path
import sys

PROJECT_DIR = Path(__file__).resolve().parent / "deepluning"
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from trainer_cli import main


if __name__ == "__main__":
    main()
