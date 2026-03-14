"""Root entrypoint wrapper for deepluning/web_app/app.py."""

from pathlib import Path
import sys

PROJECT_DIR = Path(__file__).resolve().parent.parent / "deepluning"
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from web_app.app import run


if __name__ == "__main__":
    run()
