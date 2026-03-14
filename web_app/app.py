"""Compatibility entrypoint. Delegates to deepluning/web_app/app.py."""

import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "deepluning"))

if __name__ == "__main__":
    runpy.run_path(str(ROOT / "deepluning" / "web_app" / "app.py"), run_name="__main__")
