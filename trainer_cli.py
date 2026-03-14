"""Compatibility entrypoint. Delegates to deepluning/trainer_cli.py."""

import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "deepluning"))

if __name__ == "__main__":
    runpy.run_path(str(ROOT / "deepluning" / "trainer_cli.py"), run_name="__main__")
