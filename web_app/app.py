"""Repository root entrypoint for Flask app."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
APP_ROOT = PROJECT_ROOT / "deepluning"

if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from web_app.app import run  # type: ignore  # noqa: E402


if __name__ == "__main__":
    run()
