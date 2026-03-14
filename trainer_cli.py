"""Repository root entrypoint for model training CLI."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent
APP_ROOT = PROJECT_ROOT / "deepluning"

if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from trainer_cli import main  # type: ignore  # noqa: E402


if __name__ == "__main__":
    main()
