"""Project bootstrap utilities."""

from pathlib import Path

from .utils import setup_logging

logger = setup_logging()

DEFAULT_DIRS = [
    "images",
    "datasets",
    "uploads",
    "models",
    "web_app/templates",
    "logs",
]


def ensure_project_structure(root: str | Path | None = None) -> list[Path]:
    base = Path(root) if root else Path.cwd()
    created: list[Path] = []
    for rel in DEFAULT_DIRS:
        target = base / rel
        if not target.exists():
            target.mkdir(parents=True, exist_ok=True)
            created.append(target)
    if created:
        logger.info("Created missing project directories: %s", ", ".join(str(p) for p in created))
    return created
