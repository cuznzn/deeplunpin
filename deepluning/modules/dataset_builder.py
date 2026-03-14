"""Dataset builder: append JSON/CSV with extended fields, dedup, sharding."""

import csv
import hashlib
import json
from pathlib import Path
from typing import Any

from .utils import setup_logging

logger = setup_logging()

FIELDS = [
    "image_path",
    "upload_time",
    "chart_start_time",
    "chart_end_time",
    "symbol",
    "interval",
    "candle_count",
    "current_price",
    "future_return_1h",
    "future_return_3h",
    "future_return_6h",
    "label_1h",
    "label_3h",
    "label_6h",
    "ocr_text",
    "ocr_confidence",
    "source",
    "processing_version",
]


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _content_hash(path: str) -> str:
    p = Path(path)
    if not p.exists():
        return ""
    h = hashlib.sha256()
    with open(p, "rb") as f:
        h.update(f.read(64 * 1024))
    return h.hexdigest()[:16]


def _load_existing_json(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except (json.JSONDecodeError, OSError) as e:
        logger.warning("Could not load %s: %s", path, e)
        return []


def _dedup_key(record: dict[str, Any]) -> tuple[str, str]:
    return (
        str(record.get("image_path", "")),
        str(record.get("chart_end_time", "")),
    )


def append_record(
    record: dict[str, Any],
    dataset_dir: str | Path = "datasets",
    shard_size: int = 0,
    dedup: bool = True,
) -> None:
    """
    Append record to dataset. Dedup by (image_path, chart_end_time).
    shard_size > 0: write dataset_001.json, dataset_002.json.
    """
    dataset_path = Path(dataset_dir)
    _ensure_dir(dataset_path)

    base_name = "dataset"
    if shard_size > 0:
        all_files = list(dataset_path.glob(f"{base_name}_*.json"))
        if all_files:
            nums = []
            for f in all_files:
                try:
                    n = int(f.stem.split("_")[-1])
                    nums.append(n)
                except ValueError:
                    pass
            shard_num = max(nums, default=0)
            data_path = dataset_path / f"{base_name}_{shard_num:03d}.json"
            existing = _load_existing_json(data_path)
            if len(existing) >= shard_size:
                shard_num += 1
                data_path = dataset_path / f"{base_name}_{shard_num:03d}.json"
                existing = []
        else:
            data_path = dataset_path / f"{base_name}_001.json"
            existing = []
    else:
        data_path = dataset_path / "dataset.json"
        existing = _load_existing_json(data_path)

    if dedup:
        keys = {_dedup_key(r) for r in existing}
        if _dedup_key(record) in keys:
            logger.info("Skipping duplicate: %s", record.get("image_path"))
            return

    existing.append(record)
    with open(data_path, "w", encoding="utf-8") as f:
        json.dump(existing, f, ensure_ascii=False, indent=2)

    csv_path = data_path.with_suffix(".csv")
    write_header = not csv_path.exists()
    with open(csv_path, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        writer.writerow(record)

    logger.info("Appended record: %s", record.get("image_path", ""))


def get_record_count(dataset_dir: str | Path = "datasets") -> int:
    """Total record count across all shards."""
    dataset_path = Path(dataset_dir)
    total = 0
    for p in dataset_path.glob("dataset*.json"):
        total += len(_load_existing_json(p))
    return total
