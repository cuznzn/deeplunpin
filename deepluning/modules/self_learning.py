"""Self-learning utilities: prediction logging, delayed labeling, retrain trigger."""

from __future__ import annotations

import json
import shutil
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from .dataset_builder import append_record, get_record_count
from .label_generator import compute_label_from_return, get_future_price
from .trainer import should_retrain, train
from .utils import setup_logging

logger = setup_logging()


def _iso_utc(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).replace(tzinfo=None).isoformat() + "Z"


def _parse_utc(ts: str) -> datetime:
    if ts.endswith("Z"):
        ts = ts[:-1]
    return datetime.fromisoformat(ts).replace(tzinfo=timezone.utc)


def _load_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return default


def _save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def _safe_copy_image(src: str | Path, target_dir: Path) -> Path | None:
    source = Path(src)
    if not source.exists():
        return None
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / f"{uuid.uuid4().hex}{source.suffix.lower()}"
    shutil.copy2(source, target)
    return target


def log_prediction(
    image_path: str | Path,
    symbol: str,
    interval: str,
    chart_end_time: datetime,
    probabilities: dict[str, float],
    log_path: str | Path = "datasets/predictions_pending.json",
) -> str:
    """Store a prediction event that can be labeled in the future."""
    path = Path(log_path)
    pending = _load_json(path, [])
    prediction_id = uuid.uuid4().hex
    pending.append(
        {
            "prediction_id": prediction_id,
            "image_path": str(Path(image_path).resolve()),
            "symbol": symbol,
            "interval": interval,
            "chart_end_time": _iso_utc(chart_end_time),
            "probabilities": probabilities,
            "status": "pending",
            "created_at": _iso_utc(datetime.now(timezone.utc)),
            "checked_at": None,
            "label_1h": None,
            "future_return_1h": None,
        }
    )
    _save_json(path, pending)
    logger.info("Logged prediction %s for %s", prediction_id, symbol)
    return prediction_id


def reconcile_pending_predictions(
    log_path: str | Path = "datasets/predictions_pending.json",
    dataset_dir: str | Path = "datasets",
    autogen_image_dir: str | Path = "datasets/auto_images",
    min_age_minutes: int = 65,
) -> tuple[int, int]:
    """Resolve pending predictions, auto-generate labeled rows, and append to dataset."""
    path = Path(log_path)
    pending = _load_json(path, [])
    if not pending:
        return 0, 0

    now = datetime.now(timezone.utc)
    processed = 0
    labeled = 0

    for row in pending:
        if row.get("status") != "pending":
            continue

        end_time = _parse_utc(row["chart_end_time"])
        if now < end_time + timedelta(minutes=min_age_minutes):
            continue

        processed += 1
        future_time = end_time + timedelta(hours=1)
        try:
            future_price = get_future_price(row["symbol"], future_time, row["interval"])
            probs = row.get("probabilities", {})
            current_price = float(probs.get("current_price", 0.0))
            if future_price is None or current_price <= 0:
                row["status"] = "waiting_market_data"
                row["checked_at"] = _iso_utc(now)
                continue

            future_return = (future_price - current_price) / current_price
            label = compute_label_from_return(future_return)
            row["future_return_1h"] = round(future_return, 6)
            row["label_1h"] = label
            row["checked_at"] = _iso_utc(now)
            row["status"] = "labeled"

            copied_image = _safe_copy_image(row["image_path"], Path(autogen_image_dir))
            record = {
                "image_path": str(copied_image or row["image_path"]),
                "upload_time": row.get("created_at"),
                "chart_start_time": row["chart_end_time"],
                "chart_end_time": row["chart_end_time"],
                "symbol": row["symbol"],
                "interval": row["interval"],
                "candle_count": None,
                "current_price": current_price,
                "future_return_1h": row["future_return_1h"],
                "future_return_3h": None,
                "future_return_6h": None,
                "label_1h": label,
                "label_3h": None,
                "label_6h": None,
                "ocr_text": "",
                "ocr_confidence": 0,
                "source": "self_learning",
                "processing_version": "1.1",
            }
            append_record(record, dataset_dir=dataset_dir)
            labeled += 1
        except Exception as exc:
            logger.warning("Failed to reconcile prediction %s: %s", row.get("prediction_id"), exc)

    _save_json(path, pending)
    return processed, labeled


def maybe_retrain_from_new_data(dataset_dir: str | Path = "datasets") -> bool:
    """Retrain automatically when enough labeled records are available."""
    count = get_record_count(dataset_dir)
    if not should_retrain(dataset_dir=dataset_dir):
        logger.info("Retrain skipped: %d records below threshold", count)
        return False
    logger.info("Retrain trigger reached (%d records)", count)
    train(dataset_dir=dataset_dir)
    return True
