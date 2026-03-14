"""Self-learning utilities: prediction logging, delayed labeling, retrain trigger."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from .dataset_builder import append_record, get_record_count
from .label_generator import compute_label_from_return, compute_return, get_future_price
from .market_api import fetch_klines
from .utils import setup_logging

logger = setup_logging()


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class PredictionStore:
    """Simple JSON store for pending/resolved predictions."""

    def __init__(self, path: str | Path = "datasets/predictions.json") -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def load(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, list) else []
        except (OSError, json.JSONDecodeError):
            logger.warning("Could not read prediction store: %s", self.path)
            return []

    def save(self, rows: list[dict[str, Any]]) -> None:
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(rows, f, ensure_ascii=False, indent=2)


def log_prediction(
    image_path: str,
    symbol: str,
    interval: str,
    up_probability: float,
    down_probability: float,
    horizon_hours: int = 1,
    source: str = "web_predict",
    store_path: str | Path = "datasets/predictions.json",
) -> str:
    """Persist a prediction for future verification."""
    store = PredictionStore(store_path)
    rows = store.load()
    prediction_id = f"pred_{int(_utc_now().timestamp() * 1000)}_{len(rows)+1}"
    due_time = _utc_now() + timedelta(hours=horizon_hours)
    row = {
        "prediction_id": prediction_id,
        "image_path": str(Path(image_path).resolve()),
        "symbol": symbol,
        "interval": interval,
        "up_probability": round(float(up_probability), 6),
        "down_probability": round(float(down_probability), 6),
        "created_at": _utc_now().isoformat(),
        "due_time": due_time.isoformat(),
        "horizon_hours": horizon_hours,
        "source": source,
        "status": "pending",
        "resolved_at": None,
        "actual_return": None,
        "actual_label": None,
        "predicted_label": "up" if up_probability >= down_probability else "down",
    }
    rows.append(row)
    store.save(rows)
    logger.info(
        "Prediction logged: id=%s symbol=%s up=%.2f down=%.2f due=%s",
        prediction_id,
        symbol,
        up_probability,
        down_probability,
        due_time.isoformat(),
    )
    return prediction_id


def _get_close_price(symbol: str, when: datetime, interval: str) -> float | None:
    candles = fetch_klines(symbol=symbol, interval=interval, end_time=when, limit=3)
    if not candles:
        return None
    return float(candles[-1]["close"])


def resolve_due_predictions(
    store_path: str | Path = "datasets/predictions.json",
    dataset_dir: str | Path = "datasets",
) -> tuple[int, int]:
    """Resolve pending predictions and append auto-labeled rows to dataset."""
    store = PredictionStore(store_path)
    rows = store.load()
    now = _utc_now()
    resolved = 0
    failed = 0

    for row in rows:
        if row.get("status") != "pending":
            continue
        due_raw = row.get("due_time")
        if not due_raw:
            row["status"] = "failed"
            failed += 1
            continue
        due_time = datetime.fromisoformat(due_raw)
        if due_time.tzinfo is None:
            due_time = due_time.replace(tzinfo=timezone.utc)
        if due_time > now:
            continue

        symbol = row.get("symbol", "BTCUSDT")
        interval = row.get("interval", "1m")
        start_price = _get_close_price(symbol, due_time - timedelta(hours=row.get("horizon_hours", 1)), interval)
        future_price = get_future_price(symbol, due_time, interval)
        if start_price is None or future_price is None:
            row["status"] = "failed"
            row["error"] = "price_fetch_failed"
            failed += 1
            continue

        actual_return = compute_return(start_price, future_price)
        actual_label = compute_label_from_return(actual_return)
        row["actual_return"] = round(actual_return, 6)
        row["actual_label"] = actual_label
        row["resolved_at"] = now.isoformat()
        row["status"] = "resolved"
        resolved += 1

        dataset_record = {
            "image_path": row.get("image_path", ""),
            "upload_time": row.get("created_at"),
            "chart_start_time": None,
            "chart_end_time": due_time.isoformat(),
            "symbol": symbol,
            "interval": interval,
            "candle_count": None,
            "current_price": start_price,
            "future_return_1h": row["actual_return"],
            "future_return_3h": None,
            "future_return_6h": None,
            "label_1h": actual_label,
            "label_3h": None,
            "label_6h": None,
            "ocr_text": None,
            "ocr_confidence": None,
            "source": "prediction_feedback",
            "processing_version": "self_learning_1.0",
        }
        append_record(dataset_record, dataset_dir=dataset_dir, dedup=False)

    store.save(rows)
    if resolved or failed:
        logger.info("Resolved predictions: %d, failed: %d", resolved, failed)
    return resolved, failed


def retrain_if_needed(threshold: int, train_func: Any, **kwargs: Any) -> bool:
    """Call trainer when dataset exceeds threshold."""
    total = get_record_count(kwargs.get("dataset_dir", "datasets"))
    if total < threshold:
        logger.info("Retrain check skipped: %d/%d", total, threshold)
        return False

    logger.info("Retrain triggered: %d records >= %d", total, threshold)
    train_func(**kwargs)
    return True
