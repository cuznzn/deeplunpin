"""Self-learning helpers: prediction logging, auto-labeling, retrain trigger."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from .dataset_builder import append_record
from .label_generator import compute_labels_1h_3h_6h
from .market_api import fetch_klines
from .trainer import should_retrain, train
from .utils import setup_logging

logger = setup_logging()


def _ensure_json(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except (json.JSONDecodeError, OSError):
        return []


def _save_json(path: Path, payload: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def get_current_price(symbol: str, chart_end_time: datetime, interval: str) -> float | None:
    end_ts = int(chart_end_time.timestamp() * 1000)
    raw = fetch_klines(symbol=symbol, interval=interval, end_time=end_ts, limit=5)
    if not raw:
        return None
    return float(raw[-1]["close"])


def log_prediction(
    image_path: str,
    symbol: str,
    interval: str,
    probabilities: dict[str, float],
    pred_file: str | Path = "datasets/predictions_pending.json",
) -> str:
    """Store prediction for later settlement and auto-labeling."""
    pred_path = Path(pred_file)
    pending = _ensure_json(pred_path)
    record_id = f"pred_{datetime.utcnow().strftime('%Y%m%d%H%M%S%f')}"
    entry = {
        "id": record_id,
        "image_path": image_path,
        "symbol": symbol,
        "interval": interval,
        "probabilities": probabilities,
        "created_at": datetime.utcnow().isoformat() + "Z",
        "status": "pending",
        "resolved": False,
    }
    pending.append(entry)
    _save_json(pred_path, pending)
    logger.info("Prediction logged: %s", record_id)
    return record_id


def settle_pending_predictions(
    pred_file: str | Path = "datasets/predictions_pending.json",
    settle_after_hours: int = 6,
    dataset_dir: str | Path = "datasets",
) -> dict[str, int]:
    """Resolve pending predictions using market API and append labeled records."""
    pred_path = Path(pred_file)
    pending = _ensure_json(pred_path)
    if not pending:
        logger.info("No pending predictions to settle.")
        return {"checked": 0, "labeled": 0, "retrained": 0}

    now = datetime.utcnow()
    checked = 0
    labeled = 0

    for row in pending:
        if row.get("resolved"):
            continue
        created = row.get("created_at")
        if not created:
            continue
        try:
            created_dt = datetime.fromisoformat(created.replace("Z", ""))
        except ValueError:
            continue
        if now < created_dt + timedelta(hours=settle_after_hours):
            continue

        checked += 1
        interval = row.get("interval", "1m")
        symbol = row.get("symbol", "BTCUSDT")
        current_price = get_current_price(symbol, created_dt, interval)
        if current_price is None:
            continue

        labels = compute_labels_1h_3h_6h(symbol, created_dt, current_price, interval)
        if not labels.get("label_1h"):
            continue

        append_record(
            {
                "image_path": row.get("image_path", ""),
                "upload_time": row.get("created_at"),
                "chart_start_time": created_dt.isoformat(),
                "chart_end_time": created_dt.isoformat(),
                "symbol": symbol,
                "interval": interval,
                "candle_count": 1,
                "current_price": current_price,
                "future_return_1h": labels.get("future_return_1h"),
                "future_return_3h": labels.get("future_return_3h"),
                "future_return_6h": labels.get("future_return_6h"),
                "label_1h": labels.get("label_1h"),
                "label_3h": labels.get("label_3h"),
                "label_6h": labels.get("label_6h"),
                "ocr_text": None,
                "ocr_confidence": 0,
                "source": "prediction_settlement",
                "processing_version": "1.0",
            },
            dataset_dir=dataset_dir,
        )
        row["resolved"] = True
        row["status"] = "labeled"
        row["labels"] = labels
        row["settled_at"] = datetime.utcnow().isoformat() + "Z"
        labeled += 1

    _save_json(pred_path, pending)
    retrained = 0
    if labeled > 0 and should_retrain():
        train(dataset_dir=dataset_dir, epochs=5)
        retrained = 1
        logger.info("Auto retraining triggered after settlement.")

    logger.info("Settled predictions - checked: %d, labeled: %d", checked, labeled)
    return {"checked": checked, "labeled": labeled, "retrained": retrained}
