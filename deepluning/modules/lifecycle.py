"""Self-learning lifecycle helpers: prediction logging, auto-labeling, retrain trigger."""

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


def _root() -> Path:
    return Path(__file__).resolve().parent.parent


def _ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def _to_iso(ts: datetime) -> str:
    return ts.astimezone(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _from_iso(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def fetch_price_at(symbol: str, interval: str, ts: datetime) -> float | None:
    candles = fetch_klines(symbol=symbol, interval=interval, end_time=ts, limit=2)
    if not candles:
        return None
    return float(candles[-1]["close"])


def log_prediction(
    image_path: str,
    symbol: str,
    interval: str,
    chart_end_time: datetime,
    probabilities: dict[str, float],
    prediction_log_path: str | Path | None = None,
) -> str:
    """Append a prediction event for later auto-labeling."""
    path = Path(prediction_log_path) if prediction_log_path else _root() / "logs" / "predictions.jsonl"
    _ensure_parent(path)
    record_id = datetime.now(timezone.utc).strftime("pred_%Y%m%d%H%M%S%f")

    up_prob = probabilities.get("strong_up", 0.0) + probabilities.get("up", 0.0)
    down_prob = probabilities.get("down", 0.0) + probabilities.get("strong_down", 0.0)

    event = {
        "id": record_id,
        "status": "pending",
        "created_at": _to_iso(datetime.now(timezone.utc)),
        "image_path": str(Path(image_path).resolve()),
        "symbol": symbol,
        "interval": interval,
        "chart_end_time": _to_iso(chart_end_time),
        "probabilities": probabilities,
        "up_probability": round(up_prob, 6),
        "down_probability": round(down_prob, 6),
    }

    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(event, ensure_ascii=False) + "\n")
    logger.info("Prediction logged: %s (UP %.2f%% / DOWN %.2f%%)", record_id, up_prob * 100, down_prob * 100)
    return record_id


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                logger.warning("Skipping malformed prediction row")
    return rows


def _save_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    _ensure_parent(path)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def auto_label_predictions(
    prediction_log_path: str | Path | None = None,
    dataset_dir: str | Path = "datasets",
    wait_hours: int = 1,
) -> dict[str, int]:
    """Resolve pending predictions with market data and append dataset rows."""
    path = Path(prediction_log_path) if prediction_log_path else _root() / "logs" / "predictions.jsonl"
    rows = _load_jsonl(path)
    if not rows:
        return {"resolved": 0, "pending": 0, "failed": 0}

    now = datetime.now(timezone.utc)
    resolved = failed = pending = 0

    for row in rows:
        if row.get("status") != "pending":
            continue

        try:
            chart_end = _from_iso(row["chart_end_time"])
            if now < (chart_end + timedelta(hours=wait_hours)):
                pending += 1
                continue

            symbol = row["symbol"]
            interval = row.get("interval") or "1m"
            current_price = fetch_price_at(symbol, interval, chart_end)
            if current_price is None:
                pending += 1
                continue

            future_time = chart_end + timedelta(hours=wait_hours)
            future_price = get_future_price(symbol, future_time, interval)
            if future_price is None:
                pending += 1
                continue

            realized_return = compute_return(current_price, future_price)
            label = compute_label_from_return(realized_return)

            dataset_record = {
                "image_path": row["image_path"],
                "upload_time": row.get("created_at"),
                "chart_end_time": chart_end.isoformat(),
                "symbol": symbol,
                "interval": interval,
                "current_price": current_price,
                "future_return_1h": round(realized_return, 6),
                "label_1h": label,
                "source": "auto_label",
                "processing_version": "self_learning_v1",
            }
            append_record(dataset_record, dataset_dir=dataset_dir, dedup=True)
            row["status"] = "resolved"
            row["resolved_at"] = _to_iso(now)
            row["resolved_label"] = label
            row["future_price"] = future_price
            resolved += 1
        except Exception as exc:
            row["status"] = "failed"
            row["error"] = str(exc)
            failed += 1

    _save_jsonl(path, rows)
    logger.info("Auto-label complete. resolved=%d pending=%d failed=%d", resolved, pending, failed)
    return {"resolved": resolved, "pending": pending, "failed": failed}


def should_trigger_retrain(threshold: int = 200, dataset_dir: str | Path = "datasets") -> bool:
    return get_record_count(dataset_dir=dataset_dir) >= threshold
