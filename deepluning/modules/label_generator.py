"""Future price label generation with 1h/3h/6h and strong_up/down."""

from datetime import datetime, timedelta
from typing import Any

from .market_api import fetch_klines
from .utils import setup_logging

logger = setup_logging()

LABEL_HOURS = [1, 3, 6]
LOOK_AHEAD_SEC = 600


def _get_thresholds() -> dict[str, float]:
    try:
        from config import get_config
        return get_config().get("label_thresholds", {})
    except ImportError:
        return {
            "strong_up": 0.01,
            "up": 0.0,
            "down": -0.01,
            "strong_down": -0.01,
        }


def compute_return(current_price: float, future_price: float) -> float:
    """(future_close - current_close) / current_close"""
    if current_price <= 0:
        return 0.0
    return (future_price - current_price) / current_price


def compute_label_from_return(ret: float) -> str:
    """strong_up, up, down, strong_down based on config thresholds."""
    th = _get_thresholds()
    strong_up = th.get("strong_up", 0.01)
    up = th.get("up", 0.0)
    down = th.get("down", -0.01)
    strong_down = th.get("strong_down", -0.01)

    if ret > strong_up:
        return "strong_up"
    if ret > up:
        return "up"
    if ret > down:
        return "down"
    return "strong_down"


def fetch_future_prices(
    symbol: str,
    future_time: datetime,
    interval: str,
    look_ahead_sec: int = LOOK_AHEAD_SEC,
) -> list[dict[str, Any]]:
    """Fetch klines covering future_time ~ future_time + look_ahead."""
    future_ts = int(future_time.timestamp() * 1000)
    end_ts = future_ts + (look_ahead_sec * 1000)
    raw = fetch_klines(symbol=symbol, interval=interval, start_time=future_ts, end_time=end_ts, limit=20)
    return [
        {"open_time": k["open_time"], "close": k["close"]}
        for k in raw
    ]


def get_future_price(
    symbol: str,
    future_time: datetime,
    interval: str,
) -> float | None:
    """Close price of candle closest to future_time."""
    candles = fetch_future_prices(symbol, future_time, interval)
    if not candles:
        return None
    future_ts_ms = int(future_time.timestamp() * 1000)
    best = min(candles, key=lambda c: abs(c["open_time"] - future_ts_ms))
    return best["close"]


def compute_labels_1h_3h_6h(
    symbol: str,
    chart_end_time: datetime,
    current_price: float,
    interval: str,
) -> dict[str, Any]:
    """
    Compute future_return_Xh, label_Xh, confidence for 1h, 3h, 6h.
    Returns dict with future_return_1h, future_return_3h, future_return_6h,
    label_1h, label_3h, label_6h, future_price_1h, future_price_3h, future_price_6h.
    """
    result = {
        "future_return_1h": None,
        "future_return_3h": None,
        "future_return_6h": None,
        "label_1h": None,
        "label_3h": None,
        "label_6h": None,
        "future_price_1h": None,
        "future_price_3h": None,
        "future_price_6h": None,
    }
    for h in LABEL_HOURS:
        future_time = chart_end_time + timedelta(hours=h)
        fp = get_future_price(symbol, future_time, interval)
        if fp is None:
            continue
        ret = compute_return(current_price, fp)
        label = compute_label_from_return(ret)
        confidence = abs(ret)
        result[f"future_return_{h}h"] = round(ret, 6)
        result[f"label_{h}h"] = label
        result[f"future_price_{h}h"] = fp
    return result
