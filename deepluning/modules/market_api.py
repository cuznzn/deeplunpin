"""Market API: provider-agnostic klines with retry/timeout."""

from datetime import datetime
from typing import Any

from .market_providers import get_provider
from .utils import setup_logging

logger = setup_logging()


def _get_provider():
    try:
        from config import get_config
        cfg = get_config()
        name = cfg.get("market_provider", "binance")
        timeout = cfg.get("api_timeout", 10)
        retries = cfg.get("api_max_retries", 3)
    except ImportError:
        name, timeout, retries = "binance", 10, 3
    p = get_provider(name)
    if hasattr(p, "timeout"):
        p.timeout = timeout
    if hasattr(p, "max_retries"):
        p.max_retries = retries
    return p


def fetch_klines(
    symbol: str,
    interval: str,
    start_time: int | datetime | None = None,
    end_time: int | datetime | None = None,
    limit: int = 500,
) -> list[dict[str, Any]]:
    """
    Fetch OHLCV klines from configured provider.
    start_time/end_time: ms or datetime.
    """
    provider = _get_provider()
    start_ms = None
    end_ms = None
    if start_time is not None:
        start_ms = int(start_time.timestamp() * 1000) if isinstance(start_time, datetime) else start_time
    if end_time is not None:
        end_ms = int(end_time.timestamp() * 1000) if isinstance(end_time, datetime) else end_time

    return provider.fetch_klines(
        symbol=symbol,
        interval=interval,
        start_time_ms=start_ms,
        end_time_ms=end_ms,
        limit=limit,
    )
