"""Abstract base for market data providers."""

from abc import ABC, abstractmethod
from typing import Any


class MarketProviderBase(ABC):
    """Base class for OHLCV kline providers."""

    @abstractmethod
    def fetch_klines(
        self,
        symbol: str,
        interval: str,
        start_time_ms: int | None = None,
        end_time_ms: int | None = None,
        limit: int = 500,
    ) -> list[dict[str, Any]]:
        """
        Fetch OHLCV klines. Returns list of dicts:
        [{open_time, open, high, low, close, volume}, ...]
        """
        pass

    def normalize_interval(self, interval: str) -> str:
        """Convert to provider-specific interval format. Override if needed."""
        return interval
