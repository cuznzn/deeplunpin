"""Bybit market data provider (v5 API)."""

import time
from typing import Any

import requests

from .base import MarketProviderBase

BASE_URL = "https://api.bybit.com"
# Bybit v5 uses: 1, 3, 5, 15, 30, 60, 120, 240, 360, 720, D, W, M
BINANCE_TO_BYBIT = {
    "1m": "1", "3m": "3", "5m": "5", "15m": "15", "30m": "30",
    "1h": "60", "2h": "120", "4h": "240", "6h": "360", "12h": "720",
    "1d": "D", "1w": "W",
}


class BybitProvider(MarketProviderBase):
    """Bybit v5 /v5/market/kline."""

    def __init__(
        self,
        timeout: int = 10,
        max_retries: int = 3,
    ):
        self.timeout = timeout
        self.max_retries = max_retries

    def normalize_interval(self, interval: str) -> str:
        return BINANCE_TO_BYBIT.get(interval.lower(), interval)

    def _request(self, url: str, params: dict[str, Any]) -> requests.Response:
        for attempt in range(self.max_retries):
            try:
                resp = requests.get(url, params=params, timeout=self.timeout)
                if resp.status_code == 429:
                    time.sleep(60)
                    continue
                return resp
            except (requests.exceptions.ConnectionError, requests.exceptions.Timeout):
                if attempt < self.max_retries - 1:
                    time.sleep(2**attempt)
                else:
                    raise
        return resp

    def fetch_klines(
        self,
        symbol: str,
        interval: str,
        start_time_ms: int | None = None,
        end_time_ms: int | None = None,
        limit: int = 500,
    ) -> list[dict[str, Any]]:
        bybit_interval = self.normalize_interval(interval)
        params: dict[str, Any] = {
            "category": "spot",
            "symbol": symbol,
            "interval": bybit_interval,
            "limit": min(limit, 200),
        }
        if start_time_ms is not None:
            params["start"] = start_time_ms
        if end_time_ms is not None:
            params["end"] = end_time_ms

        url = f"{BASE_URL}/v5/market/kline"
        resp = self._request(url, params)
        resp.raise_for_status()
        data = resp.json()
        if data.get("retCode") != 0:
            raise RuntimeError(data.get("retMsg", "Bybit API error"))

        result = []
        for item in data.get("result", {}).get("list", []):
            # Bybit returns [startTime, open, high, low, close, volume, turnOver]
            result.append({
                "open_time": int(item[0]),
                "open": float(item[1]),
                "high": float(item[2]),
                "low": float(item[3]),
                "close": float(item[4]),
                "volume": float(item[5]),
            })
        result.reverse()  # Bybit returns newest first
        return result
