"""Binance market data provider."""

import time
from typing import Any

import requests

from .base import MarketProviderBase

BASE_URL = "https://api.binance.com/api/v3"


class BinanceProvider(MarketProviderBase):
    """Binance /api/v3/klines."""

    def __init__(
        self,
        timeout: int = 10,
        max_retries: int = 3,
    ):
        self.timeout = timeout
        self.max_retries = max_retries

    def _request(self, url: str, params: dict[str, Any]) -> requests.Response:
        for attempt in range(self.max_retries):
            try:
                resp = requests.get(url, params=params, timeout=self.timeout)
                if resp.status_code == 429:
                    wait = 60
                    retry_after = resp.headers.get("Retry-After")
                    if retry_after and retry_after.isdigit():
                        wait = int(retry_after)
                    time.sleep(wait)
                    continue
                return resp
            except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as e:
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
        params: dict[str, Any] = {"symbol": symbol, "interval": interval, "limit": limit}
        if start_time_ms is not None:
            params["startTime"] = start_time_ms
        if end_time_ms is not None:
            params["endTime"] = end_time_ms

        url = f"{BASE_URL}/klines"
        resp = self._request(url, params)
        resp.raise_for_status()
        raw = resp.json()

        result = []
        for k in raw:
            result.append({
                "open_time": k[0],
                "open": float(k[1]),
                "high": float(k[2]),
                "low": float(k[3]),
                "close": float(k[4]),
                "volume": float(k[5]),
            })
        return result
