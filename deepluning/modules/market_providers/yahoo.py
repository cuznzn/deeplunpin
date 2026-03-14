"""Yahoo Finance market data provider via yfinance."""

from datetime import datetime
from typing import Any

from .base import MarketProviderBase

YAHOO_INTERVAL = {
    "1m": "1m", "5m": "5m", "15m": "15m", "30m": "30m",
    "1h": "1h", "2h": "2h", "4h": "1d", "6h": "1d", "12h": "1d",
    "1d": "1d", "1w": "1wk",
}

# BTCUSDT -> BTC-USD, ETHUSDT -> ETH-USD
def _yahoo_symbol(symbol: str) -> str:
    s = symbol.upper()
    if s.endswith("USDT"):
        return s[:-4] + "-USD"
    if s.endswith("USD"):
        return s[:-3] + "-USD"
    return s


class YahooProvider(MarketProviderBase):
    """Yahoo Finance via yfinance. Intervals may be limited (e.g. 1m needs period 7d max)."""

    def __init__(self, timeout: int = 10, max_retries: int = 3):
        self.timeout = timeout
        self.max_retries = max_retries

    def normalize_interval(self, interval: str) -> str:
        return YAHOO_INTERVAL.get(interval.lower(), "1h")

    def fetch_klines(
        self,
        symbol: str,
        interval: str,
        start_time_ms: int | None = None,
        end_time_ms: int | None = None,
        limit: int = 500,
    ) -> list[dict[str, Any]]:
        try:
            import yfinance as yf
        except ImportError:
            raise ImportError("Install yfinance: pip install yfinance")

        yf_symbol = _yahoo_symbol(symbol)
        ticker = yf.Ticker(yf_symbol)

        start_dt = datetime.utcfromtimestamp(start_time_ms / 1000) if start_time_ms else None
        end_dt = datetime.utcfromtimestamp(end_time_ms / 1000) if end_time_ms else None

        period = "7d" if interval in ("1m", "5m", "15m", "30m") else "1mo"
        if start_dt and end_dt:
            df = ticker.history(start=start_dt, end=end_dt, interval=self.normalize_interval(interval))
        else:
            df = ticker.history(period=period, interval=self.normalize_interval(interval))

        if df is None or df.empty:
            return []

        result = []
        for ts, row in df.iterrows():
            result.append({
                "open_time": int(ts.timestamp() * 1000),
                "open": float(row["Open"]),
                "high": float(row["High"]),
                "low": float(row["Low"]),
                "close": float(row["Close"]),
                "volume": float(row["Volume"]) if "Volume" in row else 0.0,
            })
        return result[:limit]
