"""Generate 5 sample candle chart images for testing (requires mplfinance)."""

import sys
from pathlib import Path
from datetime import datetime, timedelta

try:
    import mplfinance as mpf
    import pandas as pd
except ImportError:
    print("Install mplfinance: pip install mplfinance")
    sys.exit(1)

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "images"
OUT.mkdir(parents=True, exist_ok=True)


def make_ohlcv(n: int = 50) -> pd.DataFrame:
    import random
    base = 42000.0
    dates = pd.date_range(start="2024-01-15 10:00", periods=n, freq="1h")
    data = []
    p = base
    for i in range(n):
        o, p = p, p * (1 + random.uniform(-0.01, 0.01))
        h, l = max(o, p) * 1.005, min(o, p) * 0.995
        c = p
        data.append({"Open": o, "High": h, "Low": l, "Close": c, "Volume": 100 + i * 2})
    return pd.DataFrame(data, index=dates)


def main():
    for i in range(5):
        df = make_ohlcv(30 + i * 5)
        path = OUT / f"sample_chart_{i+1}.png"
        mpf.plot(df, type="candle", volume=True, savefig=str(path), style="charles")
        print("Saved", path)


if __name__ == "__main__":
    main()
