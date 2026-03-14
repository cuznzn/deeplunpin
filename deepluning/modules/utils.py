"""Shared utilities: logging setup and guess_candle_interval."""

import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    pass

# Standard interval (seconds) -> Binance interval string
INTERVAL_SECONDS_MAP = {
    60: "1m",
    180: "3m",
    300: "5m",
    900: "15m",
    1800: "30m",
    3600: "1h",
    7200: "2h",
    14400: "4h",
    21600: "6h",
    28800: "8h",
    43200: "12h",
    86400: "1d",
    259200: "3d",
    604800: "1w",
}

STANDARD_INTERVALS_SEC = sorted(INTERVAL_SECONDS_MAP.keys())


def setup_logging(
    log_dir: str | None = None,
    log_file: str = "pipeline.log",
) -> logging.Logger:
    """Configure logging to file and console."""
    try:
        from config import get_project_root
        root = get_project_root()
    except ImportError:
        root = Path.cwd()
    logs_path = Path(log_dir) if log_dir else root / "logs"
    logs_path = logs_path if logs_path.is_absolute() else root / logs_path
    logs_path.mkdir(parents=True, exist_ok=True)
    log_filepath = logs_path / log_file

    logger = logging.getLogger("chart_ocr_pipeline")
    logger.setLevel(logging.INFO)

    if logger.handlers:
        return logger

    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")

    fh = logging.FileHandler(log_filepath, encoding="utf-8")
    fh.setLevel(logging.INFO)
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(formatter)
    logger.addHandler(ch)

    return logger


def guess_candle_interval(timestamps: list[int]) -> str:
    """
    Infer candle interval from OHLCV timestamps.
    Returns Binance-style interval string (e.g. '1m', '5m', '15m', '1h', '4h', '1d').
    Uses most frequent delta for robustness.
    """
    if not timestamps or len(timestamps) < 2:
        return "1m"

    diffs = [timestamps[i + 1] - timestamps[i] for i in range(len(timestamps) - 1)]
    sorted_diffs = sorted(diffs)
    median_sec = sorted_diffs[len(diffs) // 2]

    if median_sec in INTERVAL_SECONDS_MAP:
        return INTERVAL_SECONDS_MAP[median_sec]

    best = STANDARD_INTERVALS_SEC[0]
    best_diff = abs(median_sec - best)
    for s in STANDARD_INTERVALS_SEC:
        d = abs(median_sec - s)
        if d < best_diff:
            best_diff = d
            best = s
    return INTERVAL_SECONDS_MAP[best]
