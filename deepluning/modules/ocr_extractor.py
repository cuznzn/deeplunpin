"""OCR extraction: timestamps and interval from chart images."""

import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytesseract

# Tesseract path (Windows: set TESSERACT_CMD in .env)
_tesseract_cmd = os.getenv("TESSERACT_CMD")
if _tesseract_cmd:
    pytesseract.pytesseract.tesseract_cmd = _tesseract_cmd
from dateutil import parser as dateutil_parser
from pytesseract import Output

from .image_processor import preprocess_for_ocr
from .utils import guess_candle_interval, setup_logging

logger = setup_logging()

TIME_PATTERNS = [
    r"\d{4}-\d{2}-\d{2}\s+\d{1,2}:\d{2}(?::\d{2})?",
    r"\d{4}/\d{2}/\d{2}\s+\d{1,2}:\d{2}(?::\d{2})?",
    r"\b\d{1,2}:\d{2}(?::\d{2})?\b",
]

INTERVAL_PATTERN = re.compile(r"\b(1m|3m|5m|15m|30m|1h|2h|4h|6h|8h|12h|1d|3d|1w)\b", re.I)

# Filename timestamp patterns
FILENAME_DATE = re.compile(r"(\d{4})[-_]?(\d{2})[-_]?(\d{2})[-_]?(\d{1,2})[-_]?(\d{2})")
FILENAME_TIME = re.compile(r"(\d{1,2})[-_](\d{2})")


def detect_interval_from_ocr(text: str) -> str | None:
    """Detect candle interval from OCR text."""
    m = INTERVAL_PATTERN.search(text)
    return m.group(1).lower() if m else None


def parse_time_patterns(text: str) -> list[datetime]:
    """Parse datetime strings from text."""
    results = []
    seen = set()
    for pat in TIME_PATTERNS:
        for m in re.finditer(pat, text):
            s = m.group(0).strip()
            if s in seen:
                continue
            try:
                dt = dateutil_parser.parse(s)
                results.append(dt)
                seen.add(s)
            except (ValueError, TypeError):
                continue
    return sorted(results)


def parse_timestamp_from_filename(path: str | Path) -> datetime | None:
    """
    Extract timestamp from filename. Supports:
    - 2024-01-15_14-30
    - 20240115_1430
    - btcusdt_1h_2024-01-15_14-30.png
    """
    name = Path(path).stem
    m = FILENAME_DATE.search(name)
    if m:
        y, mo, d, h, mi = m.groups()
        try:
            return datetime(int(y), int(mo), int(d), int(h), int(mi))
        except ValueError:
            pass
    m2 = FILENAME_TIME.search(name)
    if m2:
        h, mi = m2.groups()
        try:
            from datetime import date, time
            return datetime.combine(date.today(), time(hour=int(h), minute=int(mi)))
        except (ValueError, TypeError):
            pass
    return None


def _ocr_with_confidence(img: np.ndarray, config: str) -> tuple[str, float]:
    data = pytesseract.image_to_data(img, config=config, output_type=Output.DICT)
    text = pytesseract.image_to_string(img, config=config)
    confs = [int(c) for c in data["conf"] if str(c).isdigit() and int(c) > 0]
    avg_conf = sum(confs) / len(confs) if confs else 0
    return text, avg_conf


def extract_timestamps_from_image(
    image_path: str,
    preprocessed_image: np.ndarray | None = None,
    manual_chart_end: datetime | None = None,
    manual_interval: str | None = None,
) -> tuple[list[datetime], str | None, float, str]:
    """
    Extract timestamps via OCR. PSM 6 vs 7 best-confidence.
    Returns (timestamps, ocr_text, ocr_confidence, interval).
    If manual_chart_end given, use it as sole timestamp (fallback).
    If manual_interval given, use it instead of OCR.
    """
    if preprocessed_image is None:
        preprocessed_image = preprocess_for_ocr(image_path)

    # PSM 6 vs 7 best-confidence
    best_text = ""
    best_conf = 0.0
    for config in ["--psm 6 --oem 3", "--psm 7 --oem 3"]:
        try:
            text, conf = _ocr_with_confidence(
                preprocessed_image if isinstance(preprocessed_image, np.ndarray) else preprocess_for_ocr(image_path),
                config,
            )
            if conf > best_conf and text.strip():
                best_conf = conf
                best_text = text
        except Exception as e:
            logger.warning("OCR %s failed: %s", config, e)

    if not best_text:
        try:
            best_text = pytesseract.image_to_string(
                preprocessed_image if isinstance(preprocessed_image, np.ndarray) else preprocess_for_ocr(image_path),
                config="--psm 6 --oem 3",
            )
        except Exception:
            pass

    timestamps = parse_time_patterns(best_text) if best_text else []

    # Filename fallback
    if not timestamps:
        dt = parse_timestamp_from_filename(image_path)
        if dt:
            timestamps = [dt]
            logger.info("Used timestamp from filename for %s", Path(image_path).name)

    # Manual fallback
    if manual_chart_end is not None:
        timestamps = [manual_chart_end]

    interval = manual_interval or detect_interval_from_ocr(best_text or "")
    if not interval and timestamps:
        ts_ints = [int(t.timestamp()) for t in timestamps]
        interval = guess_candle_interval(ts_ints)
    if not interval:
        interval = "1m"

    if timestamps:
        logger.info("Extracted %d timestamps from %s (conf=%.1f)", len(timestamps), Path(image_path).name, best_conf)
    else:
        logger.warning("No timestamps extracted from %s", image_path)

    return timestamps, best_text if best_text else None, best_conf, interval


def extract_interval_from_image(
    image_path: str,
    preprocessed_image: np.ndarray | None = None,
    timestamps: list[datetime] | None = None,
    manual_interval: str | None = None,
) -> str:
    """Get candle interval from OCR or timestamps or manual."""
    if manual_interval:
        return manual_interval
    if preprocessed_image is None:
        preprocessed_image = preprocess_for_ocr(image_path)
    try:
        text = pytesseract.image_to_string(
            preprocessed_image, config="--psm 6 --oem 3"
        )
    except Exception:
        text = ""
    interval = detect_interval_from_ocr(text)
    if interval:
        return interval
    if timestamps:
        return guess_candle_interval([int(t.timestamp()) for t in timestamps])
    return "1m"
