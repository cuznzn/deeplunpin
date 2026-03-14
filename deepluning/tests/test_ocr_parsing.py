"""Unit tests for OCR parsing."""

import pytest
from datetime import datetime

# Add project to path
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from modules.ocr_extractor import (
    parse_time_patterns,
    detect_interval_from_ocr,
    parse_timestamp_from_filename,
)


def test_parse_time_patterns_yyyy_mm_dd():
    text = "2024-01-15 14:30"
    result = parse_time_patterns(text)
    assert len(result) >= 1
    assert result[0].year == 2024
    assert result[0].month == 1
    assert result[0].day == 15


def test_parse_time_patterns_hh_mm():
    text = "14:30 and 15:45"
    result = parse_time_patterns(text)
    assert len(result) >= 2


def test_detect_interval_from_ocr():
    assert detect_interval_from_ocr("chart 1h btc") == "1h"
    assert detect_interval_from_ocr("5m candle") == "5m"
    assert detect_interval_from_ocr("interval 15m") == "15m"
    assert detect_interval_from_ocr("4h timeframe") == "4h"
    assert detect_interval_from_ocr("no interval") is None


def test_parse_timestamp_from_filename():
    assert parse_timestamp_from_filename("2024-01-15_14-30.png") is not None
    assert parse_timestamp_from_filename("btcusdt_1h_2024-01-15_14-30.png") is not None
    assert parse_timestamp_from_filename("random.png") is None
