"""Unit tests for market API with mocked requests."""

import json
import sys
from pathlib import Path
from unittest.mock import patch, MagicMock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from modules.market_providers.binance import BinanceProvider


def test_binance_fetch_klines_mock():
    mock_response = MagicMock()
    mock_response.json.return_value = [
        [1705312200000, "42000", "42100", "41900", "42050", "100.5"],
        [1705312260000, "42050", "42150", "42000", "42100", "120.3"],
    ]
    mock_response.raise_for_status = MagicMock()

    with patch("modules.market_providers.binance.requests.get", return_value=mock_response):
        provider = BinanceProvider(timeout=5, max_retries=1)
        result = provider.fetch_klines(
            symbol="BTCUSDT",
            interval="1m",
            start_time_ms=1705312200000,
            end_time_ms=1705312500000,
            limit=10,
        )
    assert len(result) == 2
    assert result[0]["open_time"] == 1705312200000
    assert result[0]["close"] == 42050.0
    assert result[0]["volume"] == 100.5
