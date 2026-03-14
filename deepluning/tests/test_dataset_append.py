"""Unit tests for dataset builder: append, dedup, shard."""

import json
import tempfile
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from modules.dataset_builder import append_record, get_record_count, FIELDS, _dedup_key


def test_append_record():
    with tempfile.TemporaryDirectory() as tmp:
        record = {
            "image_path": "/fake/img1.png",
            "chart_end_time": "2024-01-15T14:30:00",
            "chart_start_time": "2024-01-15T10:00:00",
            "symbol": "BTCUSDT",
            "interval": "1h",
            "candle_count": 5,
            "current_price": 42000.0,
            "label_1h": "up",
        }
        append_record(record, dataset_dir=tmp, shard_size=0, dedup=True)
        data_path = Path(tmp) / "dataset.json"
        assert data_path.exists()
        with open(data_path) as f:
            data = json.load(f)
        assert len(data) == 1
        assert data[0]["label_1h"] == "up"


def test_dedup():
    with tempfile.TemporaryDirectory() as tmp:
        record = {
            "image_path": "/fake/img1.png",
            "chart_end_time": "2024-01-15T14:30:00",
        }
        append_record(record, dataset_dir=tmp, dedup=True)
        append_record(record, dataset_dir=tmp, dedup=True)
        count = get_record_count(tmp)
        assert count == 1


def test_shard():
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(3):
            append_record(
                {"image_path": f"/fake/{i}.png", "chart_end_time": f"2024-01-15T{i}:00:00"},
                dataset_dir=tmp,
                shard_size=2,
                dedup=True,
            )
        files = list(Path(tmp).glob("dataset_*.json"))
        assert len(files) >= 1
