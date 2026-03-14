"""CLI: batch process images folder and run full pipeline."""

import argparse
from datetime import datetime
from pathlib import Path

from modules.dataset_builder import append_record, get_record_count
from modules.image_processor import preprocess_for_ocr
from modules.label_generator import compute_labels_1h_3h_6h
from modules.market_api import fetch_klines
from modules.ocr_extractor import extract_timestamps_from_image
from modules.utils import setup_logging

logger = setup_logging()

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg"}


def _resolve_folder(folder_arg: str) -> Path:
    """Resolve image folder from cwd, project root, or parent root."""
    folder = Path(folder_arg)
    if folder.is_absolute() and folder.exists():
        return folder

    candidates = [
        Path.cwd() / folder,
        Path(__file__).resolve().parent / folder,
        Path(__file__).resolve().parent.parent / folder,
    ]
    for c in candidates:
        if c.exists():
            return c

    return candidates[0]


def _discover_images(folder: Path) -> list[Path]:
    images: list[Path] = []
    for ext in SUPPORTED_EXTENSIONS:
        images.extend(folder.rglob(f"*{ext}"))
        images.extend(folder.rglob(f"*{ext.upper()}"))
    return sorted([p for p in images if p.is_file()])


def _get_config():
    try:
        from config import get_config
        return get_config()
    except ImportError:
        return {
            "default_symbol": "BTCUSDT",
            "shard_size": 0,
            "processing_version": "1.0",
        }


def get_current_price(symbol: str, chart_end_time: datetime, interval: str) -> float | None:
    """Close price of last candle at/before chart_end_time."""
    end_ts = int(chart_end_time.timestamp() * 1000)
    raw = fetch_klines(symbol=symbol, interval=interval, end_time=end_ts, limit=5)
    if not raw:
        return None
    return float(raw[-1]["close"])


def process_single_image(
    image_path: Path,
    symbol: str,
    source: str = "batch",
    save_chart_crops: bool = False,
) -> bool:
    """
    Process one image: preprocess -> OCR -> API -> 1h/3h/6h labels -> dataset append.
    """
    cfg = _get_config()
    try:
        preprocessed = preprocess_for_ocr(
            str(image_path),
            save_chart_crops=save_chart_crops,
            output_dir=Path("datasets") / "crops" if save_chart_crops else None,
        )
        timestamps, ocr_text, ocr_confidence, interval = extract_timestamps_from_image(
            str(image_path),
            preprocessed_image=preprocessed,
        )

        if not timestamps:
            logger.warning("Skipping %s: no timestamps", image_path.name)
            return False

        chart_end_time = timestamps[-1]
        chart_start_time = timestamps[0]
        candle_count = len(timestamps)

        current_price = get_current_price(symbol, chart_end_time, interval)
        if current_price is None:
            logger.warning("Skipping %s: no current price", image_path.name)
            return False

        labels = compute_labels_1h_3h_6h(symbol, chart_end_time, current_price, interval)

        record = {
            "image_path": str(image_path.resolve()),
            "upload_time": datetime.utcnow().isoformat() + "Z",
            "chart_start_time": chart_start_time.isoformat(),
            "chart_end_time": chart_end_time.isoformat(),
            "symbol": symbol,
            "interval": interval,
            "candle_count": candle_count,
            "current_price": current_price,
            "future_return_1h": labels.get("future_return_1h"),
            "future_return_3h": labels.get("future_return_3h"),
            "future_return_6h": labels.get("future_return_6h"),
            "label_1h": labels.get("label_1h"),
            "label_3h": labels.get("label_3h"),
            "label_6h": labels.get("label_6h"),
            "ocr_text": ocr_text,
            "ocr_confidence": ocr_confidence,
            "source": source,
            "processing_version": cfg.get("processing_version", "1.0"),
        }
        shard_size = cfg.get("shard_size", 0)
        append_record(record, shard_size=shard_size)
        return True
    except Exception as e:
        logger.exception("Failed %s: %s", image_path, e)
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Chart OCR Dataset Pipeline")
    parser.add_argument("--process_folder", default="images", help="Folder with chart images")
    parser.add_argument("--symbol", default=None, help="Symbol (default from config)")
    parser.add_argument("--save_crops", action="store_true", help="Save chart/ROI crops")
    args = parser.parse_args()

    cfg = _get_config()
    symbol = args.symbol or cfg.get("default_symbol", "BTCUSDT")
    folder = _resolve_folder(args.process_folder)

    if not folder.exists():
        folder.mkdir(parents=True)
        logger.info("Created %s. Add images and run again.", folder.resolve())
        return

    paths = _discover_images(folder)
    if not paths:
        logger.info(
            "No images found in %s (supported: %s)",
            folder.resolve(),
            ", ".join(sorted(SUPPORTED_EXTENSIONS)),
        )
        return

    logger.info("Processing %d images from %s", len(paths), folder.resolve())
    success = 0
    for p in paths:
        if process_single_image(p, symbol=symbol, save_chart_crops=args.save_crops):
            success += 1
    logger.info("Done: %d / %d. Total records: %d", success, len(paths), get_record_count())


if __name__ == "__main__":
    main()
