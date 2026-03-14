"""Flask web app: upload, predict, delayed auto-labeling, retrain scheduling."""

from __future__ import annotations

import os
import uuid
from datetime import datetime, timedelta
from pathlib import Path

from apscheduler.schedulers.background import BackgroundScheduler
from flask import Flask, jsonify, render_template, request

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

# Ensure project root on path
_root = Path(__file__).resolve().parent.parent
import sys

if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from modules.dataset_builder import append_record
from modules.image_processor import preprocess_for_ocr
from modules.label_generator import compute_labels_1h_3h_6h
from modules.market_api import fetch_klines
from modules.ocr_extractor import extract_timestamps_from_image
from modules.self_learning import log_prediction, resolve_due_predictions, retrain_if_needed
from modules.trainer import predict_proba, train
from modules.utils import setup_logging

logger = setup_logging()
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16MB

UPLOADS = _root / "uploads"
UPLOADS.mkdir(parents=True, exist_ok=True)
_status: dict[str, dict] = {}


def _get_config():
    try:
        from config import get_config

        return get_config()
    except ImportError:
        return {
            "default_symbol": "BTCUSDT",
            "processing_version": "1.0",
            "retrain_threshold": 200,
        }


def get_current_price(symbol: str, chart_end_time: datetime, interval: str) -> float | None:
    raw = fetch_klines(symbol=symbol, interval=interval, end_time=chart_end_time, limit=5)
    if not raw:
        return None
    return float(raw[-1]["close"])


def _process_uploaded_image(image_path: Path, record_id: str, symbol: str = "BTCUSDT") -> None:
    """Background job: OCR -> API -> labels -> dataset."""
    try:
        preprocessed = preprocess_for_ocr(str(image_path))
        timestamps, ocr_text, ocr_confidence, interval = extract_timestamps_from_image(
            str(image_path), preprocessed_image=preprocessed
        )
        if not timestamps:
            _status[record_id] = {"status": "failed", "error": "No timestamps"}
            return
        chart_end_time = timestamps[-1]
        chart_start_time = timestamps[0]
        current_price = get_current_price(symbol, chart_end_time, interval)
        if current_price is None:
            _status[record_id] = {"status": "failed", "error": "No current price"}
            return
        labels = compute_labels_1h_3h_6h(symbol, chart_end_time, current_price, interval)
        cfg = _get_config()
        record = {
            "image_path": str(image_path),
            "upload_time": datetime.utcnow().isoformat() + "Z",
            "chart_start_time": chart_start_time.isoformat(),
            "chart_end_time": chart_end_time.isoformat(),
            "symbol": symbol,
            "interval": interval,
            "candle_count": len(timestamps),
            "current_price": current_price,
            "future_return_1h": labels.get("future_return_1h"),
            "future_return_3h": labels.get("future_return_3h"),
            "future_return_6h": labels.get("future_return_6h"),
            "label_1h": labels.get("label_1h"),
            "label_3h": labels.get("label_3h"),
            "label_6h": labels.get("label_6h"),
            "ocr_text": ocr_text,
            "ocr_confidence": ocr_confidence,
            "source": "upload",
            "processing_version": cfg.get("processing_version", "1.0"),
        }
        append_record(record)
        _status[record_id] = {"status": "labeled", "labels": labels}
        logger.info("Upload processed: %s labels=%s", image_path.name, labels)
    except Exception as e:
        logger.exception("Label job failed: %s", e)
        _status[record_id] = {"status": "failed", "error": str(e)}


def _run_self_learning_tick() -> None:
    """Periodic background task to resolve pending predictions and trigger retraining."""
    cfg = _get_config()
    resolved, failed = resolve_due_predictions(store_path=_root / "datasets" / "predictions.json")
    if resolved or failed:
        logger.info("Self-learning tick: resolved=%d failed=%d", resolved, failed)

    try:
        retrain_if_needed(
            threshold=int(cfg.get("retrain_threshold", 200)),
            train_func=train,
            dataset_dir=_root / "datasets",
            model_name="resnet18",
            label_key="label_1h",
            epochs=3,
            batch_size=16,
            lr=1e-4,
        )
    except Exception as e:
        logger.warning("Retrain tick failed: %s", e)


@app.route("/")
def index():
    return render_template("upload.html")


@app.route("/upload", methods=["POST"])
def upload():
    f = request.files.get("file")
    if not f or f.filename == "":
        return jsonify({"error": "No file"}), 400
    ext = Path(f.filename).suffix.lower()
    if ext not in (".png", ".jpg", ".jpeg"):
        return jsonify({"error": "Invalid format"}), 400
    record_id = str(uuid.uuid4())
    path = UPLOADS / f"{record_id}{ext}"
    f.save(path)
    symbol = request.form.get("symbol") or _get_config().get("default_symbol", "BTCUSDT")
    _status[record_id] = {"status": "pending", "path": str(path)}
    scheduler = app.config.get("scheduler")
    if scheduler:
        scheduler.add_job(
            _process_uploaded_image,
            "date",
            run_date=datetime.now() + timedelta(seconds=2),
            args=[path, record_id, symbol],
        )
    logger.info("Upload accepted: %s (%s)", path.name, symbol)
    return jsonify({"record_id": record_id, "message": "Uploaded. Labeling scheduled."})


@app.route("/predict", methods=["POST"])
def predict():
    f = request.files.get("file")
    if not f or f.filename == "":
        return jsonify({"error": "No file"}), 400
    ext = Path(f.filename).suffix.lower()
    if ext not in (".png", ".jpg", ".jpeg"):
        return jsonify({"error": "Invalid format"}), 400

    symbol = request.form.get("symbol") or _get_config().get("default_symbol", "BTCUSDT")
    interval = request.form.get("interval") or "1m"

    path = UPLOADS / f"predict_{uuid.uuid4()}{ext}"
    f.save(path)
    try:
        probs = predict_proba(path)
        up_prob = float(probs.get("strong_up", 0.0) + probs.get("up", 0.0))
        down_prob = float(probs.get("down", 0.0) + probs.get("strong_down", 0.0))
        prediction_id = log_prediction(
            image_path=path,
            symbol=symbol,
            interval=interval,
            up_probability=up_prob,
            down_probability=down_prob,
            horizon_hours=1,
            source="web_predict",
            store_path=_root / "datasets" / "predictions.json",
        )

        logger.info(
            "Prediction generated: id=%s symbol=%s up=%.2f down=%.2f",
            prediction_id,
            symbol,
            up_prob,
            down_prob,
        )

        return jsonify(
            {
                "prediction_id": prediction_id,
                "symbol": symbol,
                "interval": interval,
                "up_probability": round(up_prob, 4),
                "down_probability": round(down_prob, 4),
                "probabilities": probs,
                "message": f"UP probability: {up_prob * 100:.1f}% | DOWN probability: {down_prob * 100:.1f}%",
            }
        )
    finally:
        # Keep file for future auto-labeling feedback loop.
        pass


@app.route("/status/<record_id>")
def status(record_id):
    s = _status.get(record_id, {"status": "unknown"})
    return jsonify(s)


def run() -> None:
    scheduler = BackgroundScheduler()
    app.config["scheduler"] = scheduler
    scheduler.add_job(_run_self_learning_tick, "interval", minutes=5)
    scheduler.start()
    port = int(os.getenv("PORT", 5000))
    logger.info("Starting web app on http://127.0.0.1:%d", port)
    app.run(host="0.0.0.0", port=port, debug=False)


if __name__ == "__main__":
    run()
