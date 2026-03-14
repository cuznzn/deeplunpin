"""CLI for model training and self-learning settlement."""

import argparse

from modules.self_learning import settle_pending_predictions
from modules.trainer import train, should_retrain
from modules.dataset_builder import get_record_count
from modules.utils import setup_logging

logger = setup_logging()


def main() -> None:
    ap = argparse.ArgumentParser(description="Train chart model and run self-learning settlement")
    ap.add_argument("--train", action="store_true", help="Run training")
    ap.add_argument("--settle_predictions", action="store_true", help="Auto-label due predictions")
    ap.add_argument("--dataset_dir", default="datasets")
    ap.add_argument("--model", default="resnet18", choices=["resnet18", "efficientnet_b0"])
    ap.add_argument("--label_key", default="label_1h")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    args = ap.parse_args()

    records = get_record_count(args.dataset_dir)
    logger.info("Dataset records available: %d", records)

    if args.settle_predictions:
        result = settle_pending_predictions(dataset_dir=args.dataset_dir)
        logger.info("Settlement result: %s", result)

    if args.train:
        ckpt = train(
            dataset_dir=args.dataset_dir,
            model_name=args.model,
            label_key=args.label_key,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
        )
        logger.info("Training finished. checkpoint=%s", ckpt)
    else:
        if should_retrain():
            logger.info("Retrain threshold reached. Run with --train to retrain.")
        else:
            logger.info("Run with --train to train. --settle_predictions for auto labeling.")


if __name__ == "__main__":
    main()
