"""CLI for training and self-learning maintenance."""

import argparse

from modules.lifecycle import auto_label_predictions, should_trigger_retrain
from modules.trainer import train
from modules.utils import setup_logging

logger = setup_logging(log_file="trainer.log")


def main() -> None:
    ap = argparse.ArgumentParser(description="Train model and run self-learning maintenance tasks")
    ap.add_argument("--train", action="store_true", help="Run model training")
    ap.add_argument("--auto_label", action="store_true", help="Resolve pending predictions into labeled dataset rows")
    ap.add_argument("--retrain_if_needed", action="store_true", help="Train only if dataset count passes threshold")
    ap.add_argument("--dataset_dir", default="datasets")
    ap.add_argument("--model", default="resnet18", choices=["resnet18", "efficientnet_b0"])
    ap.add_argument("--label_key", default="label_1h")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--retrain_threshold", type=int, default=200)
    ap.add_argument("--wait_hours", type=int, default=1, help="Hours to wait before auto-labeling a prediction")
    args = ap.parse_args()

    if args.auto_label:
        summary = auto_label_predictions(dataset_dir=args.dataset_dir, wait_hours=args.wait_hours)
        logger.info("Auto-label result: %s", summary)

    should_train = args.train
    if args.retrain_if_needed:
        should_train = should_trigger_retrain(args.retrain_threshold, dataset_dir=args.dataset_dir)
        if should_train:
            logger.info("Retrain triggered: dataset reached threshold %d", args.retrain_threshold)
        else:
            logger.info("Retrain skipped: threshold %d not reached", args.retrain_threshold)

    if should_train:
        ckpt = train(
            dataset_dir=args.dataset_dir,
            model_name=args.model,
            label_key=args.label_key,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
        )
        logger.info("Training finished. checkpoint=%s", ckpt)
    elif not args.auto_label:
        logger.info("No action requested. Use --train, --auto_label, or --retrain_if_needed.")


if __name__ == "__main__":
    main()
