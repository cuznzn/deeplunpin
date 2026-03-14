"""CLI for model training and retrain checks."""

import argparse

from modules.dataset_builder import get_record_count
from modules.trainer import train, should_retrain
from modules.utils import setup_logging

logger = setup_logging()


def main() -> None:
    ap = argparse.ArgumentParser(description="Train chart classifier or check retrain threshold")
    ap.add_argument("--train", action="store_true", help="Run training")
    ap.add_argument("--check", action="store_true", help="Only check whether retraining is needed")
    ap.add_argument("--dataset_dir", default="datasets")
    ap.add_argument("--model", default="resnet18", choices=["resnet18", "efficientnet_b0"])
    ap.add_argument("--label_key", default="label_1h")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    args = ap.parse_args()

    dataset_count = get_record_count(args.dataset_dir)
    logger.info("Dataset records found: %d in %s", dataset_count, args.dataset_dir)

    if args.train:
        logger.info(
            "Training start: model=%s label_key=%s epochs=%d batch_size=%d lr=%g",
            args.model,
            args.label_key,
            args.epochs,
            args.batch_size,
            args.lr,
        )
        ckpt = train(
            dataset_dir=args.dataset_dir,
            model_name=args.model,
            label_key=args.label_key,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
        )
        logger.info("Training finished. Checkpoint=%s", ckpt)
        return

    if args.check or not args.train:
        if should_retrain():
            logger.info("Retrain threshold reached. Run with --train to retrain.")
        else:
            logger.info("Retrain threshold not reached yet.")
        logger.info("Use --train to start model training.")


if __name__ == "__main__":
    main()
