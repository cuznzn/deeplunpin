"""CLI for training and self-learning maintenance."""

import argparse

from modules.dataset_builder import get_record_count
from modules.project_setup import ensure_project_structure
from modules.self_learning import maybe_retrain_from_new_data, reconcile_pending_predictions
from modules.trainer import train, should_retrain
from modules.utils import setup_logging

logger = setup_logging()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true", help="Run training")
    ap.add_argument("--reconcile", action="store_true", help="Resolve pending predictions into labels")
    ap.add_argument("--auto_retrain", action="store_true", help="Retrain automatically if threshold reached")
    ap.add_argument("--dataset_dir", default="datasets")
    ap.add_argument("--model", default="resnet18", choices=["resnet18", "efficientnet_b0"])
    ap.add_argument("--label_key", default="label_1h")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    args = ap.parse_args()

    ensure_project_structure()
    count = get_record_count(args.dataset_dir)
    logger.info("Current dataset records: %d", count)

    if args.reconcile:
        processed, labeled = reconcile_pending_predictions(dataset_dir=args.dataset_dir)
        logger.info("Reconcile complete: processed=%d labeled=%d", processed, labeled)

    if args.train:
        train(
            dataset_dir=args.dataset_dir,
            model_name=args.model,
            label_key=args.label_key,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
        )

    if args.auto_retrain:
        maybe_retrain_from_new_data(dataset_dir=args.dataset_dir)

    if not (args.train or args.reconcile or args.auto_retrain):
        if should_retrain(dataset_dir=args.dataset_dir):
            print("Retrain threshold reached. Run with --train or --auto_retrain.")
        else:
            print("No action selected. Use --train, --reconcile, or --auto_retrain.")


if __name__ == "__main__":
    main()
