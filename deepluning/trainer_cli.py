"""CLI for trainer: python trainer_cli.py --train"""

import argparse
from modules.trainer import train, should_retrain

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true", help="Run training")
    ap.add_argument("--dataset_dir", default="datasets")
    ap.add_argument("--model", default="resnet18", choices=["resnet18", "efficientnet_b0"])
    ap.add_argument("--label_key", default="label_1h")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    args = ap.parse_args()
    if args.train:
        train(
            dataset_dir=args.dataset_dir,
            model_name=args.model,
            label_key=args.label_key,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
        )
    else:
        if should_retrain():
            print("Retrain threshold reached. Run with --train to retrain.")
        else:
            print("Run with --train to train.")

if __name__ == "__main__":
    main()
