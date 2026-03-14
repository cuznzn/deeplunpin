"""PyTorch trainer: ResNet/EfficientNet for chart classification."""

import argparse
from datetime import datetime
from pathlib import Path
from typing import Any

from .dataset_builder import get_record_count
from .utils import setup_logging

logger = setup_logging()

LABEL_NAMES = ["strong_up", "up", "down", "strong_down"]
LABEL_TO_IDX = {l: i for i, l in enumerate(LABEL_NAMES)}


def _ensure_models_dir() -> Path:
    root = Path(__file__).resolve().parent.parent
    models = root / "models"
    models.mkdir(parents=True, exist_ok=True)
    return models


def train(
    dataset_dir: str | Path = "datasets",
    model_name: str = "resnet18",
    label_key: str = "label_1h",
    epochs: int = 20,
    batch_size: int = 16,
    lr: float = 1e-4,
    use_class_weights: bool = True,
) -> Path:
    """
    Train classification model. Saves checkpoint to models/checkpoint_YYYYMMDD.pt
    """
    try:
        import torch
        import torch.nn as nn
        from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
        from torchvision import transforms, models
    except ImportError:
        raise ImportError("Install PyTorch and torchvision: pip install torch torchvision")

    models_dir = _ensure_models_dir()
    dataset_path = Path(dataset_dir)

    records = []
    dataset_files = sorted(dataset_path.glob("dataset*.json"))
    if not dataset_files:
        logger.warning("No dataset files found in %s", dataset_path)
    for p in dataset_files:
        try:
            import json
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
            records.extend(data if isinstance(data, list) else [])
        except Exception as e:
            logger.warning("Skip %s: %s", p, e)

    valid = [r for r in records if r.get(label_key) and Path(r.get("image_path", "")).exists()]
    logger.info("Training samples: total=%d valid=%d label=%s", len(records), len(valid), label_key)
    if len(valid) < 10:
        logger.warning("Too few samples: %d. Need at least 10.", len(valid))
        return models_dir / "checkpoint_latest.pt"

    from PIL import Image
    import numpy as np

    class ChartDataset(Dataset):
        def __init__(self, records: list, transform, label_key: str):
            self.records = records
            self.transform = transform
            self.label_key = label_key

        def __len__(self):
            return len(self.records)

        def __getitem__(self, i):
            r = self.records[i]
            img = Image.open(r["image_path"]).convert("RGB")
            img = np.array(img)
            if len(img.shape) == 2:
                img = np.stack([img] * 3, axis=-1)
            img = Image.fromarray(img)
            x = self.transform(img)
            label = r.get(self.label_key, "down")
            y = LABEL_TO_IDX.get(label, 1)
            return x, y

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(5),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    transform_val = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    n_train = int(len(valid) * 0.8)
    train_recs = valid[:n_train]
    val_recs = valid[n_train:]

    train_ds = ChartDataset(train_recs, transform, label_key)
    val_ds = ChartDataset(val_recs, transform_val, label_key)

    if use_class_weights and train_recs:
        counts = {}
        for r in train_recs:
            l = r.get(label_key, "down")
            counts[l] = counts.get(l, 0) + 1
        total = len(train_recs)
        weights = []
        for r in train_recs:
            lbl = r.get(label_key, "down")
            class_count = counts.get(lbl, 1)
            weights.append(total / (len(LABEL_NAMES) * class_count))
        sampler = WeightedRandomSampler(weights, len(weights))
        train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, num_workers=0)
    else:
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    logger.info("Split: train=%d val=%d model=%s", len(train_recs), len(val_recs), model_name)

    if model_name.startswith("efficientnet"):
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(LABEL_NAMES))
    else:
        model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        model.fc = nn.Linear(model.fc.in_features, len(LABEL_NAMES))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    for ep in range(epochs):
        model.train()
        total_loss = 0.0
        for xs, ys in train_loader:
            xs, ys = xs.to(device), ys.to(device)
            opt.zero_grad()
            logits = model(xs)
            loss = criterion(logits, ys)
            loss.backward()
            opt.step()
            total_loss += loss.item()
        logger.info("Epoch %d train loss %.4f", ep + 1, total_loss / len(train_loader))

    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for xs, ys in val_loader:
            xs = xs.to(device)
            pred = model(xs).argmax(dim=1).cpu()
            correct += (pred == ys).sum().item()
            total += ys.size(0)
    logger.info("Val accuracy %.2f%%", 100 * correct / total if total else 0)

    stamp = datetime.now().strftime("%Y%m%d")
    ckpt_path = models_dir / f"checkpoint_{stamp}.pt"
    torch.save({
        "model_state": model.state_dict(),
        "label_names": LABEL_NAMES,
        "label_key": label_key,
    }, ckpt_path)
    latest = models_dir / "checkpoint_latest.pt"
    torch.save({
        "model_state": model.state_dict(),
        "label_names": LABEL_NAMES,
        "label_key": label_key,
    }, latest)
    logger.info("Saved %s", ckpt_path)
    return ckpt_path


def predict_proba(image_path: str | Path, model_path: str | Path | None = None) -> dict[str, float]:
    """
    Return {strong_up, up, down, strong_down} probabilities.
    """
    try:
        import torch
        from torchvision import transforms, models
        from PIL import Image
        import numpy as np
    except ImportError:
        raise ImportError("Install PyTorch and torchvision")

    root = Path(__file__).resolve().parent.parent
    models_dir = root / "models"
    path = model_path or models_dir / "checkpoint_latest.pt"
    if not path.exists():
        return {n: 0.25 for n in LABEL_NAMES}

    ckpt = torch.load(path, map_location="cpu")
    model = models.resnet18()
    model.fc = torch.nn.Linear(model.fc.in_features, len(LABEL_NAMES))
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    img = Image.open(image_path).convert("RGB")
    img = np.array(img)
    if len(img.shape) == 2:
        img = np.stack([img] * 3, axis=-1)
    img = Image.fromarray(img)
    x = transform(img).unsqueeze(0)
    with torch.no_grad():
        logits = model(x)
    probs = torch.softmax(logits, dim=1).squeeze().tolist()
    return {LABEL_NAMES[i]: float(p) for i, p in enumerate(probs)}


def should_retrain(threshold: int = 200) -> bool:
    return get_record_count() >= threshold
