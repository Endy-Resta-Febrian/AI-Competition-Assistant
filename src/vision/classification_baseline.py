"""Image classification baseline from a split manifest.

    python -m src.vision.classification_baseline --manifest split.csv --output runs/first

The manifest is a CSV with an image path (``absolute_path``, ``path`` or
``filename`` plus ``--image-root``), ``label`` and ``split`` (train and
validation / valid / val). ``group_id`` and ``sha256`` are optional; a value on
both sides of the split stops the run. Rows of any other split (test) are
counted but never opened.

Training uses augmentation, softened class balancing, a cosine schedule and
selects the epoch on the chosen metric. The report always compares the model
with the majority class, because on imbalanced data a model can look fine and
still lose to it.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

TRAIN_NAMES = ("train",)
VALID_NAMES = ("validation", "valid", "val")
PATH_COLUMNS = ("absolute_path", "path", "filename")
METRICS = ("macro_f1", "accuracy", "balanced_accuracy")
IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
HALF = ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))


@dataclass(frozen=True)
class ClassificationBaselineConfig:
    model_id: str = "mobilenet_v3_small"
    metric: str = "macro_f1"
    epochs: int = 30
    patience: int = 8
    batch_size: int = 32
    image_size: int = 224
    learning_rate: Optional[float] = None   # 1e-3 from scratch, 3e-4 pretrained
    weight_decay: float = 1e-2
    label_smoothing: float = 0.05
    balance: float = 0.5                    # 0 = natural classes, 1 = equal classes
    augment: bool = True
    pretrained_policy: str = "unknown"      # "allowed" uses ImageNet weights
    num_workers: int = 4
    device: str = "auto"
    seed: int = 42

    def __post_init__(self):
        if self.metric not in METRICS:
            raise ValueError(f"metric must be one of {METRICS}.")
        if not 0 <= self.balance <= 1:
            raise ValueError("balance must be between 0 and 1.")
        if self.batch_size < 2:
            raise ValueError("batch_size must be at least 2.")
        if self.image_size < 32:
            raise ValueError("image_size must be at least 32.")
        if self.num_workers < 0:
            raise ValueError("num_workers must be >= 0.")

    @property
    def pretrained(self):
        return self.pretrained_policy == "allowed"


# ------------------------------------------------------------------ manifest

def load_manifest(path, image_root=None):
    """Return (train rows, validation rows, number of other rows)."""
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("The manifest is empty.")
    missing = [c for c in ("label", "split") if c not in rows[0]]
    column = next((c for c in PATH_COLUMNS if c in rows[0]), None)
    if missing or column is None:
        raise ValueError(
            f"The manifest needs label, split and one of {PATH_COLUMNS}.")
    if image_root is not None and "filename" in rows[0]:
        column = "filename"
    train, valid, others = [], [], 0
    for row in rows:
        split = (row["split"] or "").strip().lower()
        side = train if split in TRAIN_NAMES else valid if split in VALID_NAMES else None
        if side is None:
            others += 1
            continue
        file = Path(row[column])
        if image_root is not None and not file.is_absolute():
            file = Path(image_root) / file
        if not (row["label"] or "").strip():
            raise ValueError(f"Row without a label: {file}")
        side.append({**row, "file": str(file)})
    if not train or not valid:
        raise ValueError("The manifest needs both train and validation rows.")
    for key in ("group_id", "sha256"):
        shared = ({r.get(key) for r in train} & {r.get(key) for r in valid}) - {None, ""}
        if shared:
            raise ValueError(
                f"{len(shared)} {key} value(s) are in both train and validation.")
    unseen = {r["label"] for r in valid} - {r["label"] for r in train}
    if unseen:
        raise ValueError(f"Validation classes missing from train: {sorted(unseen)}")
    absent = [r["file"] for r in train + valid if not Path(r["file"]).is_file()]
    if absent:
        raise FileNotFoundError(f"{len(absent)} image(s) not found, first: {absent[0]}")
    return train, valid, others


def apply_train_labels(train, valid, path):
    """Replace labels of train rows with reviewed ones; validation is left alone.

    The CSV needs ``image`` (or ``filename``) and ``label``, as written by
    ``/relabel apply``. Validation keeps the original labels, so scores stay
    comparable with earlier runs. Returns (rows, summary).
    """
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    name = next((c for c in ("image", "filename") if rows and c in rows[0]), None)
    if name is None or "label" not in rows[0]:
        raise ValueError("The label file needs the columns image (or filename) and label.")

    def base(text):
        return text.replace("\\", "/").rsplit("/", 1)[-1].lower()

    reviewed = {}
    for row in rows:
        label = (row["label"] or "").strip()
        if reviewed.setdefault(base(row[name]), label) != label:
            raise ValueError(f"The label file has two labels for {row[name]}.")
    known = {r["label"] for r in train}
    unknown = {v for v in reviewed.values() if v not in known}
    if unknown:
        raise ValueError(f"Unknown labels in the label file: {sorted(unknown)}")
    result, changes, matched = [], Counter(), 0
    for row in train:
        label = reviewed.get(base(row["file"]))
        matched += label is not None
        if label is not None and label != row["label"]:
            changes[f"{row['label']} -> {label}"] += 1
            row = {**row, "label": label}
        result.append(row)
    if not matched:
        raise ValueError("No image of the label file is in the train split.")
    lost = {r["label"] for r in valid} - {r["label"] for r in result}
    if lost:
        raise ValueError(f"The new labels leave no train image for: {sorted(lost)}")
    skipped = sum(reviewed.get(base(r["file"]), r["label"]) != r["label"] for r in valid)
    return result, {
        "file": str(path), "train_images_matched": matched,
        "train_labels_changed": sum(changes.values()), "changes": dict(changes),
        "validation_changes_ignored": skipped,
    }


def sample_weights(rows, classes, balance):
    """Per-row weights and the class distribution they produce.

    Class mass is count ** (1 - balance); inside a class every group has the
    same mass, so near-duplicates do not count several times.
    """
    counts = Counter(r["label"] for r in rows)
    mass = {c: counts[c] ** (1 - balance) for c in classes}
    total = sum(mass.values())
    share = {c: mass[c] / total for c in classes}
    keys = [(r["label"], r.get("group_id") or f"row{i}") for i, r in enumerate(rows)]
    sizes = Counter(keys)
    groups = Counter(label for label, _ in sizes)
    return [share[k[0]] / (groups[k[0]] * sizes[k]) for k in keys], share


class ManifestImages:
    """Letterboxed RGB images as normalized tensors (picklable for workers)."""

    def __init__(self, rows, classes, size, mean, std, augment=False):
        self.rows, self.size = rows, size
        self.index = {c: i for i, c in enumerate(classes)}
        self.mean, self.std, self.augment = mean, std, augment
        self._transform = None

    def __len__(self):
        return len(self.rows)

    def _build(self):
        from torchvision import transforms as t
        steps = []
        if self.augment:
            steps = [
                t.RandomResizedCrop(self.size, scale=(0.6, 1.0), ratio=(0.8, 1.25)),
                t.RandomHorizontalFlip(),
                t.RandomRotation(10, fill=(127, 127, 127)),
                t.ColorJitter(0.2, 0.2, 0.2, 0.02),
            ]
        return t.Compose(steps + [t.ToTensor(), t.Normalize(self.mean, self.std)])

    def __getitem__(self, i):
        from PIL import Image, ImageOps
        if self._transform is None:
            self._transform = self._build()
        row = self.rows[i]
        with Image.open(row["file"]) as source:
            source.draft("RGB", (self.size * 2, self.size * 2))   # faster JPEG decode
            image = ImageOps.exif_transpose(source).convert("RGB")
        image = ImageOps.pad(image, (self.size, self.size), color=(127, 127, 127))
        return self._transform(image), self.index[row["label"]]


# ------------------------------------------------------------------- metrics

def scores(y, predicted, classes):
    """Scores over all classes; a class never predicted has F1 0."""
    import numpy as np
    k = len(classes)
    confusion = np.zeros((k, k), int)
    np.add.at(confusion, (np.asarray(y), np.asarray(predicted)), 1)
    hit, support, called = np.diag(confusion), confusion.sum(1), confusion.sum(0)
    seen = support > 0
    recall = hit / np.maximum(support, 1)
    f1 = 2 * hit / np.maximum(support + called, 1)
    return {
        "accuracy": float(hit.sum() / max(1, support.sum())),
        "macro_f1": float(f1[seen].mean()),
        "balanced_accuracy": float(recall[seen].mean()),
        "recall": {c: float(recall[i]) for i, c in enumerate(classes)},
        "confusion_matrix": confusion.tolist(),
    }


def _predict(model, loader, device):
    import torch
    model.eval()
    out = []
    with torch.no_grad():
        for images, _ in loader:
            out.append(torch.softmax(model(images.to(device)), 1).cpu())
    return torch.cat(out).numpy()


# ----------------------------------------------------------------------- run

def run_classification_baseline(manifest, output, config=None, image_root=None,
                                factory=None, train_labels=None):
    import numpy as np
    import torch
    from torch.utils.data import DataLoader, WeightedRandomSampler

    from src.vision.model_factory import VisionModelFactory
    from src.vision.training_pipeline import (
        VisionTrainingConfig,
        VisionTrainingPipeline,
    )

    config = config or ClassificationBaselineConfig()
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"The output folder is not empty: {output}")
    train, valid, others = load_manifest(manifest, image_root)
    relabel = None
    if train_labels is not None:
        train, relabel = apply_train_labels(train, valid, train_labels)
    classes = sorted({r["label"] for r in train})
    if len(classes) < 2:
        raise ValueError("At least two classes are required.")
    factory = factory or VisionModelFactory(pretrained_policy=config.pretrained_policy)

    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)

    weights, share = sample_weights(train, classes, config.balance)
    counts = Counter(r["label"] for r in train)
    natural = np.array([counts[c] / len(train) for c in classes])
    # The model learns the sampled class distribution. Accuracy needs the
    # natural one back; macro F1 and balanced accuracy keep the balanced view.
    prior = (natural / np.array([share[c] for c in classes])
             if config.metric == "accuracy" else np.ones(len(classes)))

    mean, std = IMAGENET if config.pretrained else HALF
    common = {"batch_size": config.batch_size, "num_workers": config.num_workers,
              "pin_memory": torch.cuda.is_available(),
              "persistent_workers": config.num_workers > 0}
    train_set = ManifestImages(train, classes, config.image_size, mean, std, config.augment)
    valid_set = ManifestImages(valid, classes, config.image_size, mean, std)
    generator = torch.Generator().manual_seed(config.seed)
    train_loader = DataLoader(
        train_set, sampler=WeightedRandomSampler(weights, len(train), generator=generator),
        drop_last=len(train) % config.batch_size == 1 and len(train) > 1, **common)
    valid_loader = DataLoader(valid_set, shuffle=False, **common)
    y = [valid_set.index[r["label"]] for r in valid]

    def validate(model, loader, device):
        # The pipeline minimizes; printed and reported values are turned back.
        probabilities = _predict(model, loader, device) * prior
        return 1.0 - scores(y, probabilities.argmax(1), classes)[config.metric]

    output.mkdir(parents=True, exist_ok=True)
    rate = config.learning_rate or (3e-4 if config.pretrained else 1e-3)
    result = VisionTrainingPipeline(factory).fit(
        model_id=config.model_id,
        num_classes=len(classes),
        train_loader=train_loader,
        val_loader=valid_loader,
        config=VisionTrainingConfig(
            task_type="classification", epochs=config.epochs, learning_rate=rate,
            weight_decay=config.weight_decay, device=config.device,
            early_stopping_patience=config.patience, lr_schedule="cosine",
            warmup_epochs=min(1, config.epochs - 1),
            label_smoothing=config.label_smoothing),
        checkpoint_path=output / "model_best.pt",
        validation_fn=validate,
        describe_metric=lambda value: f"validation {config.metric}={1.0 - value:.4f}",
        pretrained=config.pretrained,
    )
    device = next(result.model.parameters()).device
    raw = _predict(result.model, valid_loader, device)
    adjusted = raw * prior
    adjusted = adjusted / adjusted.sum(1, keepdims=True)
    predicted = adjusted.argmax(1)
    model_scores = scores(y, predicted, classes)
    top = max(range(len(classes)), key=lambda i: natural[i])
    majority = scores(y, [top] * len(y), classes)
    better = {m: model_scores[m] > majority[m] for m in METRICS}
    warnings = list(result.warnings)
    if not better[config.metric]:
        warnings.append(
            f"The model does not beat always predicting '{classes[top]}' "
            f"on {config.metric}; do not submit it.")
    elif not better["accuracy"]:
        warnings.append(
            f"The model beats the majority class on {config.metric} but not on "
            "accuracy; if the competition scores accuracy, use --metric accuracy.")
    report = {
        "config": {**asdict(config), "learning_rate": rate},
        "initialization": "imagenet" if config.pretrained else "scratch",
        "classes": classes,
        "normalization": {"mean": mean, "std": std},
        "prior_adjustment": prior.tolist(),
        "train_images": len(train), "validation_images": len(valid),
        "other_images_not_opened": others,
        "train_class_counts": {c: counts[c] for c in classes},
        "sampled_class_share": share,
        "best_epoch": result.best_epoch, "epochs_completed": result.epochs_completed,
        "history": [{**h, "validation_metric": 1.0 - h["validation_metric"]}
                    for h in result.history],
        "model": model_scores, "majority_class": classes[top], "majority": majority,
        "train_relabel": relabel, "beats_majority": better, "warnings": warnings,
    }
    (output / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    with (output / "validation_predictions.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["file", "label", "predicted", *[f"prob_{c}" for c in classes]])
        for row, p, probs in zip(valid, predicted, adjusted):
            writer.writerow([row["file"], row["label"], classes[p], *[f"{v:.6f}" for v in probs]])
    (output / "summary.txt").write_text(summary_text(report), encoding="utf-8")
    return report


def summary_text(report):
    lines = [
        f"Model: {report['config']['model_id']} ({report['initialization']}), "
        f"best epoch {report['best_epoch']} of {report['epochs_completed']}",
        f"Selected on: {report['config']['metric']}",
        "",
        f"{'metric':<20}{'model':>8}{'majority':>10}",
    ]
    for m in METRICS:
        lines.append(f"{m:<20}{report['model'][m]:>8.4f}{report['majority'][m]:>10.4f}"
                     f"  {'better' if report['beats_majority'][m] else 'NOT better'}")
    lines += ["", "Recall per class:"]
    lines += [f"  {c}: {v:.4f}" for c, v in report["model"]["recall"].items()]
    relabel = report.get("train_relabel")
    if relabel:
        lines += ["", f"Train labels changed: {relabel['train_labels_changed']}"]
        lines += [f"  {pair}: {n}" for pair, n in sorted(relabel["changes"].items())]
        lines.append("Validation labels kept as they were "
                     f"({relabel['validation_changes_ignored']} suggested changes ignored).")
    lines += [f"WARNING: {w}" for w in report["warnings"]]
    return "\n".join(lines) + "\n"


def main(argv=None):
    d = ClassificationBaselineConfig()
    p = argparse.ArgumentParser(description="Train an image classification baseline.")
    p.add_argument("--manifest", required=True)
    p.add_argument("--output", required=True, help="new or empty folder")
    p.add_argument("--image-root", help="folder of the filename column")
    p.add_argument("--train-labels", help="CSV with image and label (from /relabel apply); "
                   "replaces labels of train images only")
    p.add_argument("--model", default=d.model_id, choices=("mobilenet_v3_small", "resnet18"))
    p.add_argument("--metric", default=d.metric, choices=METRICS)
    p.add_argument("--pretrained-policy", default=d.pretrained_policy,
                   choices=("allowed", "forbidden", "unknown"),
                   help="'allowed' only if the competition rules permit ImageNet weights")
    p.add_argument("--epochs", type=int, default=d.epochs)
    p.add_argument("--patience", type=int, default=d.patience)
    p.add_argument("--batch-size", type=int, default=d.batch_size)
    p.add_argument("--image-size", type=int, default=d.image_size)
    p.add_argument("--lr", type=float)
    p.add_argument("--balance", type=float, default=d.balance,
                   help="0 = natural class mix, 1 = equal classes")
    p.add_argument("--no-augment", action="store_true")
    p.add_argument("--workers", type=int, default=d.num_workers)
    p.add_argument("--device", default=d.device)
    p.add_argument("--seed", type=int, default=d.seed)
    a = p.parse_args(argv)
    try:
        report = run_classification_baseline(
            a.manifest, a.output, ClassificationBaselineConfig(
                model_id=a.model, metric=a.metric, epochs=a.epochs, patience=a.patience,
                batch_size=a.batch_size, image_size=a.image_size, learning_rate=a.lr,
                balance=a.balance, augment=not a.no_augment,
                pretrained_policy=a.pretrained_policy, num_workers=a.workers,
                device=a.device, seed=a.seed), a.image_root,
            train_labels=a.train_labels)
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(summary_text(report))
    return 0


if __name__ == "__main__":
    from src.run_log import tracker
    sys.exit(tracker.run("src.vision.classification_baseline", main))
