"""Fine-tune a DINOv2 backbone on K folds and average the folds for the test set.

    python -m src.vision.fold_finetune train --images Train --output runs/dinov2 --pretrained-policy allowed
    python -m src.vision.fold_finetune predict --run runs/dinov2 --images Test --sample sample_submission.csv --output submission.csv

``train`` takes the label from the folder name. Copies of one photo (rotated,
mirrored, noisy) stay in one fold, see ``image_groups``. Only the last blocks of
the backbone and a linear head are trained, for a fixed number of epochs, so the
out-of-fold score is not helped by picking the best epoch on the same images.
An interrupted run continues with the first unfinished fold.

Every fold predicts with its own head and the probabilities are averaged.
Features of different folds are never mixed: each fold has its own feature
space, so one classifier trained on all of them loses accuracy.

``predict --checkpoints FOLDER --classes A B C`` uses fold*.pt files made by a
notebook, saved as ``{"state": model.state_dict()}`` with ``backbone.*`` and a
``head`` of LayerNorm and Linear on the class token and the patch mean.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from src.vision.classification_baseline import IMAGENET, scores

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".webp", ".bmp")


@dataclass(frozen=True)
class FoldConfig:
    backbone: str = "facebook/dinov2-base"
    folds: int = 5
    epochs: int = 8
    batch_size: int = 32
    image_size: int = 224
    unfreeze_blocks: int = 2
    head_rate: float = 3e-4
    block_rate: float = 3e-5
    weight_decay: float = 1e-4
    copy_threshold: float = 0.93
    num_workers: int = 4
    seed: int = 42

    def __post_init__(self):
        if self.folds < 2:
            raise ValueError("folds must be at least 2.")
        if min(self.epochs, self.batch_size, self.unfreeze_blocks) < 1:
            raise ValueError("epochs, batch_size and unfreeze_blocks must be at least 1.")
        if self.num_workers < 0:
            raise ValueError("num_workers must be >= 0.")


# -------------------------------------------------------------------- images

def list_images(folder):
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Folder not found: {folder}")
    files = sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
    if not files:
        raise ValueError(f"No image found in {folder}")
    return files


def scan_labeled(folder, classes=None):
    """(files, labels, classes, number of images outside a class folder).

    Without ``classes`` the folders directly under ``folder`` are the classes.
    The deepest folder with a class name decides.
    """
    folder = Path(folder)
    files = list_images(folder)
    if not classes:
        classes = sorted({p.relative_to(folder).parts[0] for p in files
                          if len(p.relative_to(folder).parts) > 1})
    names = {c.lower(): c for c in classes}
    if len(names) < 2:
        raise ValueError("At least two class folders are required.")
    kept, labels = [], []
    for file in files:
        found = [names[p.lower()] for p in file.relative_to(folder).parts[:-1]
                 if p.lower() in names]
        if found:
            kept.append(file)
            labels.append(found[-1])
    missing = set(classes) - set(labels)
    if missing:
        raise ValueError(f"No image for class(es): {sorted(missing)}")
    return kept, labels, list(classes), len(files) - len(kept)


def drop_unreadable(files, labels):
    from PIL import Image
    good, bad = [], []
    for i, file in enumerate(files):
        try:
            with Image.open(file) as image:
                image.verify()
            good.append(i)
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
            bad.append(file)
    return [files[i] for i in good], [labels[i] for i in good], bad


def copies_with_other_labels(files, labels, groups):
    """Rows (group, file, label) of copies of one photo that disagree on the label."""
    seen = {}
    for file, label, group in zip(files, labels, groups):
        seen.setdefault(int(group), []).append((file, label))
    return [(g, str(f), y) for g, rows in seen.items()
            if len({y for _, y in rows}) > 1 for f, y in rows]


class Images:
    """Images stretched to a square (picklable for workers)."""

    def __init__(self, files, targets=None, size=224, augment=False):
        self.files = [str(f) for f in files]
        self.targets = list(targets) if targets is not None else [0] * len(self.files)
        self.size, self.augment, self._transform = size, augment, None

    def __len__(self):
        return len(self.files)

    def _build(self):
        from torchvision import transforms as t
        steps = [t.Resize((self.size, self.size))]
        if self.augment:
            steps = [
                t.RandomResizedCrop(self.size, scale=(0.7, 1.0), ratio=(0.8, 1.2)),
                t.RandomHorizontalFlip(), t.RandomVerticalFlip(), t.RandomRotation(15),
                t.ColorJitter(0.3, 0.3, 0.2, 0.05), t.RandomGrayscale(0.05),
            ]
        return t.Compose(steps + [t.ToTensor(), t.Normalize(*IMAGENET)])

    def __getitem__(self, i):
        from PIL import Image, ImageOps
        self._transform = self._transform or self._build()
        with Image.open(self.files[i]) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        return self._transform(image), self.targets[i]


# --------------------------------------------------------------------- model

def build_model(backbone, classes, unfreeze_blocks):
    """Linear head on the class token and the mean patch token of ``backbone``."""
    import torch
    from torch import nn

    class Classifier(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = backbone
            self.skip = 1 + getattr(backbone.config, "num_register_tokens", 0)
            width = backbone.config.hidden_size * 2
            self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, classes))
            nn.init.xavier_uniform_(self.head[1].weight)
            nn.init.zeros_(self.head[1].bias)
            for p in backbone.parameters():
                p.requires_grad = False
            for part in [*backbone.encoder.layer[-unfreeze_blocks:], backbone.layernorm]:
                for p in part.parameters():
                    p.requires_grad = True

        def forward(self, x):
            h = self.backbone(pixel_values=x).last_hidden_state
            return self.head(torch.cat([h[:, 0], h[:, self.skip:].mean(1)], 1))

    return Classifier()


def load_backbone(name):
    try:
        from transformers import AutoModel
    except ImportError as exc:
        raise RuntimeError("Install transformers first: pip install transformers") from exc
    return AutoModel.from_pretrained(name)


def load_state(model, path):
    """Load a fold file; it may leave out the frozen parameters."""
    import numpy as np
    import torch
    # A notebook may have stored its score as a numpy number next to the weights.
    number = np.dtype(np.float64)
    with torch.serialization.safe_globals([np.dtype, type(number), type(np.float64(0)),
                                           np.float64(0).__reduce__()[0]]):
        content = torch.load(path, map_location="cpu", weights_only=True)
    state = content.get("state", content) if isinstance(content, dict) else None
    if not state:
        raise ValueError(f"Not a fold checkpoint: {path}")
    missing, unexpected = model.load_state_dict(state, strict=False)
    trained = {n for n, p in model.named_parameters() if p.requires_grad}
    if unexpected or trained & set(missing):
        raise ValueError(f"{path} does not fit this backbone and head: "
                         f"{(list(unexpected) or sorted(trained & set(missing)))[:3]}")


def _device(name):
    import torch
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return name


def _loader(dataset, config, **options):
    from torch.utils.data import DataLoader
    return DataLoader(dataset, num_workers=config.num_workers, **options)


def train_fold(model, train_set, config, device, seed, log=print):
    """Class-weighted training with a cosine schedule for a fixed number of epochs."""
    import torch
    torch.manual_seed(seed)
    model.to(device)
    size = config.batch_size
    loader = _loader(train_set, config, batch_size=size, shuffle=True,
                     drop_last=len(train_set) > size)
    counts = torch.bincount(torch.tensor(train_set.targets),
                            minlength=model.head[1].out_features).float()
    weights = 1 / counts.clamp(min=1)
    loss_fn = torch.nn.CrossEntropyLoss(weight=(weights / weights.mean()).to(device))
    blocks = [p for p in model.backbone.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        [{"params": model.head.parameters(), "lr": config.head_rate},
         {"params": blocks, "lr": config.block_rate}], weight_decay=config.weight_decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, config.epochs * len(loader), eta_min=1e-7)
    cuda = str(device).startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)
    for epoch in range(config.epochs):
        model.train()
        total = seen = 0
        for images, y in loader:
            images, y = images.to(device), y.to(device)
            optimizer.zero_grad()
            with torch.autocast("cuda" if cuda else "cpu", torch.float16 if cuda else None,
                                enabled=cuda):
                loss = loss_fn(model(images), y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= before:      # the step was not skipped
                schedule.step()
            total += loss.item() * len(y)
            seen += len(y)
        log(f"  epoch {epoch + 1}/{config.epochs}  train loss {total / seen:.4f}")


def predict_probabilities(model, dataset, config, device):
    """Mean softmax over the image, its mirror image and its upside-down image."""
    import torch
    model.to(device).eval()
    cuda = str(device).startswith("cuda")
    out = []
    with torch.no_grad():
        for images, _ in _loader(dataset, config, batch_size=config.batch_size * 2):
            images = images.to(device)
            with torch.autocast("cuda" if cuda else "cpu", torch.float16 if cuda else None,
                                enabled=cuda):
                views = [model(v) for v in (images, images.flip(3), images.flip(2))]
            out.append(torch.stack([v.float().softmax(1) for v in views]).mean(0).cpu())
    return torch.cat(out).numpy()


# ------------------------------------------------------------- class weights

def tune_class_weights(probabilities, y, classes, rounds=3):
    """Factors per class that maximize macro F1; the first class stays at 1."""
    import numpy as np
    grid = np.geomspace(0.25, 4, 33)
    weights = np.ones(len(classes))
    best = scores(y, probabilities.argmax(1), classes)["macro_f1"]
    for _ in range(rounds):
        before = best
        for c in range(1, len(classes)):
            for value in grid:
                trial = weights.copy()
                trial[c] = value
                f1 = scores(y, (probabilities * trial).argmax(1), classes)["macro_f1"]
                if f1 > best + 1e-9:
                    best, weights = f1, trial
        if best == before:
            break
    return weights


def cross_tuned_predictions(probabilities, y, folds, classes):
    """Predictions of every fold with weights tuned on the other folds only."""
    import numpy as np
    predicted = np.zeros(len(y), int)
    for fold in np.unique(folds):
        held = folds == fold
        weights = tune_class_weights(probabilities[~held], y[~held], classes)
        predicted[held] = (probabilities[held] * weights).argmax(1)
    return predicted


# --------------------------------------------------------------------- train

def _write_csv(path, header, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def _plan(output, images, classes, config, log):
    """Files, labels, groups and folds; read back when the run is continued."""
    import numpy as np
    from sklearn.model_selection import StratifiedGroupKFold

    from src.vision.image_groups import group_images

    path = output / "folds.csv"
    settings = json.loads(json.dumps({"config": asdict(config), "images": str(images),
                                      "classes": classes}))
    if path.exists():
        saved = json.loads((output / "settings.json").read_text(encoding="utf-8"))
        wanted = {**settings, "classes": classes or saved["classes"]}
        # The number of workers does not change the result.
        for item in (saved, wanted):
            item["config"] = {k: v for k, v in item["config"].items() if k != "num_workers"}
        if any(saved[k] != wanted[k] for k in wanted):
            raise ValueError(f"{output} holds a run with other settings; use a new folder.")
        with path.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        log(f"Continuing the run in {output}")
        return ([r["file"] for r in rows], [r["label"] for r in rows],
                np.array([int(r["group"]) for r in rows]),
                np.array([int(r["fold"]) for r in rows]), saved["classes"])
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"The output folder is not empty: {output}")
    files, labels, classes, outside = scan_labeled(images, classes)
    files, labels, bad = drop_unreadable(files, labels)
    if outside or bad:
        log(f"Left out: {outside} outside a class folder, {len(bad)} unreadable")
    log(f"{len(files)} images {dict(Counter(labels))}; looking for copies of one photo ...")
    groups = np.asarray(group_images(files, config.copy_threshold))
    sizes = np.bincount(groups)
    log(f"{int(sizes[sizes > 1].sum())} images are copies in {int((sizes > 1).sum())} groups")
    folds = np.zeros(len(files), int)
    splitter = StratifiedGroupKFold(config.folds, shuffle=True, random_state=config.seed)
    for k, (_, held) in enumerate(splitter.split(files, labels, groups)):
        folds[held] = k
    for k in range(config.folds):
        absent = set(classes) - {y for y, f in zip(labels, folds) if f != k}
        if absent or not (folds == k).any():
            raise ValueError(f"Fold {k} cannot be trained, too few photos of {sorted(absent)}.")
    output.mkdir(parents=True, exist_ok=True)
    conflicts = copies_with_other_labels(files, labels, groups)
    _write_csv(output / "copies_with_other_labels.csv", ["group", "file", "label"], conflicts)
    if conflicts:
        log(f"WARNING: {len(conflicts)} copies have different labels, "
            "see copies_with_other_labels.csv")
    (output / "settings.json").write_text(json.dumps(
        {**settings, "classes": classes}, indent=2, ensure_ascii=False), encoding="utf-8")
    # Written last: this file marks a plan that is complete.
    _write_csv(path, ["file", "label", "group", "fold"], zip(files, labels, groups, folds))
    return [str(f) for f in files], labels, groups, folds, classes


def run_train(images, output, config=None, classes=None, device="auto",
              backbone_loader=load_backbone, log=print):
    import copy

    import numpy as np
    import torch

    config, output, device = config or FoldConfig(), Path(output), _device(device)
    files, labels, groups, folds, classes = _plan(output, images, classes, config, log)
    y = np.array([classes.index(label) for label in labels])
    source = None
    probabilities = np.zeros((len(y), len(classes)))
    for k in range(config.folds):
        held = np.nonzero(folds == k)[0]
        done, weights = output / f"oof{k}.npy", output / f"fold{k}.pt"
        if done.exists() and weights.exists():
            probabilities[held] = np.load(done)
            log(f"Fold {k + 1}/{config.folds} is already trained")
            continue
        log(f"Fold {k + 1}/{config.folds}")
        rest = np.nonzero(folds != k)[0]
        source = source or backbone_loader(config.backbone)
        torch.manual_seed(config.seed + k)
        model = build_model(copy.deepcopy(source), len(classes), config.unfreeze_blocks)
        train_fold(model, Images([files[i] for i in rest], y[rest].tolist(),
                                 config.image_size, augment=True),
                   config, device, config.seed + k, log)
        probabilities[held] = predict_probabilities(
            model, Images([files[i] for i in held], size=config.image_size), config, device)
        f1 = scores(y[held], probabilities[held].argmax(1), classes)["macro_f1"]
        log(f"  fold macro F1 {f1:.4f}")
        trained = {n for n, p in model.named_parameters() if p.requires_grad}
        torch.save({"state": {n: v.cpu() for n, v in model.state_dict().items()
                              if n in trained}}, weights)
        np.save(done, probabilities[held])
        del model
        if device != "cpu":
            torch.cuda.empty_cache()

    plain = scores(y, probabilities.argmax(1), classes)
    tuned = scores(y, cross_tuned_predictions(probabilities, y, folds, classes), classes)
    use = tuned["macro_f1"] > plain["macro_f1"]
    weights = tune_class_weights(probabilities, y, classes) if use else np.ones(len(classes))
    report = {
        "classes": classes, "images": len(y), "class_counts": dict(Counter(labels)),
        "images_that_are_copies": int(sum(n for n in Counter(groups.tolist()).values() if n > 1)),
        "fold_macro_f1": [scores(y[folds == k], probabilities[folds == k].argmax(1),
                                 classes)["macro_f1"] for k in range(config.folds)],
        "out_of_fold": plain, "out_of_fold_tuned": tuned,
        "class_weights": weights.tolist(),
    }
    (output / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    predicted, own = probabilities.argmax(1), probabilities[np.arange(len(y)), y]
    _write_csv(output / "out_of_fold.csv",
               ["file", "label", "predicted", *[f"prob_{c}" for c in classes]],
               ([f, label, classes[p], *[f"{v:.6f}" for v in row]] for f, label, p, row
                in zip(files, labels, predicted, probabilities)))
    # Images whose own label looks least likely to a model that never saw them.
    order = [i for i in np.argsort(own, kind="stable") if predicted[i] != y[i]]
    _write_csv(output / "label_suspects.csv",
               ["file", "label", "predicted", "prob_label", "prob_predicted"],
               ([files[i], labels[i], classes[predicted[i]], f"{own[i]:.4f}",
                 f"{probabilities[i].max():.4f}"] for i in order))
    log(summary(report))
    return report


def summary(report):
    plain, tuned = report["out_of_fold"], report["out_of_fold_tuned"]
    lines = ["", f"Out-of-fold macro F1 {plain['macro_f1']:.4f}, accuracy {plain['accuracy']:.4f}",
             f"With class weights tuned on the other folds: {tuned['macro_f1']:.4f}",
             "Class weights for the submission: " + ", ".join(
                 f"{c}={w:.3g}" for c, w in zip(report["classes"], report["class_weights"])),
             "Recall per class: " + ", ".join(
                 f"{c} {v:.3f}" for c, v in plain["recall"].items())]
    return "\n".join(lines)


# ------------------------------------------------------------------- predict

def submission_table(files, labels, sample=None):
    """Two columns, in the order and with the header of the sample when given."""
    import pandas as pd
    table = {}
    for file, label in zip(files, labels):
        for key in (Path(file).name.lower(), Path(file).stem.lower()):
            if table.setdefault(key, (str(file), label))[0] != str(file):
                table[key] = (None, None)      # two images share this name
    if sample is None:
        frame = pd.DataFrame({"filename": [Path(f).name for f in files], "label": labels})
    else:
        frame = pd.read_csv(sample, dtype=str, keep_default_na=False)
        if frame.shape[1] != 2:
            raise ValueError(f"The sample needs two columns, found {list(frame.columns)}")
        ids, target = frame.columns
        found = []
        for name in frame[ids]:
            base = name.replace("\\", "/").rsplit("/", 1)[-1].lower()
            file, label = table.get(base, (None, None))
            if file is None:
                raise ValueError(f"No single test image for sample id {name}")
            found.append(label)
        shown = set(frame[target].str.strip()) - {""}
        if shown and all(v.isdigit() for v in shown) and not all(v.isdigit() for v in labels):
            raise ValueError("The sample uses numbers as labels; give --label-values.")
        frame[target] = found
    return frame


def write_submission(frame, output):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="") as handle:     # never overwrite
        frame.to_csv(handle, index=False)


def run_predict(images, output, sample=None, run=None, checkpoints=None, classes=None,
                config=None, class_weights=None, label_values=None, device="auto",
                backbone_loader=load_backbone, log=print):
    import numpy as np

    if (run is None) == (checkpoints is None):
        raise ValueError("Give either --run or --checkpoints.")
    if Path(output).exists():
        raise FileExistsError(f"The file exists already: {output}")
    config, device = config or FoldConfig(), _device(device)
    if run is not None:
        run = Path(run)
        report = json.loads((run / "report.json").read_text(encoding="utf-8"))
        saved = json.loads((run / "settings.json").read_text(encoding="utf-8"))["config"]
        config = FoldConfig(**{**saved, "num_workers": config.num_workers,
                               "batch_size": config.batch_size})
        classes = report["classes"]
        class_weights = class_weights or report["class_weights"]
        folder, expected = run, config.folds
    else:
        if not classes:
            raise ValueError("--checkpoints needs --classes in the order used for training.")
        folder, expected = Path(checkpoints), None
    for name, values in (("--class-weights", class_weights), ("--label-values", label_values)):
        if values and len(values) != len(classes):
            raise ValueError(f"{name} needs one value per class: {classes}")
    paths = sorted(folder.glob("fold*.pt"))
    if not paths or (expected and len(paths) != expected):
        raise FileNotFoundError(f"{len(paths)} fold*.pt file(s) in {folder}")
    files = list_images(images)
    values = label_values or classes
    submission_table(files, [values[0]] * len(files), sample)      # fail before the long part
    log(f"{len(files)} images, {len(paths)} folds")
    dataset = Images(files, size=config.image_size)
    model = build_model(backbone_loader(config.backbone), len(classes), config.unfreeze_blocks)
    total = np.zeros((len(files), len(classes)))
    for path in paths:
        load_state(model, path)
        total += predict_probabilities(model, dataset, config, device)
        log(f"  {path.name} done")
    probabilities = total / len(paths)
    chosen = (probabilities * np.array(class_weights or [1.0] * len(classes))).argmax(1)
    write_submission(submission_table(files, [values[i] for i in chosen], sample), output)
    details = Path(output).with_name(Path(output).stem + "_probabilities.csv")
    _write_csv(details, ["file", *classes],
               ([f.name, *[f"{v:.6f}" for v in row]] for f, row in zip(files, probabilities)))
    counts = Counter(classes[i] for i in chosen)
    log("Predicted: " + ", ".join(f"{c} {counts[c]} ({counts[c] / len(files):.1%})"
                                  for c in classes))
    log(f"Submission: {output}")
    return probabilities


# ----------------------------------------------------------------------- CLI

def main(argv=None):
    d = FoldConfig()
    p = argparse.ArgumentParser(description="K-fold DINOv2 fine-tuning for image classes.")
    commands = p.add_subparsers(dest="command", required=True)
    t = commands.add_parser("train", help="train the folds and write the out-of-fold score")
    t.add_argument("--images", required=True, help="folder with one folder per class")
    t.add_argument("--output", required=True, help="new folder, or an interrupted run")
    t.add_argument("--classes", nargs="+", help="class folder names (default: all folders)")
    t.add_argument("--pretrained-policy", default="unknown",
                   choices=("allowed", "forbidden", "unknown"),
                   help="'allowed' only if the competition rules permit pretrained models")
    t.add_argument("--folds", type=int, default=d.folds)
    t.add_argument("--epochs", type=int, default=d.epochs)
    t.add_argument("--copy-threshold", type=float, default=d.copy_threshold,
                   help="similarity from which two images count as copies of one photo")
    t.add_argument("--seed", type=int, default=d.seed)
    q = commands.add_parser("predict", help="average the folds and write a submission")
    q.add_argument("--images", required=True, help="folder with the test images")
    q.add_argument("--output", required=True, help="new CSV file")
    q.add_argument("--sample", help="sample submission of the organizers")
    q.add_argument("--run", help="output folder of train")
    q.add_argument("--checkpoints", help="folder with fold*.pt of a notebook")
    q.add_argument("--classes", nargs="+", help="class order of the notebook")
    q.add_argument("--class-weights", nargs="+", type=float)
    q.add_argument("--label-values", nargs="+", help="values to write instead of the names")
    for c in (t, q):
        c.add_argument("--backbone", default=d.backbone)
        c.add_argument("--unfreeze-blocks", type=int, default=d.unfreeze_blocks)
        c.add_argument("--image-size", type=int, default=d.image_size)
        c.add_argument("--batch-size", type=int, default=d.batch_size)
        c.add_argument("--workers", type=int, default=d.num_workers)
        c.add_argument("--device", default="auto")
    a = p.parse_args(argv)
    common = {"backbone": a.backbone, "unfreeze_blocks": a.unfreeze_blocks,
              "image_size": a.image_size, "batch_size": a.batch_size,
              "num_workers": a.workers}
    try:
        if a.command == "train":
            if a.pretrained_policy != "allowed":
                raise ValueError("This needs a pretrained backbone. Check the competition rules, "
                                 "then add --pretrained-policy allowed.")
            run_train(a.images, a.output, FoldConfig(
                folds=a.folds, epochs=a.epochs, copy_threshold=a.copy_threshold,
                seed=a.seed, **common), a.classes, a.device)
        else:
            run_predict(a.images, a.output, a.sample, a.run, a.checkpoints, a.classes,
                        FoldConfig(**common), a.class_weights, a.label_values, a.device)
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
