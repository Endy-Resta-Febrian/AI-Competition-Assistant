"""Fine-tune a pretrained semantic segmentation model for a panoptic competition.

    python -m src.vision.panoptic_finetune train --images train/images --annotations train/annotation.csv --stuff 1 --output runs/task4 --pretrained-policy allowed
    python -m src.vision.panoptic_finetune predict --run runs/task4 --images test/images --sample sample_submission.csv --output submission.csv

The model gives a class per pixel. Pixels of one *stuff* class are one segment;
every separate part of a *thing* class is its own segment. Two touching objects
of one class therefore become one; ``python -m src.vision.panoptic inspect``
tells how much score that costs on the training annotation.

``--model`` is ``segformer`` (NVIDIA license, read it before commercial use),
``upernet`` (ConvNeXt, MIT license), a Hub name of one of these families, or a
local folder. Training runs for a fixed number of epochs on K folds. Small or
unsure segments are left out by limits per class, chosen on the out-of-fold
predictions; the reported score uses limits chosen on the other folds.
An interrupted run continues with the first unfinished fold.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from src.vision import panoptic as pn
from src.vision.classification_baseline import IMAGENET

MODELS = {
    "segformer": "nvidia/segformer-b2-finetuned-ade-512-512",
    "upernet": "openmmlab/upernet-convnext-small",
}
FAMILIES = ("segformer", "upernet")
IGNORE = 255
SHARES = (0.0, 0.0001, 0.0002, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05)
CONFIDENCES = (0.0, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9)


@dataclass(frozen=True)
class PanopticConfig:
    model: str = MODELS["segformer"]
    folds: int = 5
    epochs: int = 40
    batch_size: int = 8
    image_size: int = 512
    backbone_rate: float = 6e-5
    head_rate: float = 6e-4
    weight_decay: float = 0.01
    copy_threshold: float = 0.93
    num_workers: int = 4
    seed: int = 42

    def __post_init__(self):
        if self.folds < 2:
            raise ValueError("folds must be at least 2.")
        if self.epochs < 1 or self.batch_size < 2:
            raise ValueError("epochs must be at least 1 and batch_size at least 2.")
        if self.image_size < 32 or self.image_size % 32:
            raise ValueError("image_size must be a multiple of 32.")
        if self.num_workers < 0:
            raise ValueError("num_workers must be >= 0.")


# -------------------------------------------------------------------- images

def _open(path):
    from PIL import Image
    with Image.open(path) as image:
        return image.convert("RGB")


def _normalize(array):
    import torch
    mean, std = (np.array(v, np.float32) for v in IMAGENET)
    return torch.from_numpy(((array.astype(np.float32) / 255 - mean) / std).transpose(2, 0, 1).copy())


def make_cache(folder, names, files, annotations, categories, longest):
    """Smaller copies for training, so that large photos are decoded only once."""
    from PIL import Image
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    pairs = []
    for i, (name, file) in enumerate(zip(names, files)):
        picture, classes = folder / f"{i}.jpg", folder / f"{i}.png"
        if not classes.exists():        # written last
            image = _open(file)
            labels = Image.fromarray(pn.class_map(annotations[name], categories, (image.height, image.width)))
            factor = min(1.0, longest / min(image.size))
            size = tuple(max(1, round(n * factor)) for n in image.size)
            image.resize(size, Image.Resampling.BILINEAR).save(picture, quality=95)
            partial = folder / f"{i}.part"
            labels.resize(size, Image.Resampling.NEAREST).save(partial, "PNG")
            partial.replace(classes)
        pairs.append((str(picture), str(classes)))
    return pairs


class Crops:
    """Random crops for training: scale, mirror, colour, darkness and blur (picklable for workers)."""

    def __init__(self, pairs, size):
        self.pairs, self.size = pairs, size

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        import torch
        from PIL import Image, ImageEnhance, ImageFilter
        # torch gives every worker and epoch its own numbers, numpy does not.
        rng = np.random.default_rng(int(torch.randint(2 ** 31, (1,))))
        image = _open(self.pairs[i][0])
        with Image.open(self.pairs[i][1]) as source:
            labels = source.copy()
        factor = self.size / min(image.size) * 2 ** rng.uniform(-1, 1)
        size = tuple(max(1, round(n * factor)) for n in image.size)
        image = image.resize(size, Image.Resampling.BILINEAR)
        labels = labels.resize(size, Image.Resampling.NEAREST)
        left, top = (int(rng.integers(0, max(1, n - self.size + 1))) for n in size)
        box = (left, top, min(left + self.size, size[0]), min(top + self.size, size[1]))
        image, labels = image.crop(box), labels.crop(box)
        for kind in (ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color):
            if rng.random() < 0.5:
                image = kind(image).enhance(float(rng.uniform(0.5, 1.5)))
        if rng.random() < 0.2:
            image = image.filter(ImageFilter.GaussianBlur(float(rng.uniform(0.5, 2.5))))
        pixels = np.zeros((self.size, self.size, 3), np.uint8)
        target = np.full((self.size, self.size), IGNORE, np.uint8)
        pixels[:image.height, :image.width] = np.asarray(image)
        target[:image.height, :image.width] = np.asarray(labels)
        if rng.random() < 0.5:
            pixels, target = pixels[:, ::-1], target[:, ::-1]
        return _normalize(pixels), torch.from_numpy(target.astype(np.int64))


# --------------------------------------------------------------------- model

def _check_family(config, name):
    if getattr(config, "model_type", "") not in FAMILIES:
        raise ValueError(f"{name} is a {getattr(config, 'model_type', '?')} model; use {' or '.join(MODELS)}.")


def load_model(name, classes, models_dir=None):
    """The pretrained model with a new output layer for ``classes`` classes."""
    import torch

    from src.pretrained.store import locate
    try:
        from transformers import AutoConfig, AutoModelForSemanticSegmentation
    except ImportError as exc:
        raise RuntimeError("Install transformers first: pip install transformers") from exc
    path, revision = locate(name, models_dir)
    local = path != name
    _check_family(AutoConfig.from_pretrained(path, local_files_only=local), name)
    model = AutoModelForSemanticSegmentation.from_pretrained(
        path, num_labels=classes, ignore_mismatched_sizes=True, dtype=torch.float32, local_files_only=local)
    model.source_revision = revision or getattr(model.config, "_commit_hash", None) or ""
    return model


def restore_model(run, checkpoint):
    """A trained fold. Needs only the files of the run, so it works without internet."""
    import torch
    from transformers import AutoConfig, AutoModelForSemanticSegmentation
    model = AutoModelForSemanticSegmentation.from_config(AutoConfig.from_pretrained(Path(run) / "model"))
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["state"])
    return model.float()


def _device(name):
    import torch
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return name


def _autocast(device):
    import torch
    cuda = str(device).startswith("cuda")
    return torch.autocast("cuda" if cuda else "cpu", torch.float16 if cuda else None, enabled=cuda)


def segmentation_loss(logits, target):
    """Cross entropy plus Dice over the classes that occur in the batch."""
    import torch
    from torch.nn import functional as f
    logits = f.interpolate(logits.float(), size=target.shape[-2:], mode="bilinear", align_corners=False)
    if not (target != IGNORE).any():
        return logits.sum() * 0
    entropy = f.cross_entropy(logits, target, ignore_index=IGNORE)
    valid = (target != IGNORE).unsqueeze(1)
    truth = f.one_hot(target.masked_fill(target == IGNORE, 0), logits.shape[1]).permute(0, 3, 1, 2) * valid
    share = logits.softmax(1) * valid
    common, total = (share * truth).sum((0, 2, 3)), (share + truth).sum((0, 2, 3))
    present = truth.sum((0, 2, 3)) > 0
    return entropy + (1 - 2 * common[present] / torch.clamp(total[present], min=1)).mean()


def train_fold(model, pairs, config, device, seed, log=print):
    import torch
    from torch.utils.data import DataLoader
    torch.manual_seed(seed)
    model.to(device)
    size = config.batch_size
    if len(pairs) < 2:
        raise ValueError("A fold needs at least 2 training images.")
    loader = DataLoader(Crops(pairs, config.image_size), batch_size=min(size, len(pairs)), shuffle=True,
                        drop_last=True, num_workers=config.num_workers,
                        persistent_workers=config.num_workers > 0)
    groups = {"backbone": [], "head": []}
    for name, p in model.named_parameters():
        pretrained = name.startswith(("segformer.", "backbone."))
        groups["backbone" if pretrained else "head"].append(p)
    optimizer = torch.optim.AdamW([{"params": groups["backbone"], "lr": config.backbone_rate},
                                   {"params": groups["head"], "lr": config.head_rate}],
                                  weight_decay=config.weight_decay)
    steps = config.epochs * len(loader)
    warmup = max(1, min(steps // 10, 200))
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min((s + 1) / warmup, max(0.0, 1 - s / steps) ** 0.9 + 1e-3))
    cuda = str(device).startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)
    for epoch in range(config.epochs):
        model.train()
        total = 0.0
        for images, target in loader:
            images, target = images.to(device), target.to(device)
            optimizer.zero_grad()
            with _autocast(device):
                logits = model(pixel_values=images).logits
            loss = segmentation_loss(logits, target)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= before:      # the step was not skipped
                schedule.step()
            total += loss.item()
        log(f"  epoch {epoch + 1}/{config.epochs}  train loss {total / len(loader):.4f}")


def predict_classes(models, path, image_size, device):
    """(class map, confidence) at the size of the image: mean of the models and of the mirror image."""
    import torch
    from PIL import Image
    from torch.nn import functional as f
    image = _open(path)
    width, height = image.size
    factor = image_size / min(width, height)
    # A very long picture would not fit in memory otherwise.
    factor = min(factor, 2.5 * image_size / max(width, height))
    size = tuple(max(32, round(n * factor / 32) * 32) for n in (width, height))
    x = _normalize(np.asarray(image.resize(size, Image.Resampling.BILINEAR)))[None].to(device)
    total = 0
    with torch.no_grad():
        for model in models:
            for view, mirrored in ((x, False), (x.flip(3), True)):
                with _autocast(device):
                    logits = model(pixel_values=view).logits
                share = logits.float().softmax(1)
                total = total + (share.flip(3) if mirrored else share)
        total = f.interpolate(total / (2 * len(models)), size=(height, width), mode="bilinear",
                              align_corners=False)
        confidence, classes = total[0].max(0)
    return classes.to(torch.uint8).cpu().numpy(), confidence.cpu().numpy()


# ------------------------------------------------- limits for small segments

def apply_rules(rows, rules):
    """``(category, iou)`` of the candidate segments that pass the limits."""
    return [(r["category"], r["iou"]) for r in rows
            if r["share"] >= rules[r["category"]][0] and r["confidence"] >= rules[r["category"]][1]]


def choose_rules(rows, truth, categories):
    """Limits per class with the highest PQ. Classes do not influence each other."""
    rules = {}
    for c in categories:
        own = [r for r in rows if r["category"] == c]
        share, confidence, iou = (np.array([r[k] for r in own], float) for k in ("share", "confidence", "iou"))
        best, rules[c] = -1.0, (0.0, 0.0)
        for least in SHARES:
            for sure in CONFIDENCES:
                keep = iou[(share >= least) & (confidence >= sure)]
                tp = int((keep > 0.5).sum())
                below = tp + (len(keep) - tp) / 2 + (truth.get(c, 0) - tp) / 2
                pq = keep[keep > 0.5].sum() / below if below else 0.0
                if pq > best + 1e-9:
                    best, rules[c] = pq, (least, sure)
    return rules


def _score(rows_with_rules, truth_by_image):
    """PQ of all images together, and the mean of the PQ per image."""
    kept = {name: [] for name in truth_by_image}
    for rows, rules in rows_with_rules:
        for r in rows:
            kept[r["image"]] += apply_rules([r], rules)
    everything = pn.panoptic_quality([p for v in kept.values() for p in v],
                                     sum((Counter(t) for t in truth_by_image.values()), Counter()))
    single = [pn.panoptic_quality(kept[n], t)["pq"] for n, t in truth_by_image.items()]
    return {**everything, "mean_pq_per_image": float(np.mean(single))}


# --------------------------------------------------------------------- train

def _plan(names, files, annotations, categories, config, log):
    """Fold per image. Copies of one photo share a fold; the rarest class of an image is spread out."""
    from sklearn.model_selection import StratifiedGroupKFold

    from src.vision.image_groups import group_images
    groups = np.asarray(group_images(files, config.copy_threshold))
    copies = sum(n for n in Counter(groups.tolist()).values() if n > 1)
    log(f"{copies} of {len(names)} images are copies of another one and stay in one fold")
    if len(set(groups.tolist())) < config.folds:
        raise ValueError(f"{len(set(groups.tolist()))} different photos are too few for {config.folds} folds.")
    largest = max(Counter(groups.tolist()).values())
    if largest > len(names) / config.folds:
        log(f"WARNING: {largest} images look like one photo, so the folds are uneven. "
            "Raise --copy-threshold if they are different photos.")
    held = {n: {s["category_id"] for s in annotations[n]} for n in names}
    often = Counter(c for v in held.values() for c in v)
    rarest = [min(held[n], key=lambda c: (often[c], c)) if held[n] else 0 for n in names]
    folds = np.zeros(len(names), int)
    splitter = StratifiedGroupKFold(config.folds, shuffle=True, random_state=config.seed)
    for k, (_, part) in enumerate(splitter.split(files, rarest, groups)):
        folds[part] = k
    for k in range(config.folds):
        if not (folds == k).any():
            raise ValueError(f"Fold {k} is empty; use fewer folds.")
        absent = set(often) - {c for n, f in zip(names, folds) if f != k for c in held[n]}
        if absent:
            log(f"WARNING: fold {k} trains without class {sorted(absent)}")
    return folds


def _save_json(path, data):
    partial = Path(f"{path}.part")
    partial.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    partial.replace(path)


def run_train(images, annotation_file, output, stuff, config=None, categories=None, device="auto",
              model_loader=load_model, log=print):
    import torch

    config, output, device = config or PanopticConfig(), Path(output), _device(device)
    annotations, pictures = pn.read_annotations(annotation_file), pn.find_images(images)
    report = pn.inspect(annotations, stuff, categories, images, log)
    categories, connectivity = report["categories"], report["connectivity"]
    names = [n for n in annotations if n in pictures]
    if not names:
        raise ValueError(f"No image_id of {annotation_file} has a picture in {images}.")
    files = [pictures[n] for n in names]

    settings = json.loads(json.dumps({"config": asdict(config), "categories": categories,
                                      "stuff": sorted(stuff), "connectivity": connectivity,
                                      "images": names}))
    settings["config"].pop("num_workers")          # does not change the result
    path = output / "settings.json"
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        folds = np.array(saved.pop("folds"))
        if saved != settings:
            raise ValueError(f"{output} holds a run with other settings or images; use a new folder.")
        log(f"Continuing the run in {output}")
    else:
        if output.exists() and any(output.iterdir()):
            raise FileExistsError(f"The output folder is not empty: {output}")
        folds = _plan(names, files, annotations, categories, config, log)
        output.mkdir(parents=True, exist_ok=True)
        _save_json(path, {**settings, "folds": folds.tolist()})

    pairs = make_cache(output / "cache", names, files, annotations, categories, round(1.5 * config.image_size))
    tables = []
    for k in range(config.folds):
        table, weights = output / f"segments{k}.json", output / f"fold{k}.pt"
        if table.exists() and weights.exists():
            tables.append(json.loads(table.read_text(encoding="utf-8")))
            log(f"Fold {k + 1}/{config.folds} is already trained")
            continue
        log(f"Fold {k + 1}/{config.folds}")
        torch.manual_seed(config.seed + k)          # the new output layer starts at random
        model = model_loader(config.model, len(categories) + 1)
        _same_version(output, getattr(model, "source_revision", ""))
        train_fold(model, [pairs[i] for i in np.nonzero(folds != k)[0]], config, device, config.seed + k, log)
        model.eval()
        rows = []
        for i in np.nonzero(folds == k)[0]:
            classes, confidence = predict_classes([model], files[i], config.image_size, device)
            found = pn.split_segments(classes, categories, stuff, connectivity, confidence)
            ious = pn.match_segments(found, pn.true_segments(annotations[names[i]]))
            rows += [{"image": names[i], "category": c, "share": share, "confidence": sure, "iou": iou}
                     for (c, _, share, sure), iou in zip(found, ious)]
        model.config.save_pretrained(output / "model")
        torch.save({"state": {n: v.cpu() for n, v in model.state_dict().items()}}, weights)
        _save_json(table, rows)
        tables.append(rows)
        del model
        if device != "cpu":
            torch.cuda.empty_cache()
    return _finish(output, names, annotations, folds, tables, categories, report, log)


def _same_version(output, revision):
    path = output / "model_version.json"
    if not path.exists():
        _save_json(path, {"revision": revision})
        return
    saved = json.loads(path.read_text(encoding="utf-8"))["revision"]
    if saved and revision and saved != revision:
        raise ValueError(f"{output} was started with version {saved[:12]} of the model, this is "
                         f"{revision[:12]}. Fetch that version, or use a new folder.")


def _finish(output, names, annotations, folds, tables, categories, data, log):
    """Score the out-of-fold segments and choose the limits for the submission."""
    truth = {n: Counter(s["category_id"] for s in annotations[n]) for n in names}

    def count(chosen):
        return sum((truth[n] for n, k in zip(names, folds) if chosen(k)), Counter())
    everything = [r for t in tables for r in t]
    nothing = {c: (0.0, 0.0) for c in categories}
    plain = _score([(everything, nothing)], truth)
    fair = _score([(t, choose_rules([r for j, u in enumerate(tables) if j != k for r in u],
                                    count(lambda f, k=k: f != k), categories))
                   for k, t in enumerate(tables)], truth)
    use = fair["pq"] > plain["pq"]
    rules = choose_rules(everything, count(lambda f: True), categories) if use else nothing
    report = {"data": data, "out_of_fold": plain, "out_of_fold_with_limits": fair,
              "rules": {str(c): list(v) for c, v in rules.items()}}
    _save_json(output / "report.json", report)
    best = fair if use else plain
    log(f"\nOut-of-fold PQ {plain['pq']:.4f}; with limits chosen on the other folds {fair['pq']:.4f}")
    log(f"Mean of the PQ per image: {best['mean_pq_per_image']:.4f}")
    for c, v in best["classes"].items():
        log(f"  class {c}: PQ {v['pq']:.4f} = SQ {v['sq']:.4f} x RQ {v['rq']:.4f}  "
            f"(TP {v['tp']}, FP {v['fp']}, FN {v['fn']})")
    log("Limits for the submission (share of the image, confidence): "
        + ", ".join(f"{c}: {a:g}, {b:g}" for c, (a, b) in rules.items()))
    return report


# ------------------------------------------------------------------- predict

def run_predict(run, images, sample, output, device="auto", log=print):
    """Average the folds, write the submission and check it."""
    run, output, device = Path(run), Path(output), _device(device)
    if output.exists():
        raise FileExistsError(f"The file exists already: {output}")
    if not (run / "report.json").exists():
        raise FileNotFoundError(f"The training in {run} is not finished.")
    settings = json.loads((run / "settings.json").read_text(encoding="utf-8"))
    report = json.loads((run / "report.json").read_text(encoding="utf-8"))
    rules = {int(c): tuple(v) for c, v in report["rules"].items()}
    categories, stuff = settings["categories"], settings["stuff"]
    header, rows = pn._rows(sample)
    if header != ["image_id", "segments"]:
        raise ValueError(f"The sample must have the columns image_id and segments, not {header}.")
    pictures = pn.find_images(images)
    missing = [r["image_id"] for r in rows if r["image_id"] not in pictures]
    if missing:
        raise ValueError(f"{len(missing)} images of the sample are not in {images}: {missing[:3]}")
    models = [restore_model(run, run / f"fold{k}.pt").to(device).eval()
              for k in range(settings["config"]["folds"])]
    counts, empty = Counter(), 0
    partial = output.with_name(output.name + ".part")
    output.parent.mkdir(parents=True, exist_ok=True)
    with partial.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for number, row in enumerate(rows, start=1):
            name = row["image_id"]
            classes, confidence = predict_classes(models, pictures[name], settings["config"]["image_size"], device)
            found = pn.split_segments(classes, categories, stuff, settings["connectivity"], confidence, rules)
            counts.update(s[0] for s in found)
            empty += not found
            writer.writerow([name, json.dumps(pn.to_json(found), separators=(",", ":"))])
            if number % 50 == 0:
                log(f"  {number}/{len(rows)} images")
    problems = pn.check_submission(partial, sample, images, categories, stuff)
    if problems:
        raise ValueError(f"The submission has {len(problems)} problem(s), see {partial}: {problems[:3]}")
    partial.replace(output)
    log(f"{len(rows)} images, {empty} without a segment; segments per class "
        + ", ".join(f"{c}: {counts[c]}" for c in categories))
    log(f"Checked and saved: {output}")
    return output


def main(argv=None):
    from src.pretrained.store import (
        MODELS_DIR,
        add_permission_arguments,
        require_permission,
        save_permission,
    )
    d = PanopticConfig()
    p = argparse.ArgumentParser(description="K-fold fine-tuning for panoptic segmentation.")
    commands = p.add_subparsers(dest="command", required=True)
    t = commands.add_parser("train", help="train the folds and write the out-of-fold PQ")
    t.add_argument("--images", required=True)
    t.add_argument("--annotations", required=True, help="CSV with image_id and segments")
    t.add_argument("--output", required=True, help="new folder, or an interrupted run")
    t.add_argument("--stuff", nargs="*", type=int, required=True, help="classes with one segment per image")
    t.add_argument("--categories", nargs="+", type=int, help="all classes (default: those in the annotation)")
    t.add_argument("--model", default="segformer", help=f"{', '.join(MODELS)}, a Hub name or a local folder")
    add_permission_arguments(t)
    t.add_argument("--folds", type=int, default=d.folds)
    t.add_argument("--epochs", type=int, default=d.epochs)
    t.add_argument("--batch-size", type=int, default=d.batch_size, help="use 2 or 4 on a 6 GB GPU")
    t.add_argument("--image-size", type=int, default=d.image_size)
    t.add_argument("--workers", type=int, default=d.num_workers)
    t.add_argument("--copy-threshold", type=float, default=d.copy_threshold,
                   help="similarity from which two images count as copies of one photo")
    t.add_argument("--seed", type=int, default=d.seed)
    t.add_argument("--models-dir", default=MODELS_DIR, help="folder of the fetched models")
    q = commands.add_parser("predict", help="average the folds and write a checked submission")
    q.add_argument("--run", required=True, help="output folder of train")
    q.add_argument("--images", required=True)
    q.add_argument("--sample", required=True)
    q.add_argument("--output", required=True, help="new CSV file")
    for c in (t, q):
        c.add_argument("--device", default="auto")
    a = p.parse_args(argv)
    try:
        if a.command == "predict":
            run_predict(a.run, a.images, a.sample, a.output, a.device)
            return 0
        model = MODELS.get(a.model, a.model)
        permission = require_permission(model, a.pretrained_policy, a.policy, a.accept_conditions, a.models_dir)
        run_train(a.images, a.annotations, a.output, a.stuff, PanopticConfig(
            model=model, folds=a.folds, epochs=a.epochs, batch_size=a.batch_size, image_size=a.image_size,
            num_workers=a.workers, copy_threshold=a.copy_threshold, seed=a.seed), a.categories, a.device,
                  model_loader=lambda name, classes: load_model(name, classes, a.models_dir))
        save_permission(a.output, permission)
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    from src.run_log import tracker
    sys.exit(tracker.run("src.vision.panoptic_finetune", main))
