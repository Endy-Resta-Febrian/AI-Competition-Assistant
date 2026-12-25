"""Classify pairs of pictures (before, after) when the competition gives no labels at all.

    python -m src.vision.zero_shot_pairs text --images Fenomena --output runs/text --pretrained-policy allowed
    python -m src.vision.zero_shot_pairs ask --images Fenomena --output runs/ask --unsure-first runs/text --pretrained-policy allowed
    python -m src.vision.zero_shot_pairs combine --runs runs/text runs/ask --sample sample_submission.csv --output submission.csv

``text`` compares both pictures with descriptions of the classes (SigLIP 2).
``ask`` shows both pictures to the vision model in LM Studio. ``combine``
averages the guesses, then lets the pairs with a clear answer teach a classifier
on the picture features, which corrects pairs that look the same. The classes
and their descriptions are in ``--task``, a file like
``config/zero_shot_disaster.json``.

Without labels nothing here can tell how good the answer is. ``page`` writes a
web page with random pairs to label by hand, ``score`` compares runs and
submissions with those labels. The labels are used for that score only.
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from src.vision.fold_finetune import _device, write_submission

TASK = Path(__file__).resolve().parents[2] / "config" / "zero_shot_disaster.json"
MODEL = "google/siglip2-so400m-patch14-384"
CHUNK = 64
PRE_WEIGHT = 0.5        # how much of the score of the first picture is taken off
SPREAD = 1.5            # standard deviation of the class scores before the softmax
ROUNDS = 3
UNCERTAIN = "uncertain"


def load_task(path=TASK):
    task = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    missing = {"id_column", "target_column", "before", "after", "question", "classes"} - set(task)
    if missing or len(task.get("classes", {})) < 2:
        raise ValueError(f"{path} lacks {sorted(missing) or 'a second class'}.")
    for name, c in task["classes"].items():
        if not c.get("prompts") or not c.get("look"):
            raise ValueError(f"Class {name} in {path} needs 'prompts' and 'look'.")
    return task


def list_pairs(root, task):
    """Folder names that hold both pictures."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Folder not found: {root}")
    folders = sorted(p for p in root.iterdir() if p.is_dir())
    ids = [p.name for p in folders if (p / task["before"]).is_file() and (p / task["after"]).is_file()]
    if not ids:
        raise ValueError(f"No folder with {task['before']} and {task['after']} directly in {root}")
    if len(ids) < len(folders):
        print(f"WARNING: {len(folders) - len(ids)} folders without both pictures were left out")
    return ids


def softmax(x):
    e = np.exp(x - x.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def save_run(output, ids, probabilities, classes, meta):
    with (Path(output) / "probabilities.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", *classes])
        writer.writerows([i, *[f"{v:.6f}" for v in row]] for i, row in zip(ids, probabilities))
    (Path(output) / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    counts = Counter(classes[i] for i in np.argmax(probabilities, 1))
    print("Guesses: " + ", ".join(f"{c} {counts[c]}" for c in classes))


def read_run(folder, classes):
    """{id: probabilities} of a finished run."""
    path = Path(folder) / "probabilities.csv"
    if not path.exists():
        raise FileNotFoundError(f"No finished run in {folder}")
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))
    if rows[0][1:] != classes:
        raise ValueError(f"{folder} was made with other classes: {rows[0][1:]}")
    return {r[0]: np.array(r[1:], float) for r in rows[1:]}


# ---------------------------------------------------------- image-text model

class ImageTextModel:
    def __init__(self, name, models_dir, device):
        import torch

        from src.pretrained.store import locate
        try:
            from transformers import AutoImageProcessor, AutoModel, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError("Install transformers first: pip install transformers") from exc
        path, _ = locate(name, models_dir)
        options = {"local_files_only": path != name or Path(name).is_dir()}
        self.device = device
        half = torch.float16 if device.startswith("cuda") else torch.float32
        self.network = AutoModel.from_pretrained(path, dtype=half, **options).to(device).eval()
        self.processor = AutoImageProcessor.from_pretrained(path, **options)
        self.tokenizer = AutoTokenizer.from_pretrained(path, **options)
        self.length = getattr(self.network.config.text_config, "max_position_embeddings", 64)

    @staticmethod
    def _unit(out):
        # transformers 5 returns an object, transformers 4 the vectors themselves.
        out = getattr(out, "pooler_output", out).float()
        return (out / out.norm(dim=-1, keepdim=True)).cpu().numpy()

    def texts(self, texts):
        import torch
        # SigLIP was trained with texts filled up to the full length.
        batch = self.tokenizer(texts, padding="max_length", truncation=True, max_length=self.length,
                               return_tensors="pt")
        fields = ["input_ids"]
        if self.network.config.model_type == "clip":
            fields.append("attention_mask")
        with torch.no_grad():
            return self._unit(self.network.get_text_features(**{k: batch[k].to(self.device) for k in fields}))

    def images(self, images):
        import torch
        pixels = self.processor(images=images, return_tensors="pt")["pixel_values"]
        with torch.no_grad():
            return self._unit(self.network.get_image_features(
                pixel_values=pixels.to(self.device, self.network.dtype)))


def views(path, tiles):
    """The whole picture and its quarters, in which small damage is easier to see."""
    from PIL import Image, ImageOps
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    if not tiles:
        return [image]
    w, h = image.size
    return [image, *[image.crop((x, y, x + w // 2, y + h // 2)) for y in (0, h - h // 2) for x in (0, w - w // 2)]]


def text_probabilities(before, after, texts, owner, classes):
    """Class probabilities from unit vectors.

    What the place looked like before is partly taken off, so a coast alone does
    not mean a tsunami. Every class is then put on the same scale, because some
    descriptions score higher than others on every picture.
    """
    score = (after - PRE_WEIGHT * before) @ texts.T
    table = np.stack([score[:, owner == c].mean(1) for c in range(classes)], 1)
    table = (table - table.mean(0)) / np.maximum(table.std(0), 1e-9)
    return softmax(table * SPREAD)


def run_text(images, output, task, model=MODEL, tiles=True, device="auto", models_dir=None,
             batch_size=8, encoder=None, log=print):
    from concurrent.futures import ThreadPoolExecutor

    output, classes, root = Path(output), list(task["classes"]), Path(images)
    ids = list_pairs(root, task)
    plan = {"kind": "text", "model": str(model), "tiles": tiles, "ids": ids,
            "files": [task["before"], task["after"]]}
    parts = output / "parts"
    if (output / "plan.json").exists():
        if json.loads((output / "plan.json").read_text(encoding="utf-8")) != plan:
            raise ValueError(f"{output} holds a run with other settings or pictures; use a new folder.")
    elif output.exists() and any(output.iterdir()):
        raise FileExistsError(f"The output folder is not empty: {output}")
    parts.mkdir(parents=True, exist_ok=True)
    (output / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    log(f"{len(ids)} pairs; loading {model}")
    encoder = encoder or ImageTextModel(model, models_dir, _device(device))

    def read(path):
        try:
            return views(path, tiles), ""
        except (OSError, ValueError, SyntaxError) as error:
            return None, f"{path}: {error}"
    blocks = []
    with ThreadPoolExecutor(4) as pool:
        for start in range(0, len(ids), CHUNK):
            done = parts / f"{start:07d}.npy"
            if done.exists():
                blocks.append(np.load(done))
                continue
            rows = []
            for i in range(start, min(start + CHUNK, len(ids)), batch_size):
                some = ids[i:min(i + batch_size, start + CHUNK)]
                pictures = list(pool.map(read, [root / d / n for d in some for n in plan["files"]]))
                for _, error in pictures:
                    if error:
                        log(f"WARNING: unreadable {error}")
                good = [p for p, _ in pictures if p]
                found = iter(encoder.images([v for p in good for v in p])) if good else iter(())
                for picture, _ in pictures:
                    rows.append(np.mean([next(found) for _ in picture], 0) if picture else None)
            width = next((len(r) for r in rows if r is not None), None)
            if width is None:
                raise ValueError(f"None of the pictures from {ids[start]} on could be read.")
            block = np.stack([np.full(width, np.nan) if r is None else r for r in rows])
            block = block.reshape(-1, 2, width).astype(np.float32)
            temporary = parts / "unfinished.tmp"
            with temporary.open("wb") as handle:
                np.save(handle, block)
            temporary.replace(done)
            blocks.append(block)
            log(f"  {min(start + CHUNK, len(ids))}/{len(ids)}")
    vectors = np.concatenate(blocks)
    prompts = [(c, p) for c, name in enumerate(classes) for p in task["classes"][name]["prompts"]]
    good = np.isfinite(vectors).all((1, 2))
    kept, vectors = [i for i, g in zip(ids, good) if g], vectors[good]
    probabilities = text_probabilities(vectors[:, 0], vectors[:, 1], encoder.texts([p for _, p in prompts]),
                                       np.array([c for c, _ in prompts]), len(classes))
    np.save(output / "features.npy", np.concatenate([vectors[:, 1], vectors[:, 1] - vectors[:, 0]], 1))
    save_run(output, kept, probabilities, classes, {"kind": "text", "model": str(model), "pairs": len(kept)})
    return probabilities


# -------------------------------------------------------------- vision model

def question(task, before, after):
    names = list(task["classes"])
    looks = "\n".join(f"- {n}: {c['look']}" for n, c in task["classes"].items())
    text = (f"{task['question']} Choose one of: {', '.join(names)}.\n{looks}\n"
            "Light, season, clouds and camera angle also differ; ignore them. First describe what really changed, "
            "then decide. Give the second most likely class too. Reply with JSON only: "
            '{"change": "<max 40 words>", "label": "<class>", "confidence": <0..1>, "second": "<class>"}')
    return [{"role": "system", "content": "You are an expert in aerial damage assessment. Answer with JSON only."},
            {"role": "user", "content": [
                {"type": "text", "text": text},
                {"type": "text", "text": "BEFORE:"}, {"type": "image_url", "image_url": {"url": before}},
                {"type": "text", "text": "AFTER:"}, {"type": "image_url", "image_url": {"url": after}}]}]


def answer_schema(names):
    label = {"type": "string", "enum": names}
    return {"type": "object", "additionalProperties": False,
            "required": ["change", "label", "confidence", "second"],
            "properties": {"change": {"type": "string", "maxLength": 300}, "label": label,
                           "confidence": {"type": "number", "minimum": 0, "maximum": 1}, "second": label}}


def answer_probabilities(label, confidence, second, names):
    """The stated confidence of such a model is rough, so it is kept between 0.4 and 0.9."""
    p = np.zeros(len(names))
    sure = min(max(confidence, 0.4), 0.9)
    p[names.index(label)] = sure
    rest = 1 - sure
    if second in names and second != label:
        p[names.index(second)] = rest / 2
        rest /= 2
    others = p == 0
    p[others] = rest / others.sum()
    return p


def run_ask(images, output, task, limit=None, unsure_first=None, side=768, client=None, log=print):
    """Ask about every pair; answers are kept in answers.jsonl and never asked twice."""
    from src.vision.vlm_label_review import (
        VisionLabelClient,
        encode_image,
        load_vision_labeling_config,
        parse_vlm_answer,
    )
    output, names, root = Path(output), list(task["classes"]), Path(images)
    ids = list_pairs(root, task)
    if unsure_first:
        found = read_run(unsure_first, names)
        margin = {i: np.diff(np.sort(p)[-2:])[0] for i, p in found.items()}
        ids.sort(key=lambda i: margin.get(i, 0))
    if client is None:
        from src.router.model_manager import profile_model_id, switch_for_task
        config = load_vision_labeling_config(overrides={"model": profile_model_id("vision"), "max_tokens": 300})
        log(switch_for_task("vision", model_id=config["model"]))
        client = VisionLabelClient.from_config(config)
    settings = {"kind": "ask", "model": client.model, "side": side, "classes": names, "question": question(task, "", "")}
    path, plan = output / "answers.jsonl", output / "plan.json"
    if plan.exists():
        if json.loads(plan.read_text(encoding="utf-8")) != settings:
            raise ValueError(f"{output} holds answers to another question or from another model; use a new folder.")
    elif output.exists() and any(output.iterdir()):
        raise FileExistsError(f"The output folder is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    plan.write_text(json.dumps(settings, ensure_ascii=False), encoding="utf-8")
    answers = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue                 # the last line of a stopped run
            answers[row["id"]] = row
    todo = [i for i in ids if i not in answers][:limit]
    log(f"{len(answers)} of {len(ids)} pairs already answered, asking about {len(todo)}")
    started, failed = time.time(), 0
    try:
        with path.open("a", encoding="utf-8") as handle:
            if path.stat().st_size and not path.read_bytes().endswith(b"\n"):
                handle.write("\n")
            for n, i in enumerate(todo, 1):
                try:
                    pictures = [encode_image(root / i / f, side)[0] for f in (task["before"], task["after"])]
                except (OSError, ValueError, SyntaxError) as error:
                    log(f"WARNING: unreadable {i}: {error}")
                    continue
                try:
                    raw = client.complete(question(task, *pictures), answer_schema(names))
                except RuntimeError as error:           # a lost connection is a ConnectionError and stops the run
                    raw = ""
                    log(f"WARNING: {i}: {error}")
                answer = parse_vlm_answer(raw, names)
                if answer["label"] == UNCERTAIN:
                    failed += 1
                    if failed >= 10 and failed == n:
                        raise RuntimeError("The first 10 answers were all unusable. Run "
                                           "'python -m src.vision.vlm_label_review check --probe'.")
                    continue                            # asked again in the next run
                extra = json.loads(raw[raw.index("{", raw.rfind("</think>") + 1):raw.rindex("}") + 1])
                row = {"id": i, "label": answer["label"], "confidence": answer["confidence"],
                       "second": str(extra.get("second", "")), "change": str(extra.get("change", ""))[:300]}
                answers[i] = row
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                handle.flush()
                if n % 10 == 0 or n == len(todo):
                    left = (time.time() - started) / n * (len(todo) - n) / 60
                    log(f"  {n}/{len(todo)}  {i} {row['label']}  about {left:.0f} min left")
    finally:                                        # also after Ctrl+C or a lost connection
        if answers:
            kept = [i for i in sorted(ids) if i in answers]
            save_run(output, kept, np.stack([
                answer_probabilities(answers[i]["label"], answers[i]["confidence"], answers[i]["second"], names)
                for i in kept]), names, {"kind": "ask", "model": client.model, "pairs": len(kept)})
    if not answers:
        raise RuntimeError("No usable answer.")
    if failed:
        log(f"{failed} unusable answers; run the same command again to repeat them")
    return answers


# ------------------------------------------------------------------- combine

def refine(probabilities, features, rounds=ROUNDS, share=0.5, folds=5, seed=0):
    """Let the clearest pairs teach a classifier on the features.

    The clearest half of the pairs guessed as each class is used. A pair never
    teaches the classifier that judges it, so a wrong guess can be corrected by
    the pairs that look like it.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    fold = np.random.default_rng(seed).permutation(len(probabilities)) % folds
    current = probabilities
    for _ in range(rounds):
        guess, sure = current.argmax(1), current.max(1)
        teach = np.zeros(len(guess), bool)
        for c in np.unique(guess):
            members = np.nonzero(guess == c)[0]
            best = members[np.argsort(-sure[members], kind="stable")]
            teach[best[:max(folds, int(len(members) * share))]] = True
        learned = np.zeros_like(probabilities)
        for f in range(folds):
            rows, held = teach & (fold != f), fold == f
            if len(set(guess[rows])) < 2:
                return probabilities
            model = make_pipeline(StandardScaler(), LogisticRegression(
                C=0.003, class_weight="balanced", max_iter=1000)).fit(features[rows], guess[rows])
            learned[np.ix_(held, model[-1].classes_)] = model.predict_proba(features[held])
        current = (probabilities + learned) / 2
    return current


def match_share(probabilities, c, share):
    """Scale class ``c`` until it is the answer for ``share`` of the pairs."""
    others = np.delete(probabilities, c, 1).max(1)
    ratio = np.sort(others / np.maximum(probabilities[:, c], 1e-12))
    factor = np.ones(probabilities.shape[1])
    factor[c] = ratio[min(len(ratio) - 1, round(share * len(ratio)))]
    scaled = probabilities * factor
    return scaled / scaled.sum(1, keepdims=True)


def _read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def run_combine(runs, output, task, sample, weights=None, shares=None, use_refine=True, log=print):
    import pandas as pd

    classes, output = list(task["classes"]), Path(output)
    if output.exists():
        raise FileExistsError(f"The file exists already: {output}")
    weights = weights or [1.0] * len(runs)
    if len(weights) != len(runs) or min(weights) <= 0:
        raise ValueError("--weights needs one positive number per run.")
    for c, value in (shares or {}).items():
        if c not in classes or not 0 < value < 1:
            raise ValueError(f"--share needs CLASS=NUMBER with a number between 0 and 1, got {c}={value}")
    rows = _read_csv(sample)
    if not rows or task["id_column"] not in rows[0] or task["target_column"] not in rows[0]:
        raise ValueError(f"{sample} needs the columns {task['id_column']} and {task['target_column']}.")
    ids = [r[task["id_column"]] for r in rows]
    tables = [read_run(r, classes) for r in runs]
    total, amount = np.zeros((len(ids), len(classes))), np.zeros(len(ids))
    for table, weight in zip(tables, weights):
        for n, i in enumerate(ids):
            if i in table:
                total[n] += weight * table[i]
                amount[n] += weight
    empty = amount == 0
    if empty.all():
        raise ValueError(f"No id of {sample} is in the runs.")
    if empty.any():
        log(f"WARNING: no guess for {int(empty.sum())} ids, e.g. {ids[int(np.argmax(empty))]}")
    probabilities = np.where(empty[:, None], 1 / len(classes), total / np.maximum(amount, 1e-12)[:, None])
    for a in range(len(runs)):
        for b in range(a):
            both = set(tables[a]) & set(tables[b])
            if both:
                same = np.mean([tables[a][i].argmax() == tables[b][i].argmax() for i in both])
                log(f"{runs[b]} and {runs[a]} agree on {same:.1%} of {len(both)} pairs")
    source = next((Path(r) for r in runs if (Path(r) / "features.npy").exists()), None)
    if use_refine and source is not None:
        place = {i: n for n, i in enumerate(read_run(source, classes))}
        features = np.load(source / "features.npy")
        known = np.array([i in place for i in ids])
        before = probabilities.argmax(1)
        probabilities[known] = refine(probabilities[known], features[[place[i] for i in ids if i in place]])
        log(f"Pairs that look alike changed {np.mean(before != probabilities.argmax(1)):.1%} of the answers")
    for c, value in (shares or {}).items():
        probabilities = match_share(probabilities, classes.index(c), value)
    chosen = [classes[k] for k in probabilities.argmax(1)]
    write_submission(pd.DataFrame({task["id_column"]: ids, task["target_column"]: chosen}), output)
    counts = Counter(chosen)
    log("Answers: " + ", ".join(f"{c} {counts[c]} ({counts[c] / len(ids):.1%})" for c in classes))
    absent = [c for c in classes if not counts[c]]
    if absent:
        log(f"WARNING: never answered: {absent}; each such class has an F1 of 0")
    log(f"Submission: {output}")
    return probabilities


# ----------------------------------------------------------- score by hand

PAGE = """<!doctype html><meta charset="utf-8"><title>Label pairs</title>
<style>body{font:16px system-ui;margin:0 auto;max-width:1200px;padding:16px}
section{margin:0 0 32px}img{width:49%%}label{margin-right:16px;white-space:nowrap}
header{position:sticky;top:0;background:#fff;padding:8px 0;border-bottom:1px solid #ccc}</style>
<header><button id="save">Save labels.csv</button> <span id="count"></span></header>%s
<script>
const key = %s, names = %s, saved = JSON.parse(localStorage.getItem(key) || "{}");
const show = () => count.textContent = Object.keys(saved).length + " of " + document.querySelectorAll("section").length;
document.querySelectorAll("section").forEach(s => names.forEach(n => {
  const l = document.createElement("label"), r = document.createElement("input");
  r.type = "radio"; r.name = s.id; r.checked = saved[s.id] === n;
  r.onchange = () => { saved[s.id] = n; localStorage.setItem(key, JSON.stringify(saved)); show(); };
  l.append(r, " " + n); s.append(l);
}));
document.getElementById("save").onclick = () => {
  const rows = [%s, ...Object.entries(saved).map(e => e.join(","))].join("\\n"), a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([rows + "\\n"], {type: "text/csv"})); a.download = "labels.csv"; a.click();
};
show();
</script>"""


def run_page(images, output, task, count=150, seed=0):
    """Random pairs, without the guesses, so that the labels are not influenced."""
    output, root = Path(output), Path(images)
    ids = list_pairs(root, task)
    ids = random.Random(seed).sample(ids, min(count, len(ids)))

    def tag(i, name):
        return f'<img loading="lazy" src="{html.escape((root / i / name).resolve().as_uri())}">'
    body = "".join(f'<section id="{html.escape(i)}"><p>{n}. {html.escape(i)}: before, after</p>'
                   f"{tag(i, task['before'])} {tag(i, task['after'])}<br></section>" for n, i in enumerate(ids, 1))
    header = f"{task['id_column']},{task['target_column']}"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        handle.write(PAGE % (body, json.dumps(f"pairs-{seed}-{root.resolve()}"),
                             json.dumps(list(task["classes"])), json.dumps(header)))
    print(f"Open {output} in the browser, choose a class for each pair, then save labels.csv")


def run_score(labels, items, task):
    """Macro F1 of runs (folders) and submissions (CSV files) on the hand-made labels."""
    from src.vision.fold_finetune import scores
    classes, key, target = list(task["classes"]), task["id_column"], task["target_column"]
    truth = {r[key]: r[target] for r in _read_csv(labels)}
    unknown = set(truth.values()) - set(classes)
    if not truth or unknown:
        raise ValueError(f"{labels} has no labels or unknown classes: {sorted(unknown)}")
    print(f"{len(truth)} labels: " + ", ".join(f"{c} {n}" for c, n in Counter(truth.values()).items()))
    result = {}
    for item in items:
        if Path(item).is_dir():
            found = {i: classes[p.argmax()] for i, p in read_run(item, classes).items()}
        else:
            found = {r[key]: r[target] for r in _read_csv(item)}
        both = [i for i in truth if i in found]
        if not both:
            raise ValueError(f"{item} has none of the labelled pairs.")
        s = scores([classes.index(truth[i]) for i in both], [classes.index(found[i]) for i in both], classes)
        result[str(item)] = s["macro_f1"]
        print(f"macro F1 {s['macro_f1']:.3f}  accuracy {s['accuracy']:.3f}  on {len(both)} pairs  {item}")
        print("    recall " + ", ".join(f"{c} {v:.2f}" for c, v in s["recall"].items()))
    if len(truth) < 300:
        print("With so few labels, differences below about 0.05 can be chance.")
    return result


# ----------------------------------------------------------------------- CLI

def _share(text):
    name, _, value = text.partition("=")
    try:
        return name, float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected CLASS=NUMBER, got {text}") from None


def main(argv=None):
    from src.pretrained.store import (
        MODELS_DIR,
        add_permission_arguments,
        require_permission,
        save_permission,
    )
    p = argparse.ArgumentParser(prog="python -m src.vision.zero_shot_pairs", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = p.add_subparsers(dest="step", required=True)
    t = steps.add_parser("text", help="compare the pictures with descriptions of the classes")
    t.add_argument("--model", default=MODEL, help="SigLIP or CLIP model: Hub name or local folder")
    t.add_argument("--no-tiles", action="store_true", help="whole pictures only: five times faster, less detail")
    t.add_argument("--batch-size", type=int, default=8, help="pairs at a time; smaller if the memory is full")
    t.add_argument("--device", default="auto")
    t.add_argument("--models-dir", default=MODELS_DIR)
    a = steps.add_parser("ask", help="ask the vision model in LM Studio")
    a.add_argument("--limit", type=int, help="number of pairs to ask about in this run")
    a.add_argument("--unsure-first", metavar="RUN", help="begin with the pairs that this run is least sure of")
    a.add_argument("--side", type=int, default=768, help="longest side of the pictures sent to the model")
    g = steps.add_parser("page", help="write a web page to label random pairs by hand")
    g.add_argument("--count", type=int, default=150)
    for s in (t, a, g):
        s.add_argument("--images", required=True, help="folder with one folder per pair")
        s.add_argument("--output", required=True)
    for s in (t, a):
        add_permission_arguments(s)
    c = steps.add_parser("combine", help="average the runs and write a submission")
    c.add_argument("--runs", nargs="+", required=True)
    c.add_argument("--weights", nargs="+", type=float, help="one number per run, default 1")
    c.add_argument("--share", nargs="+", type=_share, default=[], metavar="CLASS=NUMBER",
                   help="known share of a class, for example from the task description")
    c.add_argument("--no-refine", action="store_true", help="only average the runs")
    c.add_argument("--sample", required=True, help="sample submission of the organizers")
    c.add_argument("--output", required=True, help="new CSV file")
    s = steps.add_parser("score", help="compare runs and submissions with labels made by hand")
    s.add_argument("--labels", required=True)
    s.add_argument("items", nargs="+", help="output folders or submission files")
    for x in (t, a, g, c, s):
        x.add_argument("--task", default=str(TASK), help="file with the classes and their descriptions")
    o = p.parse_args(argv)
    try:
        task = load_task(o.task)
        if o.step == "text":
            permission = require_permission(o.model, o.pretrained_policy, o.policy, o.accept_conditions, o.models_dir)
            run_text(o.images, o.output, task, o.model, not o.no_tiles, o.device, o.models_dir, o.batch_size)
            save_permission(o.output, permission)
        elif o.step == "ask":
            if o.policy:
                raise ValueError("--policy cannot check a model in LM Studio; use --pretrained-policy allowed.")
            permission = require_permission("the vision model in LM Studio", o.pretrained_policy)
            run_ask(o.images, o.output, task, o.limit, o.unsure_first, o.side)
            save_permission(o.output, permission)
        elif o.step == "page":
            run_page(o.images, o.output, task, o.count)
        elif o.step == "combine":
            run_combine(o.runs, o.output, task, o.sample, o.weights, dict(o.share), not o.no_refine)
        else:
            run_score(o.labels, o.items, task)
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("Stopped. The same command continues.", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
