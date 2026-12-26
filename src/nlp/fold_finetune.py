"""Text classification on K folds: fine-tune IndoBERT or NusaBERT, or fit TF-IDF, and blend them.

    python -m src.nlp.fold_finetune train --train train.csv --text-columns text --target label --model tfidf --output runs/tfidf
    python -m src.nlp.fold_finetune train --train train.csv --text-columns text --target label --model nusabert --output runs/nusabert --same-folds-as runs/tfidf --pretrained-policy allowed
    python -m src.nlp.fold_finetune blend --runs runs/tfidf runs/nusabert --output runs/blend
    python -m src.nlp.fold_finetune predict --run runs/blend --test test.csv --id-column id --sample sample_submission.csv --output submission.csv

``--model`` is ``tfidf`` (needs no pretrained model), a text model listed by
``python -m src.pretrained models``, a Hub name, or a local folder. TF-IDF is the
score that a large model has to beat, and it often helps in the blend: it sees
emoji and spelling variants that the vocabulary of IndoBERT and NusaBERT lacks.

Rows with the same text stay in one fold. All layers are trained for a fixed
number of epochs, so the out-of-fold score is not helped by picking the best
epoch on the same rows. A finished run holds everything ``predict`` needs, also
without internet. An interrupted run continues with the first unfinished fold.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import sys
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from src.vision.fold_finetune import (
    _device,
    _read_folds,
    _same_version,
    _write_csv,
    copies_with_other_labels,
    run_blend,
    save_results,
    scores,
    write_submission,
)

TFIDF = "tfidf"


@dataclass(frozen=True)
class TextConfig:
    model: str = TFIDF
    folds: int = 5
    epochs: int = 4
    batch_size: int = 16
    max_length: int = 128
    rate: float = 2e-5
    head_rate: float = 1e-4
    weight_decay: float = 0.01
    warmup: float = 0.1
    seed: int = 42

    def __post_init__(self):
        if self.folds < 2:
            raise ValueError("folds must be at least 2.")
        if min(self.epochs, self.batch_size) < 1 or self.max_length < 8:
            raise ValueError("epochs and batch_size must be at least 1, max_length at least 8.")


# ---------------------------------------------------------------------- data

def read_table(path, separator=None):
    """All cells as text, so that ids like 007 and labels like 1 stay as they are."""
    import pandas as pd
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in (".xlsx", ".xls"):
        return pd.read_excel(path, dtype=str, keep_default_na=False)
    if suffix == ".parquet":
        frame = pd.read_parquet(path)
        return frame.astype(object).where(frame.notna(), "").astype(str)
    return pd.read_csv(path, sep=separator or ("\t" if suffix == ".tsv" else ","), dtype=str,
                       keep_default_na=False, encoding="utf-8-sig")


def _need(frame, columns, path):
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise ValueError(f"No column {missing} in {path}; it has {list(frame.columns)}. "
                         "A wrong --separator also gives this error.")


def clean(text):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", html.unescape(text))).strip()


def read_texts(frame, columns):
    """One tuple with a cleaned text per column for every row."""
    return list(zip(*([clean(v) for v in frame[c]] for c in columns)))


def group_texts(texts):
    """Group number per row; rows that differ only in case, spaces or punctuation share one."""
    groups = {}
    keys = (tuple(re.sub(r"[\W_]+", " ", part.casefold()).strip() or part for part in row)
            for row in texts)
    return [groups.setdefault(key, len(groups)) for key in keys]


def _plan(train, output, columns, target, config, separator, same_folds_as, log):
    """Texts, labels, groups, folds and classes; the folds are read back when a run is continued."""
    import numpy as np
    from sklearn.model_selection import StratifiedGroupKFold

    frame = read_table(train, separator)
    _need(frame, [*columns, target], train)
    texts, labels = read_texts(frame, columns), [v.strip() for v in frame[target]]
    kept = [i for i, (row, label) in enumerate(zip(texts, labels)) if label and any(row)]
    if len(kept) < len(texts):
        log(f"Left out: {len(texts) - len(kept)} rows without text or label")
    texts, labels = [texts[i] for i in kept], [labels[i] for i in kept]
    classes = sorted(set(labels))
    if len(classes) < 2:
        raise ValueError(f"At least two classes are required in {target}.")
    if len(classes) > len(labels) / 2:
        raise ValueError(f"{target} has {len(classes)} different values in {len(labels)} rows; "
                         "this is not a class column.")
    content = hashlib.sha256(json.dumps([texts, labels]).encode()).hexdigest()
    settings = {"config": asdict(config), "columns": list(columns), "target": target,
                "content": content, "classes": classes}
    path = output / "folds.csv"
    if path.exists():
        if json.loads((output / "settings.json").read_text(encoding="utf-8")) != settings:
            raise ValueError(f"{output} holds a run with other settings or data; use a new folder.")
        rows = _read_folds(output)
        log(f"Continuing the run in {output}")
    elif output.exists() and any(output.iterdir()):
        raise FileExistsError(f"The output folder is not empty: {output}")
    elif same_folds_as is not None:
        rows = _read_folds(same_folds_as)
        other = json.loads((Path(same_folds_as) / "settings.json").read_text(encoding="utf-8"))
        if other.get("content") != content:
            raise ValueError(f"{same_folds_as} was trained on other texts or labels.")
        if other["config"]["folds"] != config.folds:
            raise ValueError(f"{same_folds_as} has {other['config']['folds']} folds, not {config.folds}.")
    else:
        rows = None
    if rows is not None:
        groups = np.array([int(r["group"]) for r in rows])
        folds = np.array([int(r["fold"]) for r in rows])
    else:
        groups, folds = np.array(group_texts(texts)), np.zeros(len(texts), int)
        splitter = StratifiedGroupKFold(config.folds, shuffle=True, random_state=config.seed)
        for k, (_, held) in enumerate(splitter.split(texts, labels, groups)):
            folds[held] = k
    log(f"{len(texts)} texts {dict(Counter(labels))}")
    if path.exists():
        return texts, labels, groups, folds, classes
    for k in range(config.folds):
        absent = set(classes) - {y for y, f in zip(labels, folds) if f != k}
        if absent or not (folds == k).any():
            raise ValueError(f"Fold {k} cannot be trained, too few different texts of {sorted(absent)}.")
    names = [str(i + 1) for i in kept]          # row number in the file, without the header
    output.mkdir(parents=True, exist_ok=True)
    conflicts = copies_with_other_labels(names, labels, groups)
    _write_csv(output / "copies_with_other_labels.csv", ["group", "row", "label"], conflicts)
    if conflicts:
        log(f"WARNING: {len(conflicts)} rows have the same text but different labels, "
            "see copies_with_other_labels.csv")
    (output / "settings.json").write_text(
        json.dumps(settings, indent=2, ensure_ascii=False), encoding="utf-8")
    # Written last: this file marks a plan that is complete.
    _write_csv(path, ["file", "label", "group", "fold"], zip(names, labels, groups, folds))
    return texts, labels, groups, folds, classes


# -------------------------------------------------------------------- TF-IDF

class TfidfFolds:
    """Words and pieces of words with logistic regression."""

    suffix = ".joblib"

    def fit(self, texts, y, classes, config, device, seed, log):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline, make_union
        model = make_pipeline(
            make_union(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
                       TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True)),
            LogisticRegression(C=5, max_iter=2000, random_state=seed))
        return model.fit([" ".join(t) for t in texts], y)

    def probabilities(self, model, texts, config, device):
        return model.predict_proba([" ".join(t) for t in texts])

    def save(self, model, path):
        import joblib
        joblib.dump(model, path)

    def load(self, path, classes, device):
        import joblib
        return joblib.load(path)


# ------------------------------------------------------------- language model

def load_encoder(name, models_dir=None):
    """(tokenizer, network), from the fetched models when it is there."""
    import torch

    from src.pretrained.models import TEXT_MODELS
    from src.pretrained.store import locate
    try:
        from transformers import AutoModel, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("Install transformers first: pip install transformers") from exc
    name = TEXT_MODELS[name].repo if name in TEXT_MODELS else name
    path, revision = locate(name, models_dir)
    local = path != name or Path(name).is_dir()
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=local)
    # weights_only: a .bin file can then hold numbers, but no code.
    network = AutoModel.from_pretrained(path, dtype=torch.float32, local_files_only=local, weights_only=True)
    network.source_revision = revision or getattr(network.config, "_commit_hash", None) or ""
    return tokenizer, network


def build_model(network, classes):
    """Linear head on the first token and the mean of all tokens."""
    import torch
    from torch import nn

    class Classifier(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = network
            self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(2 * network.config.hidden_size, classes))

        def forward(self, batch):
            hidden = self.backbone(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            mean = (hidden * mask).sum(1) / mask.sum(1)
            return self.head(torch.cat([hidden[:, 0], mean], 1))

    return Classifier()


class EncoderFolds:
    """Fine-tuned language model. ``folder`` keeps its configuration and tokenizer for ``predict``."""

    suffix = ".pt"

    def __init__(self, folder, source=None):
        self.folder, self.network = Path(folder) / "encoder", None
        if source is None:
            from transformers import AutoTokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(self.folder, local_files_only=True)
        else:
            self.tokenizer, self.network = source
            self.tokenizer.save_pretrained(self.folder)
            self.network.config.save_pretrained(self.folder)

    def _encode(self, texts, config):
        joined = [f" {self.tokenizer.sep_token or ''} ".join(t) for t in texts]
        limit = min(config.max_length, getattr(self.tokenizer, "model_max_length", None) or config.max_length)
        return self.tokenizer(joined, truncation=True, max_length=limit)["input_ids"], limit

    def _batches(self, ids, size, device, order):
        for start in range(0, len(order), size):
            rows = order[start:start + size]
            batch = self.tokenizer.pad({"input_ids": [ids[i] for i in rows]}, return_tensors="pt")
            yield rows, {k: batch[k].to(device) for k in ("input_ids", "attention_mask")}

    def check(self, texts, config, log):
        """Tell how much of the text the model cannot see."""
        ids, limit = self._encode(texts, config)
        total = sum(map(len, ids))
        unknown = sum(row.count(self.tokenizer.unk_token_id) for row in ids)
        full = sum(len(row) >= limit for row in ids)
        log(f"{full / len(ids):.1%} of the texts reach the limit of {limit} tokens; "
            f"{unknown / total:.1%} of the tokens are unknown to the model")

    def fit(self, texts, y, classes, config, device, seed, log):
        import copy
        import math

        import torch
        torch.manual_seed(seed)
        model = build_model(copy.deepcopy(self.network), len(classes)).to(device)
        ids, _ = self._encode(texts, config)
        targets = torch.tensor(y)
        optimizer = torch.optim.AdamW(
            [{"params": model.backbone.parameters(), "lr": config.rate},
             {"params": model.head.parameters(), "lr": config.head_rate}], weight_decay=config.weight_decay)
        steps = config.epochs * math.ceil(len(ids) / config.batch_size)
        warm = max(1, round(steps * config.warmup))
        schedule = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda i: min((i + 1) / warm, (steps - i) / max(1, steps - warm)))
        cuda = str(device).startswith("cuda")
        scaler = torch.amp.GradScaler("cuda", enabled=cuda)
        for epoch in range(config.epochs):
            model.train()
            loss_sum = 0
            for rows, batch in self._batches(ids, config.batch_size, device, torch.randperm(len(ids)).tolist()):
                optimizer.zero_grad()
                with torch.autocast("cuda" if cuda else "cpu", torch.float16 if cuda else None, enabled=cuda):
                    loss = torch.nn.functional.cross_entropy(model(batch).float(), targets[rows].to(device))
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                before = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= before:      # the step was not skipped
                    schedule.step()
                loss_sum += loss.item() * len(rows)
            log(f"  epoch {epoch + 1}/{config.epochs}  train loss {loss_sum / len(ids):.4f}")
        return model

    def probabilities(self, model, texts, config, device):
        import torch
        model.to(device).eval()
        ids, _ = self._encode(texts, config)
        cuda = str(device).startswith("cuda")
        out = torch.zeros(len(ids), model.head[1].out_features)
        order = sorted(range(len(ids)), key=lambda i: len(ids[i]))     # little padding
        with torch.no_grad():
            for rows, batch in self._batches(ids, config.batch_size * 2, device, order):
                with torch.autocast("cuda" if cuda else "cpu", torch.float16 if cuda else None, enabled=cuda):
                    logits = model(batch)
                out[rows] = logits.float().softmax(1).cpu()
        return out.numpy()

    def save(self, model, path):
        import torch
        # Half precision halves the file; the scores change in the fourth digit at most.
        torch.save({k: v.half() if v.is_floating_point() else v
                    for k, v in ((k, v.cpu()) for k, v in model.state_dict().items())}, path)

    def load(self, path, classes, device):
        import torch
        from transformers import AutoConfig, AutoModel
        settings = AutoConfig.from_pretrained(self.folder, local_files_only=True)
        model = build_model(AutoModel.from_config(settings), len(classes)).float()
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        return model.to(device)


# --------------------------------------------------------------------- train

def run_train(train, output, columns, target, config=None, device="auto", separator=None,
              same_folds_as=None, encoder_loader=load_encoder, log=print):
    import numpy as np

    config, output = config or TextConfig(), Path(output)
    texts, labels, groups, folds, classes = _plan(
        train, output, columns, target, config, separator, same_folds_as, log)
    device = "cpu" if config.model == TFIDF else _device(device)
    y = np.array([classes.index(label) for label in labels])
    probabilities, method = np.zeros((len(y), len(classes))), None
    for k in range(config.folds):
        held, rest = np.nonzero(folds == k)[0], np.nonzero(folds != k)[0]
        done = output / f"oof{k}.npy"
        if done.exists():
            probabilities[held] = np.load(done)
            log(f"Fold {k + 1}/{config.folds} is already trained")
            continue
        log(f"Fold {k + 1}/{config.folds}")
        if method is None and config.model == TFIDF:
            method = TfidfFolds()
        elif method is None:
            source = encoder_loader(config.model)
            _same_version(output, source[1], write=True)
            method = EncoderFolds(output, source)
            method.check(texts, config, log)
        model = method.fit([texts[i] for i in rest], y[rest].tolist(), classes, config, device,
                           config.seed + k, log)
        probabilities[held] = method.probabilities(model, [texts[i] for i in held], config, device)
        log(f"  fold macro F1 {scores(y[held], probabilities[held].argmax(1), classes)['macro_f1']:.4f}")
        method.save(model, output / f"fold{k}{method.suffix}")
        np.save(done, probabilities[held])          # last: marks a finished fold
        del model
        if str(device).startswith("cuda"):
            import torch
            torch.cuda.empty_cache()
    return save_results(output, [r["file"] for r in _read_folds(output)], labels, groups, folds,
                        probabilities, classes, log, texts=[" | ".join(t) for t in texts])


# ------------------------------------------------------------------- predict

def submission_table(ids, labels, id_column, target, sample=None):
    """Id and label, in the order and with the header of the sample when given."""
    import pandas as pd
    if sample is None:
        return pd.DataFrame({id_column: ids, target: labels})
    frame = read_table(sample)
    if frame.shape[1] != 2:
        raise ValueError(f"The sample needs two columns, found {list(frame.columns)}")
    names, answer = frame.columns
    table = dict(zip(ids, labels))
    missing = [i for i in frame[names] if i not in table]
    if missing or len(frame) != len(ids):
        raise ValueError(f"The sample has {len(frame)} ids and the test file {len(ids)}; "
                         f"not in the test file: {missing[:3]}")
    shown = set(frame[answer].str.strip()) - {""}
    if shown and all(v.isdigit() for v in shown) and not all(v.isdigit() for v in labels):
        raise ValueError("The sample uses numbers as labels; give --label-values.")
    frame[answer] = [table[i] for i in frame[names]]
    return frame


def run_predict(run, test, output, id_column, sample=None, separator=None, label_values=None,
                class_weights=True, batch_size=None, device="auto", log=print):
    import numpy as np

    run, output = Path(run), Path(output)
    if output.exists():
        raise FileExistsError(f"The file exists already: {output}")
    report = json.loads((run / "report.json").read_text(encoding="utf-8"))
    classes = report["classes"]
    values = label_values or classes
    if len(values) != len(classes):
        raise ValueError(f"--label-values needs one value per class: {classes}")
    members = [(m, json.loads((m / "settings.json").read_text(encoding="utf-8")))
               for m in map(Path, report.get("members", [run]))]
    frame = read_table(test, separator)
    _need(frame, [id_column], test)
    ids = list(frame[id_column])
    if len(set(ids)) != len(ids):
        raise ValueError(f"The ids in {id_column} are not unique.")
    target = members[0][1]["target"]
    submission_table(ids, [values[0]] * len(ids), id_column, target, sample)     # fail before the long part
    parts = []
    for folder, settings in members:
        _need(frame, settings["columns"], test)
        config = TextConfig(**{**settings["config"],
                               "batch_size": batch_size or settings["config"]["batch_size"]})
        where = "cpu" if config.model == TFIDF else _device(device)
        method = TfidfFolds() if config.model == TFIDF else EncoderFolds(folder)
        paths = [folder / f"fold{k}{method.suffix}" for k in range(config.folds)]
        missing = [p.name for p in paths if not p.exists()]
        if missing:
            raise FileNotFoundError(f"Missing in {folder}: {missing}")
        texts = read_texts(frame, settings["columns"])
        log(f"{config.model}: {len(texts)} texts, {len(paths)} folds")
        total = 0
        for path in paths:
            total = total + method.probabilities(method.load(path, classes, where), texts, config, where)
            log(f"  {path.name} done")
        parts.append(total / len(paths))
    probabilities = np.mean(parts, axis=0)
    weights = np.array(report["class_weights"]) if class_weights else 1.0
    chosen = (probabilities * weights).argmax(1)
    write_submission(submission_table(ids, [values[i] for i in chosen], id_column, target, sample), output)
    _write_csv(output.with_name(output.stem + "_probabilities.csv"), [id_column, *classes],
               ([i, *[f"{v:.6f}" for v in row]] for i, row in zip(ids, probabilities)))
    counts = Counter(classes[i] for i in chosen)
    log("Predicted: " + ", ".join(f"{c} {counts[c]} ({counts[c] / len(ids):.1%})" for c in classes))
    log(f"Submission: {output}")
    return probabilities


# ----------------------------------------------------------------------- CLI

def main(argv=None):
    from src.pretrained.models import TEXT_MODELS
    from src.pretrained.store import (
        MODELS_DIR,
        add_permission_arguments,
        require_permission,
        save_permission,
    )
    d = TextConfig()
    p = argparse.ArgumentParser(prog="python -m src.nlp.fold_finetune", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = p.add_subparsers(dest="step", required=True)
    t = steps.add_parser("train", help="train one model on every fold")
    t.add_argument("--train", required=True, help="CSV, TSV, Excel or Parquet file")
    t.add_argument("--text-columns", nargs="+", required=True)
    t.add_argument("--target", required=True, help="column with the class")
    t.add_argument("--output", required=True, help="new folder, or an interrupted run")
    t.add_argument("--model", default=TFIDF,
                   help=f"{TFIDF}, {', '.join(TEXT_MODELS)}, a Hub name or a local folder")
    t.add_argument("--same-folds-as", help="run whose folds are used, needed for blend")
    t.add_argument("--folds", type=int, default=d.folds)
    t.add_argument("--epochs", type=int, default=d.epochs)
    t.add_argument("--batch-size", type=int, default=d.batch_size, help="smaller if the memory is full")
    t.add_argument("--max-length", type=int, default=d.max_length, help="tokens per text, 512 at most for BERT")
    t.add_argument("--learning-rate", type=float, default=d.rate)
    t.add_argument("--seed", type=int, default=d.seed)
    t.add_argument("--models-dir", default=MODELS_DIR, help="folder of the fetched models")
    add_permission_arguments(t)
    b = steps.add_parser("blend", help="find the best average of runs with the same folds")
    b.add_argument("--runs", nargs="+", required=True)
    b.add_argument("--output", required=True, help="new folder")
    q = steps.add_parser("predict", help="write a submission")
    q.add_argument("--run", required=True, help="output folder of train or blend")
    q.add_argument("--test", required=True)
    q.add_argument("--id-column", required=True)
    q.add_argument("--output", required=True, help="new CSV file")
    q.add_argument("--sample", help="sample submission of the organizers")
    q.add_argument("--label-values", nargs="+", help="values to write, in the class order of report.json")
    q.add_argument("--no-class-weights", action="store_true",
                   help="for competitions scored by accuracy; the weights are tuned for macro F1")
    q.add_argument("--batch-size", type=int)
    for c in (t, q):
        c.add_argument("--separator", help="of the CSV file, for example ';'")
        c.add_argument("--device", default="auto")
    a = p.parse_args(argv)
    try:
        if a.step == "blend":
            run_blend(a.runs, a.output)
        elif a.step == "predict":
            run_predict(a.run, a.test, a.output, a.id_column, a.sample, a.separator, a.label_values,
                        not a.no_class_weights, a.batch_size, a.device)
        else:
            repo = TEXT_MODELS[a.model].repo if a.model in TEXT_MODELS else a.model
            permission = None if a.model == TFIDF else require_permission(
                repo, a.pretrained_policy, a.policy, a.accept_conditions, a.models_dir)
            run_train(a.train, a.output, a.text_columns, a.target,
                      TextConfig(repo, a.folds, a.epochs, a.batch_size, a.max_length, a.learning_rate,
                                 seed=a.seed),
                      a.device, a.separator, a.same_folds_as, lambda name: load_encoder(name, a.models_dir))
            if permission:
                save_permission(a.output, permission)
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    from src.run_log import tracker
    sys.exit(tracker.run("src.nlp.fold_finetune", main))
