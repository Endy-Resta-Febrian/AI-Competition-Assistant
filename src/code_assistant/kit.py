"""The functions that a script written by /code may use for data, training and output.

They only connect project modules that have their own tests: the readiness gate
and preprocessors (src/dataset, src/cleaning), the model lists (src/training),
the metrics (src/evaluation) and the submission writer (src/submission). The
script never sees a file path: it reads tables by name and writes only to its
own run folder, so the original data cannot be changed.
"""

import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold, KFold, StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.cleaning.classification_preprocessing import ClassificationPreprocessor
from src.cleaning.preprocessing import RegressionPreprocessor
from src.code_assistant import (KIT_FUNCTIONS, columns, cutoff, encoding, lags as past, seeds as averaging,
                                selection as feature_selection, shift, tables as extra)
from src.code_assistant.improve import MAX_TRIALS, Run, clearly_better, improve
from src.dataset.quality import DataQualityChecker
from src.dataset.readiness_integration import create_readiness_certificate
from src.dataset.schema_profiler import UniversalSchemaProfiler
from src.evaluation.classification_metrics import ClassificationMetrics
from src.evaluation.metric_registry import EvaluationMetricRegistry
from src.evaluation.multiclass_metrics import MulticlassMetrics
from src.evaluation.regression_metrics import RegressionMetrics
from src.submission.engine import SubmissionEngine
from src.training.classification_trainer import ClassificationTrainer
from src.training.regression_trainer import RegressionTrainer

__all__ = list(KIT_FUNCTIONS)

SEED = 42
MIN_CLASS_ROWS = 3          # the readiness gate asks for three rows per class
MAX_CLASSES_GUESS = 20      # an integer target with more values than this is a regression target
BINARY = ("accuracy", "f1", "macro_f1", "roc_auc", "average_precision", "log_loss")
MULTICLASS = ("accuracy", "macro_f1", "micro_f1", "weighted_f1", "log_loss")
PROBABILITY = ("roc_auc", "average_precision", "log_loss")
REGRESSION = ("rmse", "mae", "mse", "r2", "mape")
LOG_METRIC = "rmsle"        # RMSE of the logarithm: the models learn log(1 + target)
LOG_NAMES = (LOG_METRIC, "rmse_log", "log_rmse", "root_mean_squared_log_error")
MAX_LOG = 50.0              # a wild prediction of a linear model must stay a finite number

_run = {"tables": {}, "target": None, "id_column": None, "output": None, "sample": None, "deadline": None, "answers": None,
        "test_rows": None, "compared": False, "keys": None, "until": None, "links": None}
SAMPLE_IMPROVE = (20, 3)    # seconds and trials of improve() on the sample: only to see that the script works
SELECTION_SECONDS = 600     # for choosing features, over all folds and methods
COMPARE_SECONDS = 60        # with less time left, the test table is not compared with the training table


def configure(settings, output, sample=None, seconds=None):
    """Called by run_script before the script starts; not for the script itself. The script is stopped after ``seconds``."""
    _run.update(tables=dict(settings["tables"]), target=settings.get("target"),
                id_column=settings.get("id_column"), output=Path(output), sample=sample,
                deadline=time.monotonic() + seconds if seconds else None, answers=None,
                test_rows=None, compared=False, keys=settings.get("keys"), until=settings.get("until"),
                links=None)


# ---------------------------------------------------------------- reading
def read_table(path):
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in (".csv", ".tsv", ".txt"):
        separator = "\t" if suffix == ".tsv" else ","
        return pd.read_csv(path, sep=separator, encoding="utf-8-sig", low_memory=False)
    if suffix in (".xlsx", ".xls"):
        return pd.read_excel(path)
    if suffix == ".parquet":
        return pd.read_parquet(path)
    raise ValueError(f"Format {suffix or '(tanpa ekstensi)'} tidak didukung. Pakai csv, tsv, xlsx, xls atau parquet.")


def _sample_rows(frame, target, rows):
    """About ``rows`` rows; every class of the target keeps at least ten rows, when it has them."""
    if len(frame) <= rows:
        return frame
    chosen = frame.sample(rows, random_state=SEED).index
    if target in frame.columns and frame[target].nunique() <= rows // 20:
        rare = frame.groupby(target, observed=True).head(10).index
        chosen = chosen.union(rare)
    return frame.loc[frame.index.isin(chosen)].reset_index(drop=True)


def _links():
    """How the extra tables connect to train and test, found once per run; None without extra tables."""
    names = [name for name in _run["tables"] if name not in extra.MAIN]
    if names and _run["links"] is None:
        _run["links"] = extra.Links(lambda name: read_table(_run["tables"][name]), names, _run["target"], _run["keys"],
                                   _run["until"], "test" in _run["tables"])
        for note in _run["links"].notes:
            print(f"[catatan] {note}")
    return _run["links"]


def load(name):
    """Read a table as a DataFrame. "train" and "test" come with the columns of the extra tables, see tables.py."""
    return _load(name, joined=True)


def _load(name, joined=False):
    if name not in _run["tables"]:
        raise ValueError(f"Tabel '{name}' tidak diberikan. Tabel yang ada: {sorted(_run['tables'])}")
    frame = read_table(_run["tables"][name])
    if joined and name in ("train", "test") and _links():
        frame = _links().attach(frame, name)
    if name == "train" and _run["target"] in frame.columns:
        _run["answers"] = frame[_run["target"]].copy()      # as they are in the file, before the script changes them
    if name == "test":
        _run["test_rows"] = len(frame)
    if _run["sample"] and name == "train":
        frame = _sample_rows(frame, _run["target"], _run["sample"])
    elif _run["sample"] and name == "test":
        frame = frame.head(_run["sample"])
    return frame


# ---------------------------------------------------------------- features
def _file_columns(name):
    path = Path(_run["tables"][name])
    if path.suffix.lower() == ".csv":
        return list(pd.read_csv(path, encoding="utf-8-sig", nrows=0).columns)
    return list(read_table(path).columns)


def _answer_columns(train, target, keep):
    """{column: reason} for columns that hold the answer, for example the price next to a new column with its log."""
    found = {}
    if {"train", "test"} <= set(_run["tables"]):
        in_test = _file_columns("test")
        found = {c: "tidak ada di data test" for c in _file_columns("train") if c not in in_test and c not in keep}
    if _run["target"] is not None:
        found[_run["target"]] = "ini kolom jawaban aslinya"
    answers = train[target]
    if pd.api.types.is_numeric_dtype(answers) and answers.nunique() > MAX_CLASSES_GUESS:
        ranks = answers.rank()
        for column in train.select_dtypes("number").columns:
            if column not in found and column not in keep and train[column].nunique() > MAX_CLASSES_GUESS:
                if abs(ranks.corr(train[column].rank())) > 0.999999:
                    found[column] = "urutannya sama persis dengan target, jadi membocorkan jawaban"
    found.pop(target, None)
    return {column: reason for column, reason in found.items() if column in train.columns}


class _Features:
    """Which columns are used and as what; learned from the training table, applied to every table."""

    def __init__(self, frame, target, ignore, keep):
        unknown = [c for c in [*ignore, *keep] if c not in frame.columns]
        if unknown:
            raise ValueError(f"Kolom tidak ada di data: {unknown}. Kolom yang ada: {list(frame.columns)}")
        self.numerical, self.categorical, self.notes = [], [], []
        self.dates, self.text = [], []
        profiler = UniversalSchemaProfiler(frame)
        suspicious = {item["column"] for item in DataQualityChecker(frame).check_potential_leakage(target)}
        for column in frame.columns:
            if column == target or column in ignore:
                continue
            values = frame[column]
            kind, reason = self._kind(profiler, column, values, suspicious, column in keep)
            if values.nunique() < 2:
                kind, reason = None, "isinya hanya satu nilai"
            if kind is None:
                self.notes.append(f"Kolom '{column}' tidak dipakai: {reason}")
            elif kind == "date":
                date = columns.DateColumn(column, values)
                self.dates.append(date)
                self.notes.append(f"Kolom tanggal '{column}' menjadi: {', '.join(p.split('__')[-1] for p in date.parts)}")
            elif kind == "text":
                self.text.append(column)
                self.notes.append(f"Kolom teks '{column}' menjadi angka dari kata-katanya (TF-IDF)")
            else:
                getattr(self, kind).append(column)
        self.past = None            # features from earlier target values, see add_past
        self.plain = self.numerical + self.categorical
        self.numerical = self.numerical + [part for date in self.dates for part in date.parts]
        self.numerical += [name for column in self.text for name, values in self._text_sizes(column, frame[column]).items()
                           if values.nunique() > 1]
        if not self.columns:
            raise ValueError("Tidak ada kolom yang bisa dipakai sebagai fitur. " + "; ".join(self.notes))

    @property
    def columns(self):
        return self.numerical + self.categorical

    def add_past(self, values):
        self.past = values
        self.numerical = self.numerical + values.names

    @staticmethod
    def _kind(profiler, column, values, suspicious, keep):
        """("numerical", "categorical", "date" or "text", None), or (None, why the column is left out)."""
        if not keep and column == _run["id_column"]:
            return None, "kolom ID"
        if not keep and column in suspicious:
            return None, "namanya mirip jawaban (cek kebocoran; pakai keep=[...] kalau aman)"
        if columns.is_date(values):
            return "date", None
        numeric = pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values)
        role = profiler._infer_role(column, values)[0]
        different = values.nunique()
        nearly_unique = different >= 20 and different >= 0.98 * values.count()
        if nearly_unique and "id" in re.split(r"[^a-z0-9]+", str(column).lower()):
            role = "identifier"         # the profiler knows customer_id, but not id_nasabah
        if role == "identifier" and not keep:
            return None, "kolom ID"
        if numeric:
            return "numerical", None
        few = different <= 50 and different <= 0.05 * values.count()       # long names of a few categories
        if (role == "text" and not few) or nearly_unique:
            sentences = columns.words(values.dropna()).mean() >= columns.TEXT_WORDS
            if sentences and (role == "text" or keep):
                return "text", None
            if sentences:       # names of people: they mostly fit the noise of a small table
                return None, "hampir semua nilainya berbeda (pakai keep=[...] untuk membacanya sebagai teks)"
            if not keep:
                return None, "hampir semua nilainya berbeda" if nearly_unique else "isinya kode panjang, bukan kalimat"
        return "categorical", None

    @staticmethod
    def _text_sizes(column, values):
        return {f"{column}__huruf": values.astype("string").fillna("").str.len().astype(float),
                f"{column}__kata": columns.words(values).astype(float)}

    def texts(self, frame):
        return frame[self.text].astype("string").fillna("").astype(object)

    def apply(self, frame):
        missing = [c for c in [*self.plain, *(d.name for d in self.dates), *self.text] if c not in frame.columns]
        if missing:
            raise ValueError(f"Tabel ini tidak punya kolom fitur {missing}. Buat fitur yang sama di train dan test.")
        made = {}
        for date in self.dates:
            made.update(date.numbers(frame[date.name]).items())
        for column in self.text:
            made.update(self._text_sizes(column, frame[column]))
        if self.past:
            made.update(self.past.numbers(frame).items())
        result = {}
        for column in self.numerical:
            result[column] = made[column] if column in made else pd.to_numeric(frame[column]).astype(float)
        for column in self.categorical:
            values = frame[column]
            result[column] = values.astype(object).where(values.isna(), values.astype(str)).where(values.notna(), np.nan)
        return pd.DataFrame(result, index=frame.index)


# ---------------------------------------------------------------- models and metrics
def _models(task, names, n_classes):
    if task == "regression":
        from catboost import CatBoostRegressor
        from lightgbm import LGBMRegressor
        known = RegressionTrainer(random_state=SEED)._build_models()
        known["lightgbm"] = LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=20,
                                          random_state=SEED, n_jobs=2, verbosity=-1)
        known["catboost"] = CatBoostRegressor(iterations=400, learning_rate=0.06, depth=6, random_seed=SEED, thread_count=2,
                                              verbose=False, allow_writing_files=False)
    else:
        known = ClassificationTrainer(random_state=SEED)._build_models(n_classes)
    if names is None:
        return known
    if isinstance(names, dict):
        return names
    names = [names] if isinstance(names, str) else list(names)
    wrong = [n for n in names if n not in known]
    if wrong or not names:
        raise ValueError(f"Model tidak dikenal: {wrong}. Pilihan untuk {task}: {sorted(known)}, "
                         "atau dictionary {nama: model sklearn}")
    return {n: known[n] for n in names}


def _metric(name, task, n_classes):
    allowed = REGRESSION if task == "regression" else BINARY if n_classes == 2 else MULTICLASS
    if name is None:
        return "rmse" if task == "regression" else "macro_f1"
    try:
        found = EvaluationMetricRegistry().resolve(name)
    except ValueError:
        found = name
    if task == "regression" and found in LOG_NAMES:
        return LOG_METRIC
    if task == "regression":
        allowed = (*allowed, LOG_METRIC)
    if found not in allowed:
        raise ValueError(f"Metrik '{name}' tidak bisa dipakai untuk data ini. Pilihan: {list(allowed)}")
    return found


def _lower_is_better(metric):
    return metric in ("rmse", "mae", "mse", "mape", "log_loss", LOG_METRIC)


def _measure(task, y, prediction, n_classes):
    if task == "regression":
        measured = RegressionMetrics.calculate(y, prediction)
        return {name: measured[name] for name in REGRESSION}
    if n_classes > 2:
        measured = MulticlassMetrics.calculate(y, prediction, labels=list(range(n_classes)))
        return {name: measured[name] for name in MULTICLASS}
    positive = prediction[:, 1]
    chosen = prediction.argmax(axis=1)
    measured = ClassificationMetrics.calculate(y, positive, audit_fraction=max(0.05, 1 / len(y)))
    measured.update(accuracy=float(accuracy_score(y, chosen)), f1=float(f1_score(y, chosen, zero_division=0)),
                    macro_f1=float(f1_score(y, chosen, average="macro", zero_division=0)))
    return {name: measured[name] for name in BINARY}


def _raw_prediction(pipeline, features, task, n_classes):
    """Values for regression; one probability column per class for classification."""
    if task == "regression":
        return np.asarray(pipeline.predict(features), dtype=float).ravel()
    found = np.asarray(pipeline.predict_proba(features), dtype=float)
    result = np.zeros((features.shape[0], n_classes))
    result[:, np.asarray(pipeline.classes_, dtype=int)] = found
    return result / result.sum(axis=1, keepdims=True)


# ---------------------------------------------------------------- training
class CrossValidation:
    """Result of ``cross_validate``; ``fit()`` trains the best model on all rows."""

    def __init__(self, table, best_model, metric, problem, runs):
        self.table, self.best_model, self.metric = table, best_model, metric
        self._problem, self._runs = problem, runs
        self._recipes = {name: [(1.0, run)] for name, run in runs.items()}
        self._measured = {name: run.measured for name, run in runs.items()}
        self._details = None
        self._factors = {}      # {model name: factor per class}, see cutoff.py
        self._per_fold = {}     # {"disetel": the recipe that was measured on every fold}
        self._seeds = 1
        self.selected = {}      # {method: features chosen on all rows}

    @property
    def score(self):
        return float(self.table.loc[self.table["model"] == self.best_model, self.metric].iloc[0])

    def fit(self, model=None):
        name = model or self.best_model
        if name not in self._recipes:
            raise ValueError(f"Model '{name}' tidak ikut diuji. Pilihan: {list(self._recipes)}")
        problem = self._problem
        reader, words = problem.read_text(np.arange(len(problem.X)))
        return FittedModel([(weight, _Trained(problem, run.model, problem.X, words, problem.y, run.name))
                            for weight, run in self._recipes[name]], problem, reader, self._factors.get(name))

    def _move_cutoff(self, name, raw):
        """Add "name+ambang" when other cuts between the classes clearly raise an F1 metric. Returns the better name."""
        problem, metric = self._problem, self.metric
        if metric not in cutoff.METRICS:
            return name
        answers = [problem.y.iloc[tested_on].to_numpy() for _, tested_on in problem.folds]
        each, factors = cutoff.per_fold(answers, raw, metric)
        measured = [problem.measure(fold, raw[fold], each[fold]) for fold in range(len(raw))]
        if np.allclose(factors, factors[0]) or not clearly_better(measured, self._measured[name], metric, False):
            return name
        new = f"{name}+{cutoff.NAME}"
        self._factors[new] = factors
        self._add(new, self._recipes[name], measured)
        if problem.n_classes == 2:
            text = f"'{problem.labels[1]}' dipilih mulai peluang {cutoff.cut_of(factors):.2f}, bukan 0.50"
        else:
            text = "pengali peluang " + ", ".join(f"{label} {f:.2f}" for label, f in zip(problem.labels, factors))
        print(f"Ambang keputusan {name}: {text}. {metric} {self._mean(name):.4f} menjadi {self._mean(new):.4f}")
        return new

    def _mean(self, name):
        return float(np.mean([fold[self.metric] for fold in self._measured[name]]))

    def _add(self, name, recipe, measured):
        self._recipes[name], self._measured[name] = recipe, measured
        table = pd.concat([self.table[self.table["model"] != name], pd.DataFrame([_score_row(name, self.metric, measured)])])
        self.table = table.sort_values(self.metric, ascending=_lower_is_better(self.metric), kind="stable").reset_index(drop=True)

    def _state(self):
        return {"table": self.table, **{name: dict(getattr(self, name)) for name in ("_recipes", "_measured", "_factors", "_per_fold")}}

    def _average_seeds(self, count, deadline):
        """Replace the best model by the average of trainings with different seeds, when that scores better."""
        problem, best = self._problem, self.best_model
        base = best.removesuffix(f"+{cutoff.NAME}")
        if base.endswith(f"+{averaging.NAME}"):
            return
        recipe = self._recipes[base]
        found = averaging.average(problem, self._per_fold.get(base) or [recipe] * len(problem.folds), recipe, count, deadline, SEED)
        if found is None:
            return
        members, raw, done = found
        if done == 1:
            if count > 1:
                print("[catatan] Rata-rata beberapa seed dilewati karena waktunya kurang (minutes=N untuk menambah)")
            return
        kept, new = self._state(), f"{base}+{averaging.NAME}"
        self._add(new, members, [problem.measure(fold, values) for fold, values in enumerate(raw)])
        name = self._move_cutoff(new, raw)
        before, after = self._mean(best), self._mean(name)
        # An average is better on new rows as a rule, so unlike tuning this needs no proof beyond the noise.
        if not (after < before if _lower_is_better(self.metric) else after > before):
            vars(self).update(kept)
            print(f"Rata-rata {done} seed tidak lebih baik ({self.metric} {after:.4f}, sebelumnya {before:.4f}); tidak dipakai")
            return
        self.best_model, self._seeds = name, done
        print(f"Rata-rata {done} seed: {self.metric} {before:.4f} menjadi {after:.4f}. Model terakhir juga dilatih {done} kali")

    def improve(self, minutes=5, top=3, seeds=averaging.COUNT):
        """Tune the ``top`` best models for at most ``minutes`` and blend them; kept only when the gain is clear.

        The best model is then trained with several ``seeds`` and averaged, as far as the time allows.
        """
        for name, value in (("minutes", minutes), ("top", top)):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not value > 0:
                raise ValueError(f"{name} harus angka lebih dari 0.")
        if isinstance(seeds, bool) or not isinstance(seeds, int) or not 1 <= seeds <= 20:
            raise ValueError("seeds harus bilangan bulat dari 1 sampai 20.")
        started, seconds, trials = time.monotonic(), minutes * 60, MAX_TRIALS
        if _run["sample"]:
            seconds, trials, seeds = min(seconds, SAMPLE_IMPROVE[0]), SAMPLE_IMPROVE[1], min(seeds, 2)
        if _run["deadline"] is not None:        # the other half is for training on all rows and the submission
            available = max(0.0, (_run["deadline"] - time.monotonic()) / 2)
            if available < seconds:
                print(f"[catatan] Penyetelan dibatasi {available / 60:.1f} menit supaya skrip selesai sebelum --timeout")
                seconds = available
        self._tune(top, seconds * (averaging.TUNING_SHARE if seeds > 1 else 1), trials)
        self._average_seeds(seeds, started + seconds)
        print(f"Terbaik: {self.best_model}, {self.metric} = {self.score:.4f}")
        _write_summary(self)
        return self

    def _tune(self, top, seconds, trials):
        lower = _lower_is_better(self.metric)
        names = [n for n in self.table["model"] if n in self._runs][:max(1, min(int(top), 4))]
        found = improve(self._problem, {n: self._runs[n] for n in names}, self.metric, lower, seconds, trials, SEED)
        parts = [f"{weight:.0%} {run.name} {run.params or '(setelan awal)'}" for weight, run in found.recipe]
        print(f"Penyetelan: {found.trials} setelan dari {names} dicoba dalam {found.seconds:.0f} detik")
        before, best, kept = self.score, self._measured[self.best_model], self._state()
        self.table = self.table[~self.table["model"].str.startswith("disetel")]         # of an earlier improve()
        self._add("disetel", found.recipe, found.measured)
        self._per_fold["disetel"] = found.per_fold
        raw = [sum(weight * run.raw[fold] for weight, run in recipe) for fold, recipe in enumerate(found.per_fold)]
        name = self._move_cutoff("disetel", raw)
        if not clearly_better(self._measured[name], best, self.metric, lower):
            reached = self._mean(name)
            vars(self).update(kept)
            print(f"Penyetelan tidak jelas lebih baik ({self.metric} {reached:.4f}, sebelumnya {before:.4f}); "
                  f"tetap memakai {self.best_model}")
            return
        for old in [n for n in self._recipes if n.startswith("disetel") and n not in set(self.table["model"])]:
            del self._recipes[old]
        self.best_model, self._seeds = name, 1
        self._details = [{"weight": weight, "model": run.name, "params": run.params} for weight, run in found.recipe]
        print("Hasil penyetelan: " + " + ".join(parts))
        print(f"Penyetelan dipakai: {self.metric} {before:.4f} menjadi {self.score:.4f}")


class _Trained:
    """The project's pipeline; the numbers from text columns are added just before the model."""

    def __init__(self, problem, model, features, words, y, name="", fold=-1):
        self.problem = problem
        self.pipeline = problem.pipeline(model, problem.chosen(name, fold), name.endswith(f"+{encoding.NAME}"))
        if words is None:
            self.pipeline.fit(features, y)
        else:
            self.pipeline[-1].fit(self._join(self.pipeline[:-1].fit_transform(features, y), words), y)

    @staticmethod
    def _join(prepared, words):
        if sparse.issparse(prepared):       # many categories
            return sparse.hstack([sparse.csr_matrix(prepared), sparse.csr_matrix(words)], format="csr")
        return np.hstack([prepared, words])

    def raw(self, features, words):
        problem, model = self.problem, self.pipeline
        if words is not None:
            features, model = self._join(self.pipeline[:-1].transform(features), words), self.pipeline[-1]
        return _raw_prediction(model, features, problem.task, problem.n_classes)


def _compare_with_test(problem, features):
    """Once per run, for the features the script made for the test table: do they look like those of train?"""
    if _run["compared"] or _run["sample"] or len(features) != _run["test_rows"] or features.equals(problem.X):
        return
    if _run["deadline"] is not None and _run["deadline"] - time.monotonic() < COMPARE_SECONDS:
        return
    _run["compared"] = True
    made = problem.features         # dates and earlier target values differ by design when the test period comes later
    skip = {part for date in made.dates for part in date.parts} | set(made.past.names if made.past else [])
    used = [c for c in problem.X.columns if c not in skip]
    try:
        found = shift.compare(problem.X[used], features[used], made.categorical, SEED)
    except Exception as error:      # only extra information; the submission must still be written
        print(f"[catatan] Beda data train dan test tidak bisa diperiksa: {type(error).__name__}: {str(error)[:200]}")
        return
    if found is None:
        return
    print("\n".join(found.lines()))
    path = _output("validation_summary.json")
    summary = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**summary, "train_and_test": found.describe()}, indent=2), encoding="utf-8")


class FittedModel:
    def __init__(self, members, problem, reader, factors=None):
        self._members, self._problem, self._reader, self._factors = members, problem, reader, factors

    def _raw(self, frame):
        problem = self._problem
        features = problem.features.apply(frame)
        _compare_with_test(problem, features)
        words = self._reader.transform(problem.features.texts(frame)) if self._reader else None
        return sum(weight * trained.raw(features, words) for weight, trained in self._members)

    def predict(self, frame):
        """Predicted values or class labels, in the row order of ``frame``."""
        raw = self._raw(frame)
        if self._problem.task == "regression":
            raw = self._problem.original_scale(raw)
            return pd.Series(raw, index=frame.index, name=self._problem.target)
        if self._factors is not None:
            raw = raw * self._factors
        labels = np.asarray(self._problem.labels, dtype=object)[raw.argmax(axis=1)]
        return pd.Series(labels, index=frame.index, name=self._problem.target).infer_objects()

    def predict_proba(self, frame):
        """DataFrame with one probability column per class."""
        if self._problem.task == "regression":
            raise ValueError("predict_proba hanya untuk klasifikasi; pakai predict.")
        return pd.DataFrame(self._raw(frame), columns=self._problem.labels, index=frame.index)


class _Problem:
    def __init__(self, train, target, task, ignore, keep, log=False, past_values=None):
        if target not in train.columns:
            raise ValueError(f"Target '{target}' tidak ada di data. Kolom yang ada: {list(train.columns)}")
        self.target, self.log = target, log
        self.notes = []
        for column, reason in _answer_columns(train, target, keep).items():
            if column not in ignore:
                self.notes.append(f"Kolom '{column}' tidak dipakai: {reason}")
                ignore = [*ignore, column]
        train = train.loc[train[target].notna()].reset_index(drop=True)
        self.task = task or self._guess_task(train[target])
        if self.task not in ("classification", "regression"):
            raise ValueError("task harus 'classification' atau 'regression'.")
        if self.task == "classification":
            train = self._without_tiny_classes(train)
            self.labels = sorted(train[target].unique().tolist(), key=lambda v: (str(type(v)), v))
            if len(self.labels) < 2:
                raise ValueError(f"Target '{target}' harus punya minimal dua kelas.")
            y = train[target].map({label: code for code, label in enumerate(self.labels)}).astype(int)
        else:
            self.labels = []
            y = pd.to_numeric(train[target]).astype(float)
            if log:
                if (y < 0).any():
                    raise ValueError(f"Metrik {LOG_METRIC} butuh target yang tidak negatif. Pakai metric='rmse'.")
                y = np.log1p(y)
        self.n_classes = len(self.labels)
        self.train = train
        self.features = _Features(train, target, ignore, keep)
        self.notes += self.features.notes
        if past_values is not None:
            self._add_past(train, y, **past_values)
        self.X, self.y = self.features.apply(train), y
        self.texts = self.features.texts(train) if self.features.text else None
        self._words = {}
        self.encoded, self.groups = [], None        # see encoding.py
        self.selections = {}        # {method: [features of every fold..., features of all rows]}
        self.without_past = [c for c in self.features.columns if not self.features.past or c not in self.features.past.names]
        self.frame = self.X.assign(**{target: y})
        self.certificate = self._certificate()

    def _add_past(self, train, y, time_column, series, horizon, test, folds, optional):
        """``optional``: nobody asked for these features, so data that does not suit them is only a note."""
        try:
            if self.task == "classification" and self.n_classes > 2:
                raise ValueError("Fitur waktu sebelumnya hanya untuk target angka atau dua kelas.")
            columns.time_order(train[time_column])          # no missing or unreadable times
            if series is None:
                skip = {self.target, _run["id_column"]}
                if test is not None:
                    skip |= set(train.columns) - set(test.columns)
                series = past.find_series(train, time_column, skip)
                if series is None:
                    series = []
                    self.notes.append(f"Ada beberapa baris per waktu tanpa kolom yang membedakan deretnya, jadi fitur waktu "
                                      f"sebelumnya memakai rata-rata per waktu (lags=[...] untuk menentukan kolomnya)")
            values = past.PastValues(train, y, time_column, series, horizon, test, folds)
            if not values.names:
                raise ValueError(f"Data latih terlalu pendek untuk menebak {values.horizon} {values.clock.name} ke depan "
                                 "dari nilai sebelumnya.")
        except ValueError as error:
            if not optional:
                raise
            self.notes.append(f"Fitur waktu sebelumnya tidak dibuat: {error}")
            return
        self.features.add_past(values)
        per = f" per {' + '.join(map(str, values.series))}" if values.series else ""
        self.notes.append(f"Fitur waktu sebelumnya{per}: {', '.join(n.removeprefix('lalu__') for n in values.names)}. "
                          f"Hanya memakai nilai yang umurnya minimal {values.horizon} {values.clock.name}"
                          + (" (perkiraan dari ukuran fold; pakai horizon=N kalau jangkauan tebakannya berbeda)" if values.assumed
                             else ", sejauh jangkauan tebakannya"))

    def _guess_task(self, values):
        if pd.api.types.is_bool_dtype(values) or not pd.api.types.is_numeric_dtype(values):
            return "classification"
        whole = np.isclose(values % 1, 0).all()
        return "classification" if whole and values.nunique() <= MAX_CLASSES_GUESS else "regression"

    def _without_tiny_classes(self, train):
        """The full data must be complete; a sample may simply have missed a rare class."""
        counts = train[self.target].value_counts()
        tiny = counts[counts < MIN_CLASS_ROWS].index.tolist()
        if not tiny:
            return train
        if not _run["sample"]:
            raise ValueError(f"Kelas {tiny} punya kurang dari {MIN_CLASS_ROWS} baris di target '{self.target}'. "
                             "Gabungkan atau buang kelas itu, atau pakai task='regression' kalau targetnya angka.")
        self.notes.append(f"Sampel: kelas {tiny} dilewati karena barisnya terlalu sedikit")
        return train.loc[~train[self.target].isin(tiny)].reset_index(drop=True)

    def _certificate(self):
        """The project's readiness gate. Findings that need a person are shown, not hidden."""
        certificate = create_readiness_certificate(
            self.frame, self.target, self.task,
            feature_roles={"numerical": self.features.numerical, "categorical": self.features.categorical},
            reviewed_findings=dict.fromkeys(("duplicate_rows", "outliers", "potential_leakage"),
                                            "Dipertahankan oleh /code dan ditampilkan ke pengguna."),
            class_imbalance_strategy="Tanpa penyeimbangan; ditampilkan ke pengguna.",
        )
        checks = certificate["checks"]
        if checks["duplicate_rows"]["status"] == "REVIEWED":
            self.notes.append(f"{checks['duplicate_rows']['details']['count']} baris kembar tetap dipakai; "
                              "skor bisa terlalu tinggi kalau kembarannya jatuh di fold lain")
        if checks["outliers"]["status"] == "REVIEWED":
            self.notes.append("Ada pencilan yang tetap dipakai di kolom "
                              f"{sorted(checks['outliers']['details']['findings'])[:8]}")
        ratio = checks["class_balance"]["details"]
        if isinstance(ratio, dict) and ratio["imbalance_ratio"] >= 3:
            self.notes.append(f"Kelas tidak seimbang ({ratio['imbalance_ratio']:.1f} banding 1); "
                              "jangan menilai dari accuracy saja")
        return certificate

    def pipeline(self, model, chosen=None, encode=False):
        builder = ClassificationPreprocessor() if self.task == "classification" else RegressionPreprocessor()
        pipeline = builder.build_pipeline(self.frame, self.target, clone(model), readiness_certificate=self.certificate)
        if chosen is not None:
            parts = pipeline.named_steps["preprocessor"]
            parts.transformers = [(name, step, [c for c in names if c in chosen]) for name, step, names in parts.transformers
                                  if any(c in chosen for c in names)]
        if encode:
            parts = pipeline.named_steps["preprocessor"]
            others = [(name, step, [c for c in names if c not in self.encoded]) for name, step, names in parts.transformers]
            encoder = encoding.TargetEncoder(self.n_classes, self.groups, SEED)
            parts.transformers = [(name, step, names) for name, step, names in others if names] + [
                ("target_encoded", Pipeline([("encoder", encoder), ("scaler", StandardScaler())]), self.encoded)]
        return pipeline

    def chosen(self, name, fold=-1):
        """The features of the run "model+method" in a fold (or for all rows); None means all of them."""
        if name.endswith(f"+{past.WITHOUT}"):
            return self.without_past
        found = self.selections.get(name.rpartition("+")[2]) if "+" in name else None
        return found[fold] if found else None

    def _blocks(self, group_column, time_column):
        """The part of every row that is held out while features are chosen; groups and periods stay together."""
        if group_column is not None:
            codes = pd.factorize(self.train[group_column].astype("string").fillna("(kosong)"))[0]
            return np.random.default_rng(SEED).permutation(codes.max() + 1)[codes]
        if time_column is not None:
            return columns.time_order(self.train[time_column]).rank(method="dense").to_numpy()
        return np.random.default_rng(SEED).permutation(len(self.X))

    def select_features(self, method, group_column, time_column, seconds):
        """Choose features for every fold from its training rows only, and once from all rows for the final model."""
        answers = self.y.to_numpy(dtype=float) if self.task == "regression" else np.eye(self.n_classes)[self.y]
        blocks = self._blocks(group_column, time_column)
        found, late = [], False
        parts = [fitted_on for fitted_on, _ in self.folds] + [np.arange(len(self.X))]
        for rows in parts:
            ranks = pd.Series(blocks[rows]).rank(method="dense")
            held = np.ceil(ranks / ranks.max() * 5).to_numpy(dtype=int)       # five parts of about the same size
            chosen, stopped = feature_selection.select(self.X.iloc[rows], answers[rows], self.features.categorical, held,
                                                       method, seconds / len(parts), SEED)
            found.append(chosen)
            late = late or stopped
        self.selections[method] = found
        counts = [f"{c} ({sum(c in fold for fold in found[:-1])}/{len(self.folds)})" for c in found[-1]]
        print(f"Seleksi {method}: {len(counts)} dari {len(self.X.columns)} fitur dipakai. Angka di kurung: terpilih di berapa fold.")
        print("  " + ", ".join(counts))
        if late:
            print(f"[catatan] Seleksi {method} dihentikan karena waktunya habis, jadi pilihannya belum tentu yang terbaik")

    def read_text(self, rows):
        """(TextFeatures learned from these rows, their numbers), or (None, None) without text columns."""
        if self.texts is None:
            return None, None
        reader = columns.TextFeatures(len(self.folds), SEED).fit(self.texts.iloc[rows])
        return reader, reader.transform(self.texts.iloc[rows])

    def fold_words(self, fold):
        """The text numbers of a fold are the same for every model and setting, so they are made once."""
        if fold not in self._words:
            fitted_on, tested_on = self.folds[fold]
            reader, words = self.read_text(fitted_on)
            self._words[fold] = (words, reader.transform(self.texts.iloc[tested_on]) if reader else None)
        return self._words[fold]

    def split_name(self):
        """Equal for two scripts only when they predict the same answers in the same folds."""
        digest = hashlib.sha256(np.asarray(self.train[self.target].astype(str), dtype="U").tobytes())
        for _, tested_on in self.folds:
            digest.update(np.asarray(tested_on, dtype=np.int64).tobytes() + b"|")
        return digest.hexdigest()[:16]

    def _enough_classes(self, fitted_on, tested_on):
        """The metrics for two classes need both of them; more classes may not shrink to two."""
        if self.task == "regression":
            return len(tested_on) > 1 and self.y.iloc[fitted_on].nunique() > 1
        known = self.y.iloc[fitted_on].nunique()
        return known == 2 == self.y.iloc[tested_on].nunique() if self.n_classes == 2 else known > 2

    def splits(self, folds, group_column, time_column=None):
        if not isinstance(folds, int) or folds < 2:
            raise ValueError("folds minimal 2.")
        if time_column is not None:
            return columns.time_splits(self.train[time_column], folds, self._enough_classes)
        groups = None
        if group_column is not None:
            groups = self.train[group_column].astype("string").fillna("(kosong)").to_numpy(dtype=object)
            folds = min(folds, len(set(groups)))
            if folds < 2:
                raise ValueError(f"Kolom grup '{group_column}' harus punya minimal dua nilai berbeda.")
        if self.task == "classification":
            folds = min(folds, int(self.y.value_counts().min()))
            splitter = StratifiedKFold if groups is None else StratifiedGroupKFold
            splitter = splitter(folds, shuffle=True, random_state=SEED)
        else:
            splitter = KFold(folds, shuffle=True, random_state=SEED) if groups is None else GroupKFold(folds)
        return list(splitter.split(self.X, self.y, groups))

    def original_scale(self, values):
        return np.expm1(np.clip(values, 0, MAX_LOG)) if self.log else values

    def measure(self, fold, raw, factors=None):
        if factors is not None:         # only what depends on the chosen class changes
            plain, moved = self.measure(fold, raw), self.measure(fold, cutoff.scale(raw, factors))
            return {name: plain[name] if name in PROBABILITY else moved[name] for name in plain}
        if self.log:
            y = self.y.iloc[self.folds[fold][1]].to_numpy()
            on_log = _measure(self.task, y, np.clip(raw, 0, MAX_LOG), 0)["rmse"]
            return {LOG_METRIC: on_log, **_measure(self.task, np.expm1(y), self.original_scale(raw), 0)}
        return _measure(self.task, self.y.iloc[self.folds[fold][1]].to_numpy(), raw, self.n_classes)

    def run_fold(self, name, model, fold):
        """The predictions for one fold by a model that is trained on the other rows."""
        fitted_on, tested_on = self.folds[fold]
        words, tested_words = self.fold_words(fold)
        trained = _Trained(self, model, self.X.iloc[fitted_on], words, self.y.iloc[fitted_on], name, fold)
        return trained.raw(self.X.iloc[tested_on], tested_words)

    def run_folds(self, name, model, params=None, stop=None):
        """Train and measure on every fold. None when ``stop(run)`` gives up before the last fold."""
        run = Run(name, model, params or {})
        for fold in range(len(self.folds)):
            started = time.monotonic()
            raw = self.run_fold(name, model, fold)
            run.raw.append(raw)
            run.measured.append(self.measure(fold, raw))
            run.seconds = max(run.seconds, time.monotonic() - started)
            if stop and fold + 1 < len(self.folds) and stop(run):
                return None
        return run


def _score_row(name, metric, measured):
    folded = pd.DataFrame(measured, dtype=float)
    return {"model": name, metric: folded[metric].mean(), f"{metric}_std": folded[metric].std(),
            **{m: folded[m].mean() for m in folded.columns if m != metric}}


def _future_test(train):
    """The date column in which the test table starts after the training table, or None."""
    if "test" not in _run["tables"]:
        return None
    dates = [c for c in train.columns if c != _run["target"] and columns.is_date(train[c])]
    if not dates:
        return None
    test = _load("test")
    return next((c for c in dates if c in test.columns and columns.comes_after(train[c], test[c])), None)


def _past_options(train, lags, horizon, time_column, folds):
    """The arguments of ``_Problem._add_past``, or None when no features from earlier target values are wanted."""
    if horizon is not None and (isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1):
        raise ValueError("horizon harus bilangan bulat minimal 1: berapa langkah waktu ke depan yang ditebak.")
    if lags is False or lags is None and time_column is None:
        return None
    if time_column is None:
        raise ValueError("lags butuh time_column, yaitu kolom tanggal atau urutan waktunya.")
    # The whole test table, also in the trial on a sample: its last date decides how far ahead the prediction reaches.
    test = read_table(_run["tables"]["test"]) if "test" in _run["tables"] else None
    if test is not None and time_column not in test.columns:
        test = None
    later = test is not None and columns.is_date(train[time_column]) and columns.comes_after(train[time_column], test[time_column])
    if test is not None and not columns.is_date(train[time_column]):
        later = pd.to_numeric(test[time_column], errors="coerce").min() >= train[time_column].max()
    if lags is None and not later:
        return None
    series = None if lags in (None, True) else [lags] if isinstance(lags, str) else list(lags)
    unknown = [c for c in series or [] if c not in train.columns]
    if unknown:
        raise ValueError(f"Kolom deret {unknown} tidak ada di data. Kolom yang ada: {list(train.columns)}")
    return {"time_column": time_column, "series": series, "horizon": horizon, "test": test if later else None,
            "folds": folds, "optional": lags is None}


def cross_validate(train, target, models=None, metric=None, folds=5, task=None, ignore=(), keep=(), group_column=None,
                   time_column=None, selection=None, lags=None, horizon=None, target_encoding=None):
    """Compare models with cross-validation; preprocessing is learned inside each fold.

    With ``time_column`` every fold trains on the past and is tested on what follows. That is also
    the default when the test table starts after the training table; ``False`` switches it off.

    ``selection`` ("stepwise", "forward", "backward" or a list of them) also trains every model on
    chosen features only. They are chosen inside each fold, and the rows "model+method" show the result.

    ``lags`` adds features from earlier target values: True, or the columns that name a series, such as
    ["store", "item"]. They are made by default when the test table starts after the training table. Only values at
    least ``horizon`` time steps old are used (default: the reach of the test table). The rows "model+tanpa_lag" show
    every model without them.

    ``target_encoding`` replaces a category by the average answer of its rows, learned inside each fold. By default
    every model is also tried with it, as "model+target_encoding", when a category column has many different values.
    True takes every category column, a list names them, and False switches it off.
    """
    ignore = [ignore] if isinstance(ignore, str) else list(ignore)
    keep = [keep] if isinstance(keep, str) else list(keep)
    methods = feature_selection.methods(selection)
    if group_column is not None:
        ignore.append(group_column)
    if time_column in (None, True) and group_column is None:
        time_column = _future_test(train)
        if time_column is not None:
            print(f"[catatan] Tanggal '{time_column}' di test sesudah train, jadi validasi memakai urutan waktu "
                  "(time_column=False untuk pembagian acak)")
    time_column = None if isinstance(time_column, bool) else time_column
    if time_column is not None and time_column not in train.columns:
        raise ValueError(f"Kolom waktu '{time_column}' tidak ada di data. Kolom yang ada: {list(train.columns)}")
    if time_column is not None and group_column is not None:
        raise ValueError("Pilih salah satu: group_column atau time_column.")
    log = metric in LOG_NAMES
    wanted = _past_options(train, lags, horizon, time_column, folds)
    problem = _Problem(train, target, task or ("regression" if log else None), ignore, keep, log, wanted)
    metric = _metric(metric, problem.task, problem.n_classes)
    candidates = _models(problem.task, models, problem.n_classes)
    problem.tunable = set() if isinstance(models, dict) else set(candidates)     # own models are only blended
    problem.folds = splits = problem.splits(folds, group_column, time_column)
    problem.encoded = encoding.find_columns(target_encoding, problem.X, problem.features.categorical)
    if group_column is not None:
        problem.groups = pd.factorize(problem.train[group_column].astype("string").fillna("(kosong)"))[0]
    for note in problem.notes:
        print(f"[catatan] {note}")
    if problem.encoded:
        print(f"[catatan] Setiap model juga dicoba dengan target encoding untuk kolom {problem.encoded}")
    print(f"{problem.task}: {len(problem.X)} baris, {len(problem.features.columns)} fitur, {len(splits)} fold"
          + (f" menurut waktu '{time_column}'" if time_column is not None else ""))

    if methods and len(problem.X.columns) < 2:
        print("[catatan] Seleksi fitur dilewati karena hanya ada satu fitur")
        methods = []
    seconds = SELECTION_SECONDS
    if _run["deadline"] is not None:        # the models still have to be trained after this
        seconds = min(seconds, max(0.0, _run["deadline"] - time.monotonic()) / 4)
    for method in methods:
        problem.select_features(method, group_column, time_column, seconds / len(methods))
    if methods and problem.features.text:
        print("[catatan] Angka TF-IDF dari kolom teks selalu dipakai, tidak ikut diseleksi")

    rows, runs, failed = [], {}, {}
    variants = [*methods, *([past.WITHOUT] if problem.features.past and problem.without_past else []),
                *([encoding.NAME] if problem.encoded else [])]
    plan = {**candidates, **{f"{name}+{variant}": model for name, model in candidates.items() for variant in variants}}
    for name, model in plan.items():
        try:
            runs[name] = problem.run_folds(name, model)
        except Exception as error:      # one unusable model must not hide the others
            failed[name] = f"{type(error).__name__}: {error}"
            print(f"[catatan] Model {name} gagal: {failed[name][:300]}")
            continue
        rows.append(_score_row(name, metric, runs[name].measured))
    if not rows:
        raise RuntimeError(f"Semua model gagal: {failed}")
    table = pd.DataFrame(rows).sort_values(metric, ascending=_lower_is_better(metric)).reset_index(drop=True)
    print(table.round(4).to_string(index=False))
    result = CrossValidation(table, table["model"].iloc[0], metric, problem, runs)
    print(f"Terbaik: {result.best_model}, {metric} = {result.score:.4f} (rata-rata {len(splits)} fold)")
    if methods:
        result.selected = {method: list(problem.selections[method][-1]) for method in methods}
    if len(variants):
        _compare_variants(result, variants)
    result.best_model = result._move_cutoff(result.best_model, runs[result.best_model].raw)
    _write_summary(result)
    return result


def _compare_variants(result, variants):
    """Say for every variant whether its best model beats the same model with all features by more than luck."""
    lower, runs = _lower_is_better(result.metric), result._runs
    for method in variants:
        name = next((n for n in result.table["model"] if n.endswith(f"+{method}")), None)
        base = name and name.removesuffix(f"+{method}")
        if name is None or base not in runs:
            continue
        new, old = runs[name].measured, runs[base].measured
        verdict = ("lebih baik" if clearly_better(new, old, result.metric, lower) else
                   "lebih buruk" if clearly_better(old, new, result.metric, lower) else "bedanya terlalu kecil untuk disimpulkan")
        scores = [np.mean([fold[result.metric] for fold in measured]) for measured in (new, old)]
        other = "cara biasa" if method == encoding.NAME else "semua fitur"
        print(f"{method} dibanding {other} ({base}): {result.metric} {scores[0]:.4f} dan {scores[1]:.4f}, {verdict}")


def _write_summary(result):
    """In the layout that src/run_log reads, so the score lands in the table of experiments."""
    best = result.table[result.table["model"] == result.best_model].iloc[0]
    metrics = {m: float(best[m]) for m in result.table.columns if m != "model" and pd.notna(best[m])}
    summary = {"metrics": metrics, "primary": {"name": result.metric}, "model": result.best_model,
               "split": result._problem.split_name(), "folds": result._measured[result.best_model]}
    rows = result.table.astype(object).where(result.table.notna(), None)
    summary["candidates"] = rows.to_dict("records")
    if result.selected:
        summary["selected_features"] = result.selected
    if result._problem.features.past:
        summary["past_values"] = result._problem.features.past.describe()
    if result.best_model in result._factors:
        factors = result._factors[result.best_model]
        summary["class_factors"] = {str(label): round(float(f), 4) for label, f in zip(result._problem.labels, factors)}
    if result._seeds > 1:
        summary["seeds"] = result._seeds
    if result._details:
        summary["blend"] = result._details
    text = json.dumps(summary, indent=2)
    _output("validation_summary.json").write_text(text, encoding="utf-8")


# ---------------------------------------------------------------- writing
def _output(name):
    if _run["output"] is None:
        raise RuntimeError("kit hanya bisa menulis saat dijalankan lewat /code.")
    _run["output"].mkdir(parents=True, exist_ok=True)
    return _run["output"] / name


def save_table(frame, name):
    """Write a DataFrame as NAME.csv in the run folder."""
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", str(name).removesuffix(".csv")).strip("_") or "tabel"
    if stem.lower() == "submission":
        raise ValueError("Pakai kit.save_submission untuk file submission.")
    path = SubmissionEngine.save_submission(pd.DataFrame(frame), _output(f"{stem}.csv"), overwrite=True)
    print(f"Tabel ditulis: {path.name} ({len(frame)} baris)")


def _check_scale(numbers):
    """A script that trained on the log of the target must turn its predictions back."""
    answers = _run["answers"]
    if answers is None or numbers.shape[1] != 1 or not pd.api.types.is_numeric_dtype(answers):
        return
    answers = answers.dropna()
    middle, low, high = float(numbers.iloc[:, 0].median()), answers.min(), answers.max()
    if answers.nunique() > MAX_CLASSES_GUESS and low >= 0 and middle < low and middle <= np.log1p(high) + 1:
        raise ValueError(f"Prediksi (tengah {middle:.4g}) tampak masih dalam skala log, padahal target '{_run['target']}' "
                         f"antara {low:.4g} dan {high:.4g}. Jangan mengubah target sendiri: pakai kit.cross_validate("
                         f"train, target='{_run['target']}', metric='{LOG_METRIC}'), lalu predict() langsung.")


def save_submission(predictions, id_column=None, prediction_column=None):
    """Write submission.csv from predictions in the row order of the test table.

    With a sample_submission its columns, ids and row order are followed.
    """
    test = _load("test")
    if len(predictions) != len(test):
        raise ValueError(f"Jumlah prediksi {len(predictions)} tidak sama dengan jumlah baris test {len(test)}. "
                         "Jangan membuang baris dari test.")
    has_format = "sample_submission" in _run["tables"]
    sample = load("sample_submission") if has_format else None
    id_column = id_column or _run["id_column"] or (sample.columns[0] if has_format else None)
    if id_column is None or id_column not in test.columns:
        raise ValueError(f"Kolom ID '{id_column}' tidak ada di test. Beri id_column. Kolom test: {list(test.columns)}")
    if test[id_column].isna().any() or test[id_column].duplicated().any():
        raise ValueError(f"Kolom ID '{id_column}' di test punya nilai kosong atau kembar.")

    if isinstance(predictions, pd.DataFrame):
        values = predictions.reset_index(drop=True)
        values.columns = [str(c) for c in values.columns]
    else:
        others = [c for c in sample.columns if c != id_column] if has_format else [_run["target"] or "prediction"]
        name = prediction_column or others[0]
        if has_format and len(others) != 1:
            raise ValueError(f"Submission butuh kolom {others}. Beri DataFrame, misalnya dari predict_proba.")
        values = pd.DataFrame({name: np.asarray(predictions)})
    if values.isna().any().any():
        raise ValueError("Prediksi punya nilai kosong.")
    numbers = values.select_dtypes("number")
    if not np.isfinite(numbers.to_numpy(dtype=float)).all():
        raise ValueError("Prediksi punya nilai tak hingga.")
    _check_scale(numbers)
    submission = pd.concat([test[[id_column]].reset_index(drop=True), values], axis=1)

    if has_format:
        if set(submission.columns) != set(sample.columns):
            raise ValueError(f"Kolom submission {list(submission.columns)} harus sama dengan format {list(sample.columns)}.")
        wanted = sample[[id_column]]
        if _run["sample"]:
            wanted = wanted[wanted[id_column].isin(submission[id_column])]
        if len(wanted) != len(submission) or set(wanted[id_column]) != set(submission[id_column]):
            raise ValueError(f"ID di test tidak sama dengan ID di sample_submission (kolom '{id_column}').")
        submission = wanted.merge(submission, on=id_column, how="left")[list(sample.columns)]
    path = SubmissionEngine.save_submission(submission, _output("submission.csv"), overwrite=True)
    print(f"Submission ditulis: {path.name} ({len(submission)} baris, kolom {list(submission.columns)})")
