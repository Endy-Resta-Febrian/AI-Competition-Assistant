"""The functions that a script written by /code may use for data, training and output.

They only connect project modules that have their own tests: the readiness gate
and preprocessors (src/dataset, src/cleaning), the model lists (src/training),
the metrics (src/evaluation) and the submission writer (src/submission). The
script never sees a file path: it reads tables by name and writes only to its
own run folder, so the original data cannot be changed.
"""

import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold, KFold, StratifiedGroupKFold, StratifiedKFold

from src.cleaning.classification_preprocessing import ClassificationPreprocessor
from src.cleaning.preprocessing import RegressionPreprocessor
from src.code_assistant import KIT_FUNCTIONS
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
REGRESSION = ("rmse", "mae", "mse", "r2", "mape")
NOT_FEATURES = {
    "identifier": "kolom ID",
    "text": "teks bebas",
    "datetime": "tanggal",
}

_run = {"tables": {}, "target": None, "id_column": None, "output": None, "sample": None, "deadline": None}
SAMPLE_IMPROVE = (20, 3)    # seconds and trials of improve() on the sample: only to see that the script works


def configure(settings, output, sample=None, seconds=None):
    """Called by run_script before the script starts; not for the script itself. The script is stopped after ``seconds``."""
    _run.update(tables=dict(settings["tables"]), target=settings.get("target"),
                id_column=settings.get("id_column"), output=Path(output), sample=sample,
                deadline=time.monotonic() + seconds if seconds else None)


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


def load(name):
    """Read "train", "test" or "sample_submission" as a DataFrame."""
    if name not in _run["tables"]:
        raise ValueError(f"Tabel '{name}' tidak diberikan. Tabel yang ada: {sorted(_run['tables'])}")
    frame = read_table(_run["tables"][name])
    if _run["sample"] and name == "train":
        frame = _sample_rows(frame, _run["target"], _run["sample"])
    elif _run["sample"] and name == "test":
        frame = frame.head(_run["sample"])
    return frame


# ---------------------------------------------------------------- features
class _Features:
    """Which columns are used and as what; learned from the training table, applied to every table."""

    def __init__(self, frame, target, ignore, keep):
        unknown = [c for c in [*ignore, *keep] if c not in frame.columns]
        if unknown:
            raise ValueError(f"Kolom tidak ada di data: {unknown}. Kolom yang ada: {list(frame.columns)}")
        self.numerical, self.categorical, self.notes = [], [], []
        profiler = UniversalSchemaProfiler(frame)
        suspicious = {item["column"] for item in DataQualityChecker(frame).check_potential_leakage(target)}
        for column in frame.columns:
            if column == target or column in ignore:
                continue
            values = frame[column]
            reason = None if column in keep else self._reason_to_skip(profiler, column, values, suspicious)
            if values.nunique() < 2:
                reason = "isinya hanya satu nilai"
            if reason:
                self.notes.append(f"Kolom '{column}' tidak dipakai: {reason}")
            elif pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values):
                self.numerical.append(column)
            else:
                self.categorical.append(column)
        if not self.columns:
            raise ValueError("Tidak ada kolom yang bisa dipakai sebagai fitur. " + "; ".join(self.notes))

    @property
    def columns(self):
        return self.numerical + self.categorical

    @staticmethod
    def _reason_to_skip(profiler, column, values, suspicious):
        if column == _run["id_column"]:
            return NOT_FEATURES["identifier"]
        if column in suspicious:
            return "namanya mirip jawaban (cek kebocoran; pakai keep=[...] kalau aman)"
        role = profiler._infer_role(column, values)[0]
        nearly_unique = values.nunique() >= 20 and values.nunique() >= 0.98 * values.count()
        if nearly_unique and "id" in re.split(r"[^a-z0-9]+", str(column).lower()):
            role = "identifier"         # the profiler knows customer_id, but not id_nasabah
        if role in NOT_FEATURES:
            return NOT_FEATURES[role] + " (buat fitur angka atau kategori darinya kalau perlu)"
        if nearly_unique and not pd.api.types.is_numeric_dtype(values):
            return "hampir semua nilainya berbeda"
        return None

    def apply(self, frame):
        missing = [c for c in self.columns if c not in frame.columns]
        if missing:
            raise ValueError(f"Tabel ini tidak punya kolom fitur {missing}. Buat fitur yang sama di train dan test.")
        result = pd.DataFrame(index=frame.index)
        for column in self.numerical:
            result[column] = pd.to_numeric(frame[column]).astype(float)
        for column in self.categorical:
            values = frame[column]
            result[column] = values.astype(object).where(values.isna(), values.astype(str)).where(values.notna(), np.nan)
        return result


# ---------------------------------------------------------------- models and metrics
def _models(task, names, n_classes):
    if task == "regression":
        from lightgbm import LGBMRegressor
        known = RegressionTrainer(random_state=SEED)._build_models()
        known["lightgbm"] = LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=20,
                                          random_state=SEED, n_jobs=2, verbosity=-1)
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
    if found not in allowed:
        raise ValueError(f"Metrik '{name}' tidak bisa dipakai untuk data ini. Pilihan: {list(allowed)}")
    return found


def _lower_is_better(metric):
    return metric in ("rmse", "mae", "mse", "mape", "log_loss")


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
    result = np.zeros((len(features), n_classes))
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

    @property
    def score(self):
        return float(self.table.loc[self.table["model"] == self.best_model, self.metric].iloc[0])

    def fit(self, model=None):
        name = model or self.best_model
        if name not in self._recipes:
            raise ValueError(f"Model '{name}' tidak ikut diuji. Pilihan: {list(self._recipes)}")
        problem = self._problem
        return FittedModel([(weight, problem.pipeline(run.model).fit(problem.X, problem.y))
                            for weight, run in self._recipes[name]], problem)

    def improve(self, minutes=5, top=3):
        """Tune the ``top`` best models for at most ``minutes`` and blend them; kept only when the gain is clear."""
        for name, value in (("minutes", minutes), ("top", top)):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not value > 0:
                raise ValueError(f"{name} harus angka lebih dari 0.")
        seconds, trials = minutes * 60, MAX_TRIALS
        if _run["sample"]:
            seconds, trials = min(seconds, SAMPLE_IMPROVE[0]), SAMPLE_IMPROVE[1]
        if _run["deadline"] is not None:        # the other half is for training on all rows and the submission
            available = max(0.0, (_run["deadline"] - time.monotonic()) / 2)
            if available < seconds:
                print(f"[catatan] Penyetelan dibatasi {available / 60:.1f} menit supaya skrip selesai sebelum --timeout")
                seconds = available
        lower = _lower_is_better(self.metric)
        names = [n for n in self.table["model"] if n in self._runs][:max(1, min(int(top), 4))]
        found = improve(self._problem, {n: self._runs[n] for n in names}, self.metric, lower, seconds, trials, SEED)
        row = _score_row("disetel", self.metric, found.measured)
        parts = [f"{weight:.0%} {run.name} {run.params or '(setelan awal)'}" for weight, run in found.recipe]
        print(f"Penyetelan: {found.trials} setelan dari {names} dicoba dalam {found.seconds:.0f} detik")
        before = self.score
        if not clearly_better(found.measured, self._measured[self.best_model], self.metric, lower):
            print(f"Penyetelan tidak jelas lebih baik ({self.metric} {row[self.metric]:.4f}, sebelumnya {before:.4f}); "
                  f"tetap memakai {self.best_model}")
            return self
        table = pd.concat([self.table[self.table["model"] != row["model"]], pd.DataFrame([row])])
        self.table = table.sort_values(self.metric, ascending=lower).reset_index(drop=True)
        self.best_model = row["model"]
        self._recipes[self.best_model], self._measured[self.best_model] = found.recipe, found.measured
        self._details = [{"weight": weight, "model": run.name, "params": run.params} for weight, run in found.recipe]
        print("Hasil penyetelan: " + " + ".join(parts))
        print(f"Terbaik: {self.best_model}, {self.metric} = {self.score:.4f} (sebelumnya {before:.4f})")
        _write_summary(self)
        return self


class FittedModel:
    def __init__(self, members, problem):
        self._members, self._problem = members, problem

    def _raw(self, frame):
        problem = self._problem
        features = problem.features.apply(frame)
        return sum(weight * _raw_prediction(pipeline, features, problem.task, problem.n_classes)
                   for weight, pipeline in self._members)

    def predict(self, frame):
        """Predicted values or class labels, in the row order of ``frame``."""
        raw = self._raw(frame)
        if self._problem.task == "regression":
            return pd.Series(raw, index=frame.index, name=self._problem.target)
        labels = np.asarray(self._problem.labels, dtype=object)[raw.argmax(axis=1)]
        return pd.Series(labels, index=frame.index, name=self._problem.target).infer_objects()

    def predict_proba(self, frame):
        """DataFrame with one probability column per class."""
        if self._problem.task == "regression":
            raise ValueError("predict_proba hanya untuk klasifikasi; pakai predict.")
        return pd.DataFrame(self._raw(frame), columns=self._problem.labels, index=frame.index)


class _Problem:
    def __init__(self, train, target, task, ignore, keep):
        if target not in train.columns:
            raise ValueError(f"Target '{target}' tidak ada di data. Kolom yang ada: {list(train.columns)}")
        self.target = target
        self.notes = []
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
        self.n_classes = len(self.labels)
        self.train = train
        self.features = _Features(train, target, ignore, keep)
        self.notes += self.features.notes
        self.X, self.y = self.features.apply(train), y
        self.frame = self.X.assign(**{target: y})
        self.certificate = self._certificate()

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

    def pipeline(self, model):
        builder = ClassificationPreprocessor() if self.task == "classification" else RegressionPreprocessor()
        return builder.build_pipeline(self.frame, self.target, clone(model), readiness_certificate=self.certificate)

    def splits(self, folds, group_column):
        if not isinstance(folds, int) or folds < 2:
            raise ValueError("folds minimal 2.")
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

    def measure(self, fold, raw):
        return _measure(self.task, self.y.iloc[self.folds[fold][1]].to_numpy(), raw, self.n_classes)

    def run_folds(self, name, model, params=None, stop=None):
        """Train and measure on every fold. None when ``stop(run)`` gives up before the last fold."""
        run = Run(name, model, params or {})
        for fold, (fitted_on, tested_on) in enumerate(self.folds):
            started = time.monotonic()
            pipeline = self.pipeline(model).fit(self.X.iloc[fitted_on], self.y.iloc[fitted_on])
            raw = _raw_prediction(pipeline, self.X.iloc[tested_on], self.task, self.n_classes)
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


def cross_validate(train, target, models=None, metric=None, folds=5, task=None, ignore=(), keep=(), group_column=None):
    """Compare models with K-fold cross-validation; preprocessing is learned inside each fold."""
    ignore = [ignore] if isinstance(ignore, str) else list(ignore)
    keep = [keep] if isinstance(keep, str) else list(keep)
    if group_column is not None:
        ignore.append(group_column)
    problem = _Problem(train, target, task, ignore, keep)
    metric = _metric(metric, problem.task, problem.n_classes)
    candidates = _models(problem.task, models, problem.n_classes)
    problem.tunable = set() if isinstance(models, dict) else set(candidates)     # own models are only blended
    problem.folds = splits = problem.splits(folds, group_column)
    for note in problem.notes:
        print(f"[catatan] {note}")
    print(f"{problem.task}: {len(problem.X)} baris, {len(problem.features.columns)} fitur, {len(splits)} fold")

    rows, runs, failed = [], {}, {}
    for name, model in candidates.items():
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
    _write_summary(result)
    return result


def _write_summary(result):
    """In the layout that src/run_log reads, so the score lands in the table of experiments."""
    best = result.table.iloc[0]
    metrics = {m: float(best[m]) for m in result.table.columns if m != "model" and pd.notna(best[m])}
    summary = {"metrics": metrics, "primary": {"name": result.metric}, "model": result.best_model}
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


def save_submission(predictions, id_column=None, prediction_column=None):
    """Write submission.csv from predictions in the row order of the test table.

    With a sample_submission its columns, ids and row order are followed.
    """
    test = load("test")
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
