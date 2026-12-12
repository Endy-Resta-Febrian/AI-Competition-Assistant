"""Scenario runner: the existing stages on every scenario (Stage 17, Phase 17.2).

``run_scenarios`` takes a fixtures folder from Phase 17.1 and runs, for each
scenario, these steps in order:

1. ``fixture_contract``: the scenario's files are as the manifest says, the
   test file has no target, the sample ids are the test ids (Phase 17.1)
2. ``dataset_intelligence``: the Stage 3 pipeline on ``train.csv`` with the
   test file; its report and EDA go into the run folder. The readiness
   verdict (often BLOCKED on purpose, e.g. constant columns) is recorded as
   an observation, not judged.
3. ``modality_profile``: the profiler of the scenario's modality (schema
   profiler, Stage 6 text, Stage 5 vision, Stage 7 audio, Stage 8 video,
   Stage 9 multimodal); every file or row must be usable
4. ``reference_baseline``: a majority-class or mean prediction, written as
   ``submission.csv`` in the run folder (a floor, not a model)
5. ``submission_validation``: the Stage 14 file checks on that submission
6. ``score``: the scenario metric of the reference baseline. This is the
   ONLY step that reads ``scoring/test_truth.csv``.

Each step ends PASS, FAIL or SKIP (a stage module or an optional package is
not installed, or an earlier step it needs did not pass). A failing step
never stops the run. Everything is written into a NEW run folder (removed
again if the run itself crashes; ``run.json`` is written last):
``run.json``, ``results.csv`` and one sub-folder per scenario. Paths in
the records are relative or replaced by ``<fixtures>`` / ``<run>``.
No network; nothing outside the run folder is written by this module.
"""

import csv
import hashlib
import json
import math
import platform
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

from src.cross_testing import catalog as cat
from src.cross_testing import fixtures as fx

PHASE_17_2 = "17.2"
RUN_SCHEMA = "aica-cross-run/1"
RUN_FILE = "run.json"
RESULTS_FILE = "results.csv"
PASS, FAIL, SKIP = "PASS", "FAIL", "SKIP"
STEP_NAMES = ("fixture_contract", "dataset_intelligence", "modality_profile", "reference_baseline",
              "submission_validation", "score")
NEEDS = {"submission_validation": ("reference_baseline",), "score": ("reference_baseline",)}
TASK_FAMILY = {"binary_classification": "classification", "multiclass_classification": "classification",
               "regression": "regression"}
MAX_DETAIL = 400


class RunError(ValueError):
    """A run cannot start or a run folder cannot be read."""


class StepSkip(Exception):
    """A step cannot run here (raised by a step to end as SKIP)."""


def _canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
                          .encode("utf-8")).hexdigest()


def _now():
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _read_rows(path):
    with open(path, encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, [])
        return header, [row for row in reader]


class Context:
    """What a step may use. ``truth_path`` is for the score step only."""

    def __init__(self, scenario, scenario_dir, work_dir, entries):
        self.scenario = scenario
        self.scenario_dir = Path(scenario_dir)
        self.work_dir = Path(work_dir)
        self.entries = entries
        self.state = {}

    @property
    def train_path(self):
        return self.scenario_dir / "train.csv"

    @property
    def test_path(self):
        return self.scenario_dir / "test.csv"

    @property
    def sample_path(self):
        return self.scenario_dir / "sample_submission.csv"

    @property
    def truth_path(self):
        return self.scenario_dir / "scoring" / "test_truth.csv"


# ------------------------------------------------------------------ steps

def step_fixture_contract(ctx):
    s = ctx.scenario
    problems = []
    for entry in ctx.entries:
        target = ctx.scenario_dir.parent.joinpath(*PurePosixPath(entry["path"]).parts)
        if not target.is_file():
            problems.append(f"missing {entry['path']}")
            continue
        with open(target, "rb") as handle:
            if hashlib.sha256(handle.read()).hexdigest() != entry["sha256"]:
                problems.append(f"changed {entry['path']}")
    train_header, train = _read_rows(ctx.train_path)
    test_header, test = _read_rows(ctx.test_path)
    sample_header, sample = _read_rows(ctx.sample_path)
    if s["target"] not in train_header:
        problems.append("train has no target column")
    if s["target"] in test_header:
        problems.append("test holds the target column")
    if sample_header != [s["id_column"], s["target"]]:
        problems.append("sample columns are not id and target")
    key = test_header.index(s["id_column"]) if s["id_column"] in test_header else None
    if key is None or [r[0] for r in sample] != [r[key] for r in test]:
        problems.append("sample ids are not the test ids")
    if (len(train), len(test)) != (s["train_rows"], s["test_rows"]):
        problems.append(f"rows {len(train)}/{len(test)}, expected {s['train_rows']}/{s['test_rows']}")
    if problems:
        return FAIL, "; ".join(problems), {}
    return PASS, f"{len(ctx.entries)} files verified; train {len(train)}, test {len(test)} rows", {}


def step_dataset_intelligence(ctx):
    import pandas as pd
    from src.dataset.intelligence import DatasetIntelligencePipeline

    s = ctx.scenario
    train = pd.read_csv(ctx.train_path, encoding="utf-8")
    test = pd.read_csv(ctx.test_path, encoding="utf-8")
    report = DatasetIntelligencePipeline(
        train, target=s["target"], task_type=TASK_FAMILY[s["task"]], id_column=s["id_column"],
        test_dataframe=test, output_dir=ctx.work_dir / "dataset_intelligence", prefix=s["id"],
    ).run(save_report=True)
    rows = report.get("dataset", {}).get("rows")
    readiness = report.get("readiness") or {}
    blocked = sorted({str(i.get("check")) for i in readiness.get("issues", []) or []
                      if isinstance(i, dict) and i.get("level") == "BLOCKED"})
    observations = {"readiness": readiness.get("status"), "blocked_checks": blocked}
    if rows != s["train_rows"]:
        return FAIL, f"report has {rows} rows, train has {s['train_rows']}", observations
    detail = f"report written; readiness {readiness.get('status')}"
    if blocked:
        detail += " (" + ", ".join(blocked) + ")"
    return PASS, detail, observations


def _profile_tabular(ctx):
    import pandas as pd
    from src.dataset.schema_profiler import UniversalSchemaProfiler

    frame = pd.read_csv(ctx.train_path, encoding="utf-8")
    profile = UniversalSchemaProfiler(frame).profile(target_column=ctx.scenario["target"])
    found = len(profile.get("columns", []))
    return found, frame.shape[1], "columns profiled"


def _profile_text(ctx):
    from src.nlp.text_loader import load_text_dataset
    from src.nlp.text_profiler import profile_text_dataset

    s = ctx.scenario
    report = profile_text_dataset(load_text_dataset(ctx.train_path, text_columns=["text"], target_column=s["target"]))
    return report.get("row_count"), s["train_rows"], "text rows profiled"


def _profile_image(ctx):
    from src.vision.dataset_profiler import VisionDatasetProfiler

    s = ctx.scenario
    summary = VisionDatasetProfiler().profile(ctx.scenario_dir / "media")["summary"]
    return summary.get("valid_images"), s["train_rows"] + s["test_rows"], "valid images"


def _profile_audio(ctx):
    from src.audio.audio_profiler import profile_audio_dataset

    s = ctx.scenario
    report = profile_audio_dataset(str(ctx.train_path), path_column="audio_path", label_column=s["target"],
                                   audio_root=str(ctx.scenario_dir))
    return report["summary"].get("usable_files"), s["train_rows"], "usable audio files"


def _profile_video(ctx):
    from src.video.video_profiler import profile_video_dataset

    s = ctx.scenario
    report = profile_video_dataset(str(ctx.train_path), path_column="video_path", label_column=s["target"],
                                   video_root=str(ctx.scenario_dir))
    return report["summary"].get("usable_files"), s["train_rows"], "usable video files"


def _profile_multimodal(ctx):
    from src.multimodal.multimodal_profiler import profile_multimodal_dataset

    s = ctx.scenario
    report = profile_multimodal_dataset(str(ctx.train_path), id_column=s["id_column"], label_column=s["target"],
                                        data_root=str(ctx.scenario_dir))
    return report["summary"].get("usable_samples"), s["train_rows"], "usable samples"


PROFILERS = {"tabular": _profile_tabular, "text": _profile_text, "image": _profile_image,
             "audio": _profile_audio, "video": _profile_video, "multimodal": _profile_multimodal}


def step_modality_profile(ctx):
    found, expected, what = PROFILERS[ctx.scenario["modality"]](ctx)
    observations = {"found": found, "expected": expected}
    if found != expected:
        return FAIL, f"{found} of {expected} {what}", observations
    return PASS, f"{found} of {expected} {what}", observations


def step_reference_baseline(ctx):
    s = ctx.scenario
    header, rows = _read_rows(ctx.train_path)
    values = [r[header.index(s["target"])] for r in rows]
    if s["task"] == "regression":
        numbers = [float(v) for v in values]
        answer, kind = f"{sum(numbers) / len(numbers):.4f}", "mean"
    else:
        counts = {}
        for v in values:
            counts[v] = counts.get(v, 0) + 1
        answer, kind = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0], "majority"
    sample_header, sample = _read_rows(ctx.sample_path)
    target = ctx.work_dir / "submission.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(sample_header)
        for row in sample:
            writer.writerow([row[0], answer])
    ctx.state["submission"] = target
    ctx.state["answer"] = answer
    return PASS, f"{kind} baseline '{answer}' for {len(sample)} rows -> submission.csv", {"baseline": kind, "answer": answer}


def step_submission_validation(ctx):
    from src.prediction_submission.validation import validate_file

    report = validate_file(str(ctx.state["submission"]), str(ctx.sample_path), ctx.scenario["id_column"])
    warned = [c.get("check") for c in report.get("checks", []) if c.get("status") == "WARN"]
    failed = [c.get("check") for c in report.get("checks", []) if c.get("status") == "FAIL"]
    observations = {"status": report.get("status"), "warn": warned, "fail": failed}
    if not report.get("ready"):
        return FAIL, f"Stage 14 says {report.get('status')}: " + ", ".join(failed), observations
    note = f" (warnings: {', '.join(warned)}; a constant baseline is expected to warn)" if warned else ""
    return PASS, f"Stage 14 file checks {report.get('status')}{note}", observations


def score_predictions(metric, truth, predicted, positive=None):
    """Score labels or numbers (lists of strings). Standard library only."""
    if len(truth) != len(predicted) or not truth:
        raise ValueError("truth and predictions differ in length or are empty")
    if metric == "accuracy":
        return sum(t == p for t, p in zip(truth, predicted)) / len(truth)
    if metric in ("f1", "f1_macro"):
        labels = [positive] if metric == "f1" else sorted(set(truth) | set(predicted))
        scores = []
        for label in labels:
            tp = sum(t == label and p == label for t, p in zip(truth, predicted))
            fp = sum(t != label and p == label for t, p in zip(truth, predicted))
            fn = sum(t == label and p != label for t, p in zip(truth, predicted))
            scores.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
        return sum(scores) / len(scores)
    t = [float(v) for v in truth]
    p = [float(v) for v in predicted]
    if metric == "rmse":
        return math.sqrt(sum((a - b) ** 2 for a, b in zip(t, p)) / len(t))
    if metric == "mae":
        return sum(abs(a - b) for a, b in zip(t, p)) / len(t)
    if metric == "r2":
        mean = sum(t) / len(t)
        total = sum((a - mean) ** 2 for a in t)
        return 0.0 if total == 0 else 1 - sum((a - b) ** 2 for a, b in zip(t, p)) / total
    raise StepSkip(f"metric {metric} needs scores, not labels")


def step_score(ctx):
    s = ctx.scenario
    truth_header, truth_rows = _read_rows(ctx.truth_path)
    sub_header, sub_rows = _read_rows(ctx.state["submission"])
    truth = {r[0]: r[truth_header.index(s["target"])] for r in truth_rows}
    ids = [r[0] for r in sub_rows]
    if set(ids) != set(truth):
        return FAIL, "submission ids differ from the truth ids", {}
    positive = s["classes"][1] if s["task"] == "binary_classification" else None
    value = score_predictions(s["metric"], [truth[i] for i in ids], [r[1] for r in sub_rows], positive)
    value = round(value, 6)
    return PASS, f"{s['metric']} {value} for the reference baseline", {"metric": s["metric"], "value": value}


STEPS = (
    ("fixture_contract", step_fixture_contract),
    ("dataset_intelligence", step_dataset_intelligence),
    ("modality_profile", step_modality_profile),
    ("reference_baseline", step_reference_baseline),
    ("submission_validation", step_submission_validation),
    ("score", step_score),
)


# ------------------------------------------------------------------ running

def _scrub(text, roots):
    text = str(text)
    for placeholder, root in roots:
        for form in {str(root), str(root).replace("\\", "/"), str(root).replace("/", "\\")}:
            if form:
                text = text.replace(form, placeholder)
    text = fx.ABSOLUTE.sub("<path>", text)
    text = " ".join(text.split())
    return text if len(text) <= MAX_DETAIL else text[:MAX_DETAIL - 3] + "..."


def _clean(value, roots):
    if isinstance(value, str):
        return _scrub(value, roots)
    if isinstance(value, dict):
        return {str(k): _clean(v, roots) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v, roots) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return _scrub(repr(value), roots)


def run_step(name, function, ctx, done, roots):
    """Run one step and return its record. Never raises for a failing stage."""
    started = time.perf_counter()
    missing = [n for n in NEEDS.get(name, ()) if done.get(n) != PASS]
    if missing:
        status, detail, observations = SKIP, f"needs {', '.join(missing)} to pass first", {}
    else:
        try:
            status, detail, observations = function(ctx)
        except StepSkip as error:
            status, detail, observations = SKIP, str(error), {}
        except ImportError as error:
            status, detail, observations = SKIP, f"not installed: {getattr(error, 'name', None) or error}", {}
        except Exception as error:  # a stage failure is a result, not a crash of the run
            status, detail, observations = FAIL, f"{type(error).__name__}: {error}", {}
    if status not in (PASS, FAIL, SKIP):
        status, detail = FAIL, f"step returned an unknown status {status!r}"
    return {"step": name, "status": status, "detail": _scrub(detail, roots),
            "observations": _clean(observations or {}, roots),
            "seconds": round(time.perf_counter() - started, 3)}


def _result_core(scenarios):
    return [{"id": s["id"], "steps": [{k: v for k, v in step.items() if k != "seconds"} for step in s["steps"]]}
            for s in scenarios]


def run_scenarios(fixtures_dir, output_dir, scenario_ids=None, step_names=None, steps=None, progress=None):
    """Run the steps on the fixtures and write a NEW run folder. Returns the run record."""
    fixtures = Path(fixtures_dir)
    output = Path(output_dir)
    if output.exists():
        raise RunError(f"run folder already exists (choose a new one): {output}")
    check = fx.check_fixtures(fixtures)
    if check["verdict"] != "PASS":
        raise RunError("the fixtures do not verify: " + "; ".join(check["problems"][:5]))
    manifest = fx.read_manifest(fixtures)
    available = list(manifest["scenarios"])
    wanted = available if not scenario_ids else list(dict.fromkeys(scenario_ids))
    unknown = [sid for sid in wanted if sid not in available]
    if unknown:
        raise RunError("not in these fixtures: " + ", ".join(unknown))
    steps = tuple(steps or STEPS)
    if step_names:
        names = {n for n, _ in steps}
        bad = [n for n in step_names if n not in names]
        if bad:
            raise RunError("unknown step: " + ", ".join(bad) + f" (choose from {', '.join(n for n, _ in steps)})")
        steps = tuple((n, f) for n, f in steps if n in step_names)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir()          # new folder; run.json is written last, so a folder without it is not a run
    roots = [("<run>", output.resolve()), ("<fixtures>", fixtures.resolve()), ("<run>", output), ("<fixtures>", fixtures)]
    record = {"schema": RUN_SCHEMA, "phase": PHASE_17_2, "started_at": _now(),
              "fixtures": {"name": fixtures.name, "fixtures_sha256": manifest["fixtures_sha256"], "seed": manifest["seed"]},
              "steps": [n for n, _ in steps], "python": platform.python_version(), "system": platform.system(),
              "scenarios": []}
    try:
        for sid in wanted:
            scenario = cat.get_scenario(sid)
            entries = [e for e in manifest["files"] if e["scenario"] == sid]
            ctx = Context(scenario, fixtures / sid, output / sid, entries)
            ctx.work_dir.mkdir(parents=True, exist_ok=True)
            done, rows = {}, []
            for name, function in steps:
                result = run_step(name, function, ctx, done, roots)
                done[name] = result["status"]
                rows.append(result)
                if progress:
                    progress(sid, result)
            record["scenarios"].append({"id": sid, "modality": scenario["modality"], "task": scenario["task"],
                                        "metric": scenario["metric"], "steps": rows})
        totals = {PASS: 0, FAIL: 0, SKIP: 0}
        for s in record["scenarios"]:
            for step in s["steps"]:
                totals[step["status"]] += 1
        record.update(finished_at=_now(), totals=totals, verdict=FAIL if totals[FAIL] else PASS,
                      result_sha256=_canonical(_result_core(record["scenarios"])))
        with open(output / RUN_FILE, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(record, handle, indent=2, sort_keys=True)
            handle.write("\n")
        with open(output / RESULTS_FILE, "w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(["scenario", "modality", "task", "step", "status", "seconds", "detail"])
            for s in record["scenarios"]:
                for step in s["steps"]:
                    writer.writerow([s["id"], s["modality"], s["task"], step["step"], step["status"],
                                     step["seconds"], step["detail"]])
    except Exception:
        shutil.rmtree(output, ignore_errors=True)
        raise
    return record


def read_run(run_dir):
    path = Path(run_dir) / RUN_FILE
    if not path.is_file():
        raise RunError(f"no {RUN_FILE} in {run_dir}")
    try:
        with open(path, encoding="utf-8") as handle:
            record = json.load(handle)
    except (OSError, ValueError) as error:
        raise RunError(f"cannot read {RUN_FILE}: {error}") from error
    if not isinstance(record, dict) or record.get("schema") != RUN_SCHEMA:
        raise RunError(f"{RUN_FILE} is not a {RUN_SCHEMA} record")
    if _canonical(_result_core(record.get("scenarios", []))) != record.get("result_sha256"):
        raise RunError(f"{RUN_FILE} was changed after the run (result_sha256 does not match)")
    return record


def render_run(record, failures_only=False):
    width = max([len(s["id"]) for s in record["scenarios"]] + [8])
    names = record["steps"]
    short = {"fixture_contract": "contract", "dataset_intelligence": "dataset", "modality_profile": "profile",
             "reference_baseline": "baseline", "submission_validation": "validate", "score": "score"}
    lines = [f"Cross-test run: {record['verdict']}  (fixtures {record['fixtures']['fixtures_sha256'][:16]}, "
             f"Python {record.get('python')}, {record.get('system')})",
             f"{'scenario':<{width}}  " + "  ".join(f"{short.get(n, n)[:9]:<9}" for n in names)]
    for s in record["scenarios"]:
        statuses = {step["step"]: step["status"] for step in s["steps"]}
        lines.append(f"{s['id']:<{width}}  " + "  ".join(f"{statuses.get(n, '-'):<9}" for n in names))
    t = record["totals"]
    lines.append(f"PASS {t[PASS]}, FAIL {t[FAIL]}, SKIP {t[SKIP]}")
    for s in record["scenarios"]:
        for step in s["steps"]:
            if step["status"] != PASS or not failures_only and step["step"] in ("dataset_intelligence", "score"):
                lines.append(f"  {step['status']:<4} {s['id']} / {step['step']}: {step['detail']}")
    return "\n".join(lines)
