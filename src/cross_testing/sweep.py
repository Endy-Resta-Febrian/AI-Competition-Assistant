"""Compatibility sweep over your own local datasets (Stage 17, Phase 17.5).

``sweep_datasets(data_dir)`` looks at the CSV files under a folder and says,
for each one, whether the assistant can work with it: how it reads (delimiter,
encoding, rows, columns), which modality it looks like, whether a target and
a task can be determined, and what would get in the way (missing values,
duplicate rows, constant columns, media files that do not exist, names that
look like test answers). Train/test files in the same folder are checked as
a pair.

It READS ONLY. It runs no training, no EDA and no stage pipeline (those write
plots and reports); it uses the Stage 3 schema profiler and the target and
task detection of Stage 3 on at most ``MAX_ROWS`` rows. It never opens a file
outside ``data_dir``, follows no link out of it, and never prints a cell
value: only column names, counts and relative paths. ``write_sweep_report``
writes one NEW JSON file (refused if it exists).

Optional ``--spec FILE``: ``{"datasets": {"relative/path.csv": {"target": "quality",
"task": "regression", "id_column": null, "sep": ";"}}}`` tells the sweep what
you know; unknown keys are refused.
"""

import csv
import json
import os
import re
from pathlib import Path, PurePosixPath

from src.cross_testing import fixtures as fx
from src.cross_testing import guard as gd

PHASE_17_5 = "17.5"
SWEEP_SCHEMA = "aica-cross-sweep/1"
PASS, WARN, FAIL, SKIP = "PASS", "WARN", "FAIL", "SKIP"
RANK = {PASS: 0, SKIP: 1, WARN: 2, FAIL: 3}
MAX_FILES = 200
MAX_DEPTH = 5
MAX_ROWS = 50000
SNIFF_BYTES = 65536
DELIMITERS = ",;\t|"
SPEC_KEYS = {"target", "task", "id_column", "sep", "encoding"}
MEDIA = {"image": {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".tif", ".tiff", ".webp"},
         "audio": {".wav", ".mp3", ".flac", ".ogg", ".m4a"},
         "video": {".mp4", ".avi", ".mov", ".mkv", ".webm"}}
LABEL_FILE = re.compile(r"(?i)(?:test[_-]?labels?|solution|answers?|ground[_-]?truth)")
LABEL_COLUMN = re.compile(r"(?i)^(?:y_true|y_test|test_?labels?|ground_?truth|solution)$")
TEST_NAME = re.compile(r"(?i)(?:^|[^a-z])test(?:[^a-z]|$)")
TRAIN_NAME = re.compile(r"(?i)(?:^|[^a-z])train(?:[^a-z]|$)")
SKIP_DIRS = {".git", "__pycache__", ".venv", "node_modules", ".ipynb_checkpoints"}


class SweepError(ValueError):
    """The sweep cannot run or its report cannot be written."""


def _check(name, status, detail):
    return {"check": name, "status": status, "detail": str(detail)[:300]}


def _worst(checks):
    return max((c["status"] for c in checks), key=lambda s: RANK[s], default=PASS)


def load_spec(path):
    try:
        with open(path, encoding="utf-8") as handle:
            spec = json.load(handle)
    except (OSError, ValueError) as error:
        raise SweepError(f"cannot read the spec: {error}") from error
    items = spec.get("datasets") if isinstance(spec, dict) else None
    if not isinstance(items, dict):
        raise SweepError('the spec needs {"datasets": {"relative/path.csv": {...}}}')
    for rel, entry in items.items():
        if not isinstance(entry, dict) or set(entry) - SPEC_KEYS:
            raise SweepError(f"spec entry {rel!r}: use only {', '.join(sorted(SPEC_KEYS))}")
        if entry.get("task") not in (None, "classification", "regression"):
            raise SweepError(f"spec entry {rel!r}: task must be classification or regression")
    return {str(PurePosixPath(rel.replace("\\", "/"))): entry for rel, entry in items.items()}


def discover(data_dir):
    """Relative POSIX paths of the CSV files under ``data_dir`` (links that leave it are skipped)."""
    root = Path(data_dir)
    if not root.is_dir():
        raise SweepError(f"not a folder: {root}")
    real_root = os.path.realpath(root)
    found, skipped = [], []
    for current, dirs, files in os.walk(root):
        depth = len(Path(current).relative_to(root).parts)
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS and depth < MAX_DEPTH)
        for name in sorted(files):
            if not name.lower().endswith(".csv"):
                continue
            full = Path(current) / name
            if not os.path.realpath(full).startswith(real_root + os.sep):
                skipped.append(full.relative_to(root).as_posix())
                continue
            found.append(full.relative_to(root).as_posix())
    return sorted(found)[:MAX_FILES], skipped, len(found) > MAX_FILES


def _sniff(path, spec_sep=None):
    with open(path, "rb") as handle:
        head = handle.read(SNIFF_BYTES)
    text = head.decode("utf-8-sig", errors="replace")
    if spec_sep:
        return spec_sep
    first = text.splitlines()[0] if text.splitlines() else ""
    try:
        return csv.Sniffer().sniff(text, delimiters=DELIMITERS).delimiter
    except csv.Error:
        counts = {d: first.count(d) for d in DELIMITERS}
        best = max(counts, key=counts.get)
        return best if counts[best] else ","


def _count_rows(path, sep, encoding):
    import pandas as pd
    total = 0
    for chunk in pd.read_csv(path, sep=sep, encoding=encoding, usecols=[0], chunksize=100000, dtype=str):
        total += len(chunk)
    return total


def _media_kind(value):
    suffix = PurePosixPath(str(value).replace("\\", "/")).suffix.lower()
    for kind, suffixes in MEDIA.items():
        if suffix in suffixes:
            return kind
    return None


def _column_kinds(df):
    media, text = {}, []
    for column in df.columns:
        series = df[column].dropna()
        if series.empty or series.dtype.kind in "biufc":
            continue
        values = series.astype(str).head(200)
        kinds = [k for k in (_media_kind(v) for v in values) if k]
        if len(kinds) >= 0.8 * len(values):
            media[str(column)] = max(set(kinds), key=kinds.count)
        elif values.str.len().mean() > 30 and series.nunique() > 0.5 * len(series):
            text.append(str(column))
    return media, text


def _modality(media, text):
    kinds = set(media.values())
    if len(kinds) + (1 if text else 0) > 1 or (kinds and text):
        return "multimodal"
    if kinds:
        return next(iter(kinds))
    return "text" if text else "tabular"


def _media_exists(df, media, csv_dir, root):
    missing, total = 0, 0
    for column in media:
        for value in df[column].dropna().astype(str).head(2000):
            total += 1
            rel = PurePosixPath(value.replace("\\", "/"))
            if rel.is_absolute() or ".." in rel.parts or ":" in (rel.parts[0] if rel.parts else ""):
                missing += 1
                continue
            if not (csv_dir.joinpath(*rel.parts).is_file() or root.joinpath(*rel.parts).is_file()):
                missing += 1
    return missing, total


def _target_and_task(df, entry):
    from src.dataset.ml_readiness import MLReadinessEngine

    engine = MLReadinessEngine(df)
    given = entry.get("target")
    if given:
        if given not in df.columns:
            return {"column": given, "source": "spec", "task": None, "status": "missing_column"}
        selection = engine.determine_target(given)
        source = "spec"
    else:
        selection = engine.determine_target(None)
        source = selection.get("selection")
    column = selection.get("column")
    if column is None:
        return {"column": None, "source": source, "task": None, "status": "undetermined",
                "candidates": selection.get("candidates", [])}
    info = engine.determine_task_type(column, entry.get("task"))
    return {"column": column, "source": source, "task": info.get("task_type"), "variant": info.get("task_variant"),
            "status": info.get("status")}


def inspect_table(root, rel, entry=None):
    """Inspect one CSV (reads only). Returns the record of the file."""
    import pandas as pd
    from src.dataset.schema_profiler import UniversalSchemaProfiler

    entry = entry or {}
    path = Path(root) / Path(*PurePosixPath(rel).parts)
    record = {"path": rel, "checks": []}
    checks = record["checks"]
    encoding = entry.get("encoding") or "utf-8-sig"
    try:
        sep = _sniff(path, entry.get("sep"))
        df = pd.read_csv(path, sep=sep, encoding=encoding, nrows=MAX_ROWS)
        rows = _count_rows(path, sep, encoding) if len(df) >= MAX_ROWS else len(df)
    except Exception as error:
        checks.append(_check("readable", FAIL, f"{type(error).__name__}: {str(error)[:160]}"))
        record["status"] = FAIL
        return record
    record.update({"delimiter": {",": "comma", ";": "semicolon", "\t": "tab", "|": "pipe"}.get(sep, sep),
                   "encoding": encoding, "rows": int(rows), "columns": int(df.shape[1]),
                   "sampled_rows": int(len(df))})
    checks.append(_check("readable", PASS, f"{rows} rows, {df.shape[1]} columns, {record['delimiter']}-separated"))
    problems = []
    if rows < 2 or df.shape[1] < 2:
        problems.append("fewer than 2 rows or 2 columns")
    names = [str(c) for c in df.columns]
    if len(set(names)) != len(names):
        problems.append("duplicate column names")
    checks.append(_check("shape", FAIL if problems else PASS, "; ".join(problems) or "at least 2 rows and 2 columns"))
    unnamed = [n for n in names if n.startswith("Unnamed")]
    if unnamed:
        checks.append(_check("header", WARN, f"{len(unnamed)} unnamed column(s); wrong delimiter or an index column?"))
    if problems:
        record["status"] = _worst(checks)
        return record
    media, text = _column_kinds(df)
    record["media_columns"], record["text_columns"] = media, text
    record["modality"] = _modality(media, text)
    try:
        profile = UniversalSchemaProfiler(df).profile()
        checks.append(_check("schema_profile", PASS, f"{len(profile.get('columns', []))} columns profiled"))
    except Exception as error:
        checks.append(_check("schema_profile", FAIL, f"{type(error).__name__}: {str(error)[:160]}"))
    try:
        target = _target_and_task(df, entry)
    except Exception as error:
        target = {"column": None, "status": "error", "source": None, "task": None}
        checks.append(_check("target", FAIL, f"{type(error).__name__}: {str(error)[:160]}"))
    else:
        if target["status"] == "missing_column":
            checks.append(_check("target", FAIL, "the target named in the spec is not a column"))
        elif target["column"] is None:
            checks.append(_check("target", WARN, "no target found; name one in the spec (a test file has none, which is fine)"))
        elif target["task"] is None:
            checks.append(_check("target", WARN, f"target '{target['column']}' found but the task is ambiguous; set task in the spec"))
        else:
            checks.append(_check("target", PASS, f"target '{target['column']}' -> {target['task']}"
                                 + (f" ({target['variant']})" if target.get("variant") else "")))
    record["target"] = {k: v for k, v in target.items() if k != "candidates"}
    missing_share = df.isna().mean()
    heavy = [str(c) for c in df.columns if missing_share[c] > 0.5]
    some = int((missing_share > 0).sum())
    checks.append(_check("missing", WARN if heavy else PASS,
                         f"{len(heavy)} column(s) over 50% empty: {', '.join(heavy[:5])}" if heavy
                         else f"{some} column(s) with empty cells, none over 50%"))
    duplicates = int(df.duplicated().sum())
    checks.append(_check("duplicates", WARN if duplicates else PASS, f"{duplicates} duplicate row(s)" if duplicates
                         else "no duplicate row"))
    constant = [str(c) for c in df.columns if df[c].nunique(dropna=True) <= 1]
    checks.append(_check("constant", WARN if constant else PASS,
                         f"constant column(s): {', '.join(constant[:5])}" if constant else "no constant column"))
    if media:
        gone, total = _media_exists(df, media, path.parent, Path(root))
        checks.append(_check("media_files", FAIL if gone else PASS,
                             f"{gone} of {total} listed media file(s) not found" if gone else f"all {total} listed media files exist"))
    suspicious = [n for n in names if LABEL_COLUMN.match(n)]
    if LABEL_FILE.search(PurePosixPath(rel).name) or suspicious:
        checks.append(_check("label_names", WARN, "name looks like test answers" +
                             (f" (columns: {', '.join(suspicious)})" if suspicious else "")))
    else:
        checks.append(_check("label_names", PASS, "no file or column name looks like test answers"))
    record["status"] = _worst(checks)
    return record


def _pairs(paths):
    """(train, test) pairs of CSVs in the same folder."""
    by_dir = {}
    for rel in paths:
        parent = str(PurePosixPath(rel).parent)
        by_dir.setdefault(parent, []).append(rel)
    pairs = []
    for parent, items in sorted(by_dir.items()):
        train = [p for p in items if TRAIN_NAME.search(PurePosixPath(p).name) and not TEST_NAME.search(PurePosixPath(p).name)]
        test = [p for p in items if TEST_NAME.search(PurePosixPath(p).name) and not TRAIN_NAME.search(PurePosixPath(p).name)]
        for tr in train:
            stem = re.sub(r"(?i)train", "", PurePosixPath(tr).name)
            match = [t for t in test if re.sub(r"(?i)test", "", PurePosixPath(t).name) == stem] or test[:1]
            if match:
                pairs.append((tr, match[0]))
    return pairs


def check_pair(root, train_rel, test_rel, records, specs):
    """Is the test file a fair partner of the train file? Reads only."""
    import pandas as pd

    train_rec, test_rec = records.get(train_rel), records.get(test_rel)
    checks = []
    if not train_rec or not test_rec or "delimiter" not in train_rec or "delimiter" not in test_rec \
            or FAIL in (train_rec["status"], test_rec["status"]):
        return {"train": train_rel, "test": test_rel,
                "checks": [_check("pair", SKIP, "one of the files is not usable on its own (see its own checks)")],
                "status": SKIP}
    sep_of = {"comma": ",", "semicolon": ";", "tab": "\t", "pipe": "|"}
    tr = pd.read_csv(Path(root) / Path(*PurePosixPath(train_rel).parts), sep=sep_of.get(train_rec["delimiter"], ","),
                     encoding=train_rec["encoding"], nrows=MAX_ROWS)
    te = pd.read_csv(Path(root) / Path(*PurePosixPath(test_rel).parts), sep=sep_of.get(test_rec["delimiter"], ","),
                     encoding=test_rec["encoding"], nrows=MAX_ROWS)
    target = (train_rec.get("target") or {}).get("column")
    extra = [str(c) for c in te.columns if c not in tr.columns]
    absent = [str(c) for c in tr.columns if c not in te.columns and c != target]
    checks.append(_check("columns", FAIL if absent else WARN if extra else PASS,
                         f"test lacks feature column(s): {', '.join(absent[:5])}" if absent else
                         f"test has extra column(s): {', '.join(extra[:5])}" if extra else "test has the train feature columns"))
    leak = bool(target and target in te.columns)
    checks.append(_check("test_target", FAIL if leak else PASS,
                         f"the test file holds the target '{target}'" if leak else "the test file does not hold the target"))
    key = next((c for c in tr.columns if str(c).lower() in ("id", "index", "row_id") or str(c).lower().endswith("_id")), None)
    if key is not None and key in te.columns:
        overlap = len(set(tr[key].dropna()) & set(te[key].dropna()))
        checks.append(_check("id_overlap", FAIL if overlap else PASS,
                             f"{overlap} id(s) of '{key}' are in both files" if overlap else f"ids of '{key}' do not overlap"))
    return {"train": train_rel, "test": test_rel, "checks": checks, "status": _worst(checks)}


def sweep_datasets(data_dir, spec=None, progress=None):
    """Sweep the CSV files under ``data_dir``. Returns the report (nothing is written)."""
    root = Path(data_dir)
    spec = spec or {}
    paths, skipped, truncated = discover(root)
    unknown = sorted(set(spec) - set(paths))
    if unknown:
        raise SweepError("the spec names file(s) that were not found: " + ", ".join(unknown))
    records = {}
    for rel in paths:
        records[rel] = inspect_table(root, rel, spec.get(rel))
        if progress:
            progress(records[rel])
    pairs = [check_pair(root, a, b, records, spec) for a, b in _pairs(paths)]
    totals = {PASS: 0, WARN: 0, FAIL: 0, SKIP: 0}
    for rec in list(records.values()) + pairs:
        totals[rec["status"]] += 1
    verdict = FAIL if totals[FAIL] else WARN if totals[WARN] else PASS
    if not records:
        verdict = SKIP
    modalities = sorted({r.get("modality") for r in records.values() if r.get("modality")})
    report = {"schema": SWEEP_SCHEMA, "phase": PHASE_17_5, "data_dir": "<data>", "datasets": [records[p] for p in paths],
              "pairs": pairs, "skipped_links": skipped, "truncated": truncated, "modalities": modalities,
              "totals": totals, "verdict": verdict,
              "note": "read only; only the Stage 3 schema profiler and target/task detection ran, on at most "
                      f"{MAX_ROWS} rows per file"}
    return report


def render_sweep(report):
    lines = [f"Dataset sweep: {report['verdict']}  ({len(report['datasets'])} CSV file(s); "
             f"PASS {report['totals'][PASS]}, WARN {report['totals'][WARN]}, FAIL {report['totals'][FAIL]})"]
    for rec in report["datasets"]:
        head = f"  {rec['status']:<4} {rec['path']}"
        if "rows" in rec:
            head += f"  [{rec.get('modality')}; {rec['rows']} rows x {rec['columns']}; {rec['delimiter']}]"
        lines.append(head)
        for c in rec["checks"]:
            if c["status"] != PASS:
                lines.append(f"         {c['status']:<4} {c['check']}: {c['detail']}")
        if rec.get("target", {}).get("column") and rec["target"].get("task"):
            lines.append(f"         target {rec['target']['column']} -> {rec['target']['task']}")
    for pair in report["pairs"]:
        lines.append(f"  {pair['status']:<4} pair {pair['train']} + {pair['test']}")
        for c in pair["checks"]:
            if c["status"] != PASS:
                lines.append(f"         {c['status']:<4} {c['check']}: {c['detail']}")
    if report["skipped_links"]:
        lines.append(f"  skipped (link leaves the folder): {', '.join(report['skipped_links'])}")
    if report["truncated"]:
        lines.append(f"  only the first {MAX_FILES} files were swept")
    return "\n".join(lines)


def write_sweep_report(report, path):
    """Write the report to a NEW JSON file. Refused if it holds an absolute path or a secret."""
    target = Path(path)
    if target.exists():
        raise SweepError(f"report file already exists (choose a new one): {target}")
    text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if fx.ABSOLUTE.search(text) or gd.SECRET.search(text):
        raise SweepError("the report would hold an absolute path or a secret; nothing was written")
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "x", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    return str(target)
