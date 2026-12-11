"""Deterministic splits and the leakage guard (Stage 13, Phase 13.2).

``make_split`` assigns every row of a manifest CSV to ``train`` /
``validation`` / ``test``; ``check_leakage`` tells whether any split
leaks into another. Standard library only; no network; nothing is
trained.

Policies (the result does not depend on the row order of the file):

* ``random``      rows are ordered by SHA-256(seed, id) and cut by ratio;
* ``stratified``  the same, inside every label, so each split has the
  label proportions of the whole;
* ``group``       all rows of a group go to one split (same patient,
  same video, same source file ...); groups are placed by SHA-256 order
  into the split that is furthest below its target size;
* ``time``        sorted by a time column: the oldest rows train, the
  newest test; rows with the same time stay together; no seed;
* ``manifest``    the split column that the file already has is taken
  over (and checked).

Leakage checks (PASS / WARN / FAIL):

* ``splits_present``   train and validation exist (test only if asked);
* ``id_overlap``       the same id in two splits is a FAIL;
* ``group_overlap``    a group in two splits is a FAIL;
* ``duplicate_content``  identical content (a text / hash column, or
  the SHA-256 of the files) in two splits is a FAIL;
* ``time_order``       with a time column, later rows in an earlier
  split are a FAIL;
* ``label_coverage``   a label that never appears in train is a FAIL for
  validation / test; very small classes are a WARN;
* ``label_drift``      label proportions that differ a lot between
  splits are a WARN.

``write_split`` writes ``split_manifest.csv`` (the original columns plus
the split column, LF), ``split_report.json`` and refuses to write
anything if a leakage check fails.
"""

import csv
import hashlib
import io
import json
from datetime import datetime, timezone
from pathlib import Path

PHASE_13_2 = "13.2"
REPORT_SCHEMA = "aica-split-report/1"
MANIFEST_FILE = "split_manifest.csv"
REPORT_FILE = "split_report.json"
SPLITS = ("train", "validation", "test")
POLICIES = ("random", "stratified", "group", "time", "manifest")
ALIASES = {"train": "train", "training": "train", "val": "validation", "valid": "validation",
           "validation": "validation", "dev": "validation", "test": "test", "testing": "test"}
DEFAULT_RATIOS = (0.8, 0.1, 0.1)
MAX_ROWS = 2_000_000
PASS, WARN, FAIL = "PASS", "WARN", "FAIL"
DRIFT_LIMIT = 0.10
SMALL_CLASS = 5


class SplitError(ValueError):
    """The manifest or the split request is invalid."""


def _now():
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _check(name, status, detail):
    return {"check": name, "status": status, "detail": detail}


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_manifest(path, id_column=None):
    """Read a CSV manifest. Returns ``(columns, rows)`` where every row has ``_id`` (its id) and the CSV values."""
    path = Path(path)
    if not path.is_file():
        raise SplitError(f"manifest not found: {path}")
    with open(path, encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = list(reader.fieldnames or [])
        if not columns:
            raise SplitError("the manifest has no header row")
        if len(set(columns)) != len(columns):
            raise SplitError("the manifest has duplicate column names")
        if id_column is not None and id_column not in columns:
            raise SplitError(f"id column {id_column!r} not in the manifest columns: {', '.join(columns)}")
        rows = []
        for number, row in enumerate(reader, start=1):
            if len(rows) >= MAX_ROWS:
                raise SplitError(f"more than {MAX_ROWS} rows")
            if None in row or any(v is None for v in row.values()):
                raise SplitError(f"row {number}: wrong number of fields")
            row["_id"] = str(row[id_column]) if id_column else str(number)
            rows.append(row)
    if not rows:
        raise SplitError("the manifest has no rows")
    return columns, rows


def _need(columns, **named):
    for label, column in named.items():
        if column is not None and column not in columns:
            raise SplitError(f"{label} {column!r} not in the manifest columns: {', '.join(columns)}")


def _order_key(seed, key):
    return (hashlib.sha256(f"{seed}\0{key}".encode("utf-8")).hexdigest(), key)


def _validate_ratios(ratios):
    if len(ratios) != 3 or any(not isinstance(r, (int, float)) or isinstance(r, bool) or r < 0 for r in ratios):
        raise SplitError("ratios must be three non-negative numbers: train, validation, test")
    if abs(sum(ratios) - 1.0) > 1e-6:
        raise SplitError(f"ratios must add up to 1 (they add up to {sum(ratios):g})")
    if ratios[0] <= 0 or ratios[1] <= 0:
        raise SplitError("train and validation ratios must be above 0")
    return tuple(float(r) for r in ratios)


def _counts(n, ratios):
    """Sizes for (train, validation, test) by largest remainder; a used split gets at least 1 when n allows."""
    raw = [n * r for r in ratios]
    sizes = [int(v) for v in raw]
    for index in sorted(range(3), key=lambda i: raw[i] - sizes[i], reverse=True)[:n - sum(sizes)]:
        sizes[index] += 1
    for index in (1, 2):
        if ratios[index] > 0 and sizes[index] == 0 and sizes[0] > 1:
            sizes[index], sizes[0] = 1, sizes[0] - 1
    return sizes


def _assign_ordered(keys, ratios):
    sizes = _counts(len(keys), ratios)
    result, start = {}, 0
    for name, size in zip(SPLITS, sizes):
        for key in keys[start:start + size]:
            result[key] = name
        start += size
    return result


def _parse_time(value):
    text = str(value).strip()
    try:
        return float(text)
    except ValueError:
        pass
    try:
        moment = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError as error:
        raise SplitError(f"cannot read the time value {text!r} (use numbers or ISO dates)") from error
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.timestamp()


def make_split(columns, rows, policy="random", seed=42, ratios=DEFAULT_RATIOS, label_column=None, group_column=None,
               time_column=None, split_column="split"):
    """Return ``{id: split}`` for every row."""
    if policy not in POLICIES:
        raise SplitError(f"policy must be one of {', '.join(POLICIES)}")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise SplitError("seed must be an integer")
    _need(columns, label_column=label_column, group_column=group_column, time_column=time_column)
    ids = [row["_id"] for row in rows]
    if len(set(ids)) != len(ids):
        raise SplitError("ids are not unique: give --id-column with a unique column")
    if policy == "manifest":
        if split_column not in columns:
            raise SplitError(f"the manifest has no {split_column!r} column")
        result = {}
        for row in rows:
            name = ALIASES.get(str(row[split_column]).strip().lower())
            if name is None:
                raise SplitError(f"unknown split name {row[split_column]!r} (use train / validation / test)")
            result[row["_id"]] = name
        return result
    if split_column in columns:
        raise SplitError(f"the manifest already has a {split_column!r} column: use policy manifest, or give "
                         "--split-column with a new name")
    ratios = _validate_ratios(ratios)
    if policy == "random":
        ordered = sorted(ids, key=lambda i: _order_key(seed, i))
        return _assign_ordered(ordered, ratios)
    if policy == "stratified":
        if label_column is None:
            raise SplitError("stratified needs --label-column")
        by_label = {}
        for row in rows:
            by_label.setdefault(row[label_column], []).append(row["_id"])
        result = {}
        for label in sorted(by_label):
            ordered = sorted(by_label[label], key=lambda i: _order_key(seed, i))
            result.update(_assign_ordered(ordered, ratios))
        return result
    if policy == "group":
        if group_column is None:
            raise SplitError("group needs --group-column")
        groups = {}
        for row in rows:
            groups.setdefault(row[group_column], []).append(row["_id"])
        targets = [r * len(rows) for r in ratios]
        filled = [0, 0, 0]
        result = {}
        for group in sorted(groups, key=lambda g: _order_key(seed, g)):
            candidates = [i for i in range(3) if targets[i] > 0]
            best = max(candidates, key=lambda i: ((targets[i] - filled[i]) / targets[i], -i))
            for member in groups[group]:
                result[member] = SPLITS[best]
            filled[best] += len(groups[group])
        return result
    if time_column is None:
        raise SplitError("time needs --time-column")
    stamped = sorted(((_parse_time(row[time_column]), row["_id"]) for row in rows))
    sizes = _counts(len(stamped), ratios)
    cuts, position = [], 0
    for size in sizes[:2]:
        position = min(len(stamped), position + size)
        while 0 < position < len(stamped) and stamped[position][0] == stamped[position - 1][0]:
            position += 1                                            # equal times stay in one split
        cuts.append(position)
    result = {}
    for index, (_, row_id) in enumerate(stamped):
        result[row_id] = SPLITS[0] if index < cuts[0] else SPLITS[1] if index < cuts[1] else SPLITS[2]
    return result


def assignments_sha256(assignment):
    text = "".join(f"{key}\t{assignment[key]}\n" for key in sorted(assignment))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _normal(value):
    return " ".join(str(value).split()).lower()


def check_leakage(rows, assignment, label_column=None, group_column=None, time_column=None, content_column=None,
                  file_root=None, path_column=None, require_test=False):
    """Leakage checks of an assignment. Returns ``{ok, checks}``."""
    checks = []
    by_split = {name: [r for r in rows if assignment.get(r["_id"]) == name] for name in SPLITS}
    missing = [n for n in ("train", "validation") + (("test",) if require_test else ()) if not by_split[n]]
    checks.append(_check("splits_present", FAIL if missing else PASS,
                         ("empty split(s): " + ", ".join(missing)) if missing else
                         ", ".join(f"{n} {len(by_split[n])}" for n in SPLITS)))

    def overlap(name, key_of, label):
        seen, clash = {}, {}
        for split, items in by_split.items():
            for row in items:
                key = key_of(row)
                if key is None:
                    continue
                if key in seen and seen[key] != split:
                    clash.setdefault(key, {seen[key]}).add(split)
                seen.setdefault(key, split)
        if clash:
            sample = ", ".join(f"{k!r} ({'/'.join(sorted(v))})" for k, v in list(clash.items())[:3])
            checks.append(_check(name, FAIL, f"{len(clash)} {label} in more than one split, e.g. {sample}"))
        else:
            checks.append(_check(name, PASS, f"no {label} shared between splits"))

    overlap("id_overlap", lambda r: r["_id"], "id(s)")
    if group_column:
        overlap("group_overlap", lambda r: r[group_column], "group(s)")
    if content_column:
        overlap("duplicate_content", lambda r: _normal(r[content_column]) or None, "identical content value(s)")
    elif file_root and path_column:
        root = Path(file_root)
        missing_files = 0
        hashes = {}
        for row in rows:
            path = root / row[path_column]
            try:
                hashes[row["_id"]] = sha256_file(path)
            except OSError:
                missing_files += 1
        overlap("duplicate_content", lambda r: hashes.get(r["_id"]), "byte-identical file(s)")
        if missing_files:
            checks.append(_check("duplicate_files_missing", WARN, f"{missing_files} file(s) could not be read; they "
                                                                  "were not compared"))
    if time_column:
        spans = {}
        for name, items in by_split.items():
            if items:
                times = [_parse_time(r[time_column]) for r in items]
                spans[name] = (min(times), max(times))
        order = [n for n in SPLITS if n in spans]
        bad = [(a, b) for a, b in zip(order, order[1:]) if spans[a][1] > spans[b][0]]
        checks.append(_check("time_order", FAIL if bad else PASS,
                             ("later rows in an earlier split: " + ", ".join(f"{a} / {b}" for a, b in bad)) if bad
                             else "train < validation < test in time"))
    if label_column:
        counts = {n: {} for n in SPLITS}
        for name, items in by_split.items():
            for row in items:
                counts[name][row[label_column]] = counts[name].get(row[label_column], 0) + 1
        unseen = sorted({label for n in ("validation", "test") for label in counts[n] if label not in counts["train"]})
        small = sorted(label for n in ("validation", "test") for label, c in counts[n].items() if c < SMALL_CLASS)
        if unseen:
            checks.append(_check("label_coverage", FAIL, f"label(s) in validation / test but never in train: "
                                                         f"{', '.join(map(str, unseen[:5]))}"))
        elif small:
            checks.append(_check("label_coverage", WARN, f"class(es) with fewer than {SMALL_CLASS} rows in a "
                                                         f"validation / test split: {', '.join(map(str, small[:5]))}"))
        else:
            checks.append(_check("label_coverage", PASS, "every label is in train"))
        totals = {n: sum(counts[n].values()) for n in SPLITS}
        drift = 0.0
        labels = sorted({label for n in SPLITS for label in counts[n]})
        for label in labels:
            shares = [counts[n].get(label, 0) / totals[n] for n in SPLITS if totals[n]]
            drift = max(drift, max(shares) - min(shares)) if shares else drift
        checks.append(_check("label_drift", WARN if drift > DRIFT_LIMIT else PASS,
                             f"largest difference in a label's share between splits: {drift:.3f}"))
    return {"ok": not any(c["status"] == FAIL for c in checks), "checks": checks}


def label_counts(rows, assignment, label_column):
    counts = {n: {} for n in SPLITS}
    for row in rows:
        split = assignment[row["_id"]]
        counts[split][row[label_column]] = counts[split].get(row[label_column], 0) + 1
    return {n: dict(sorted(c.items())) for n, c in counts.items()}


def split_manifest_text(columns, rows, assignment, split_column="split"):
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    if split_column in columns:
        out_columns = list(columns)
        position = out_columns.index(split_column)
    else:
        out_columns = list(columns) + [split_column]
        position = len(out_columns) - 1
    writer.writerow(out_columns)
    for row in rows:
        values = [row[c] if c in row else "" for c in columns]
        if split_column in columns:
            values[position] = assignment[row["_id"]]
        else:
            values.append(assignment[row["_id"]])
        writer.writerow(values)
    return buffer.getvalue()


def write_split(manifest_path, output_dir, policy="random", seed=42, ratios=DEFAULT_RATIOS, id_column=None,
                label_column=None, group_column=None, time_column=None, content_column=None, split_column="split",
                file_root=None, path_column=None):
    """Split a manifest and write ``split_manifest.csv`` + ``split_report.json``. Nothing is written on a FAIL."""
    columns, rows = read_manifest(manifest_path, id_column)
    _need(columns, content_column=content_column, path_column=path_column)
    assignment = make_split(columns, rows, policy, seed, ratios, label_column, group_column, time_column,
                            split_column)
    leakage = check_leakage(rows, assignment, label_column, group_column, time_column, content_column, file_root,
                            path_column)
    if not leakage["ok"]:
        failed = [c for c in leakage["checks"] if c["status"] == FAIL]
        raise SplitError("the split leaks: " + "; ".join(f"{c['check']}: {c['detail']}" for c in failed))
    folder = Path(output_dir)
    if folder.exists() and (not folder.is_dir() or any(folder.iterdir())):
        raise SplitError(f"output folder must be new or empty: {folder}")
    folder.mkdir(parents=True, exist_ok=True)
    text = split_manifest_text(columns, rows, assignment, split_column)
    (folder / MANIFEST_FILE).write_bytes(text.encode("utf-8"))
    counts = {n: sum(1 for v in assignment.values() if v == n) for n in SPLITS}
    report = {"schema": REPORT_SCHEMA, "phase": PHASE_13_2, "created_at": _now(), "policy": policy, "seed": seed,
              "ratios": list(ratios) if policy != "manifest" else None,
              "source": {"path": str(manifest_path), "sha256": sha256_file(manifest_path), "rows": len(rows)},
              "columns": {"id": id_column, "label": label_column, "group": group_column, "time": time_column,
                          "content": content_column, "split": split_column},
              "counts": counts, "label_counts": label_counts(rows, assignment, label_column) if label_column else None,
              "groups": {n: len({r[group_column] for r in rows if assignment[r["_id"]] == n}) for n in SPLITS}
              if group_column else None,
              "assignments_sha256": assignments_sha256(assignment),
              "split_manifest": {"file": MANIFEST_FILE, "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()},
              "leakage": leakage}
    (folder / REPORT_FILE).write_bytes((json.dumps(report, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    return report
