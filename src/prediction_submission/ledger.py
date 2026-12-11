"""Submission ledger (Stage 14, Phase 14.5).

An append-only record of what was prepared, handed in and scored, kept
as one JSON line per event in a local file (``ledger.jsonl``). The tool
never uploads anything: *submitted* and *scored* are events that the
person reports, and the ledger says so (``source: "user_reported"``).

Events:

* ``prepared``: written from a submission folder (``submission_record.json``)
  whose validation (14.4) is current and ready. Records the submission
  SHA-256, the prediction, the run, the model and the validation score of
  the run. One ``prepared`` per submission file.
* ``submitted``: the person says they handed that file in (needs
  ``prepared``; once per file). A note is kept (the competition, the date).
* ``scored``: the person reports the public score of a submitted file
  (``public_score`` and its ``metric``). More than one is allowed (a score
  can be re-published). A public score is a number to look at, never an
  input of training or of the choice of weights.
* ``note``: free text about a file.

Tamper evidence: every line carries ``prev_sha`` (the ``entry_sha`` of the
line before) and ``entry_sha`` (SHA-256 of its own content). ``read_ledger``
reports an edited, removed, reordered or malformed line, and nothing is
appended to a ledger that does not verify. Standard library only.
"""

import hashlib
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path

from src.prediction_submission import contract as pc
from src.prediction_submission import mapping as pm
from src.prediction_submission import validation as pv

PHASE_14_5 = "14.5"
ENTRY_SCHEMA = "aica-ledger-entry/1"
LEDGER_FILE = "ledger.jsonl"
EVENTS = ("prepared", "submitted", "scored", "note")
GENESIS = "0" * 64
MAX_NOTE = 1000


class LedgerError(pc.PredictionError):
    """The ledger cannot be read or appended to."""


def _entry_sha(entry):
    body = {k: v for k, v in entry.items() if k != "entry_sha"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
                          .encode("utf-8")).hexdigest()


def read_ledger(path):
    """``(entries, problems)``. A missing file is an empty ledger. Problems mean the ledger cannot be trusted."""
    path = Path(path)
    if not path.is_file():
        return [], []
    entries, problems, previous = [], [], GENESIS
    for number, line in enumerate(path.read_bytes().decode("utf-8").split("\n"), start=1):
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
        except ValueError:
            problems.append(f"line {number} is not JSON")
            break
        if not isinstance(entry, dict) or entry.get("schema") != ENTRY_SCHEMA:
            problems.append(f"line {number} is not a ledger entry")
            break
        if entry.get("seq") != len(entries) + 1:
            problems.append(f"line {number}: sequence number {entry.get('seq')} (expected {len(entries) + 1}): "
                            "a line was removed or reordered")
        if entry.get("prev_sha") != previous:
            problems.append(f"line {number}: does not follow the line before it")
        if entry.get("entry_sha") != _entry_sha(entry):
            problems.append(f"line {number}: the entry was edited (SHA-256 differs)")
        previous = entry.get("entry_sha")
        entries.append(entry)
    return entries, problems


def verify_ledger(path):
    entries, problems = read_ledger(path)
    return {"ok": not problems, "entries": len(entries), "problems": problems}


def _append(path, fields, now=None):
    path = Path(path)
    entries, problems = read_ledger(path)
    if problems:
        raise LedgerError("the ledger does not verify, nothing was appended: " + "; ".join(problems[:3]))
    entry = {"schema": ENTRY_SCHEMA, "phase": PHASE_14_5, "seq": len(entries) + 1,
             "at": (now or datetime.now(timezone.utc)).replace(microsecond=0).isoformat(), **fields,
             "prev_sha": entries[-1]["entry_sha"] if entries else GENESIS}
    entry["entry_sha"] = _entry_sha(entry)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "ab") as handle:
        handle.write((json.dumps(entry, ensure_ascii=False) + "\n").encode("utf-8"))
        handle.flush()
        os.fsync(handle.fileno())
    return entry


def _find(entries, sha):
    return [e for e in entries if e.get("submission_sha256") == sha]


def record_prepared(ledger, submission_dir, base_dir=None, now=None):
    """Record a validated submission as ``prepared``."""
    submission_dir = Path(submission_dir)
    ok, reason = pv.validation_is_current(submission_dir)
    if not ok:
        raise LedgerError(f"not recorded: {reason}")
    record = pm._read_json(submission_dir / pm.RECORD_FILE)
    problems = pm.check_submission_record(submission_dir)
    if problems:
        raise LedgerError("not recorded: " + problems[0])
    entries, _ = read_ledger(ledger)
    if any(e["event"] == "prepared" for e in _find(entries, record["submission_sha256"])):
        raise LedgerError("this submission file is already in the ledger")
    folder = submission_dir.parent.parent
    meta = pc._read_json(folder / pc.METADATA_FILE) or {}
    report = pm._read_json(submission_dir / pv.VALIDATION_FILE) or {}
    return _append(ledger, {
        "event": "prepared", "name": record.get("name"), "file": record.get("file"),
        "submission_sha256": record["submission_sha256"], "predict_id": record.get("predict_id"),
        "predict_folder": str(folder), "source_run_id": record.get("source_run_id"), "model_id": record.get("model_id"),
        "task_type": record.get("task_type"), "rows": record.get("rows"),
        "validation_status": report.get("status"), "validation_primary": meta.get("validation_primary"),
        "blend": meta.get("blend", {}).get("method") if isinstance(meta.get("blend"), dict) else None,
        "source": "tool"}, now)


def record_event(ledger, submission_sha256, event, note=None, public_score=None, metric=None, now=None):
    """Record what the person reports: ``submitted``, ``scored`` or ``note``."""
    if event not in ("submitted", "scored", "note"):
        raise LedgerError("a person can report submitted, scored or note (prepared is written from a submission)")
    if note is not None and (not isinstance(note, str) or len(note) > MAX_NOTE):
        raise LedgerError(f"the note must be text of at most {MAX_NOTE} characters")
    entries, problems = read_ledger(ledger)
    if problems:
        raise LedgerError("the ledger does not verify, nothing was appended: " + "; ".join(problems[:3]))
    found = _find(entries, submission_sha256)
    prepared = [e for e in found if e["event"] == "prepared"]
    if not prepared:
        raise LedgerError("this submission file was never prepared in this ledger (ledger-add first)")
    if event == "submitted" and any(e["event"] == "submitted" for e in found):
        raise LedgerError("this submission file is already recorded as submitted")
    if event == "scored":
        if not any(e["event"] == "submitted" for e in found):
            raise LedgerError("a score belongs to a submitted file: record 'submitted' first")
        if isinstance(public_score, bool) or not isinstance(public_score, (int, float)) \
                or not math.isfinite(public_score):
            raise LedgerError("a scored event needs a finite public_score")
    elif public_score is not None:
        raise LedgerError("public_score belongs to a scored event")
    base = prepared[0]
    return _append(ledger, {
        "event": event, "name": base.get("name"), "file": base.get("file"), "submission_sha256": submission_sha256,
        "predict_id": base.get("predict_id"), "model_id": base.get("model_id"), "note": note,
        "public_score": float(public_score) if public_score is not None else None,
        "metric": metric if event == "scored" else None, "source": "user_reported" if event != "note" else "user"},
        now)


def ledger_summary(path):
    """One row per submission file: latest event, validation score, public scores. Reads only."""
    entries, problems = read_ledger(path)
    rows = {}
    for entry in entries:
        row = rows.setdefault(entry["submission_sha256"], {
            "name": entry.get("name"), "file": entry.get("file"), "submission_sha256": entry["submission_sha256"],
            "model_id": entry.get("model_id"), "state": None, "validation_primary": None, "public_scores": [],
            "notes": 0, "blend": None})
        if entry["event"] == "prepared":
            row["state"] = "prepared"
            row["validation_primary"] = entry.get("validation_primary")
            row["blend"] = entry.get("blend")
        elif entry["event"] == "submitted":
            row["state"] = "submitted"
        elif entry["event"] == "scored":
            row["state"] = "scored"
            row["public_scores"].append({"score": entry["public_score"], "metric": entry.get("metric"),
                                         "at": entry["at"]})
        else:
            row["notes"] += 1
    return {"ok": not problems, "problems": problems, "entries": len(entries), "submissions": list(rows.values())}
