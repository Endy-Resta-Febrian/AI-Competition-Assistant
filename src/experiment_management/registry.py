"""Experiment registry (Stage 15, Phase 15.1).

One local, append-only index of what was done: Stage 13 runs, Stage 14
predictions and Stage 14 submissions, with their hashes, the environment
they were made in, tags and notes. It only *reads* the folders it indexes;
nothing is trained, predicted, uploaded or changed there.

Layout of a registry folder::

    registry.jsonl                  one JSON line per event, hash-chained
    environments/<sha256>.json      the environment record, once per distinct environment

Events (``aica-registry-entry/1``): ``registered`` (an item is indexed
for the first time), ``updated`` (the item's state changed since: a run
finished, a submission was validated), ``tagged``, ``noted``. Every
entry has ``seq``, ``prev_sha`` and ``entry_sha``; an edited, removed or
reordered line is reported and nothing is appended to a registry that does
not verify (same design as the submission ledger).

An item id is stable: ``run-<12 hex>``, ``prediction-<12 hex>`` or
``submission-<12 hex>``, derived from the hashes that identify it, not from
its path, so moving a folder does not create a new item. ``state_sha``
fingerprints what the item looks like now; ``scan`` lists items that are
new or whose state changed. Standard library only (the hardware part of the
environment uses the Stage 10 detector, locally).
"""

import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

from src.experiment_management import environment as env_mod
from src.prediction_submission import contract as pc
from src.prediction_submission import mapping as pm
from src.prediction_submission import validation as pv
from src.shared_training import contract as rc

PHASE_15_1 = "15.1"
ENTRY_SCHEMA = "aica-registry-entry/1"
REGISTRY_FILE = "registry.jsonl"
ENV_DIR = "environments"
GENESIS = "0" * 64
KINDS = ("run", "prediction", "submission")
TAG_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,39}$")
MAX_TAGS = 20
MAX_NOTE = 2000
SKIP_DIRS = ("__pycache__", ".git", "checkpoints", "submissions")


class RegistryError(ValueError):
    """The registry cannot be read, appended to, or the item cannot be registered."""


def _canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
                          .encode("utf-8")).hexdigest()


def _entry_sha(entry):
    return _canonical({k: v for k, v in entry.items() if k != "entry_sha"})


def _read_json(path):
    try:
        return json.loads(Path(path).read_bytes().decode("utf-8-sig"))
    except (OSError, ValueError):
        return None


def read_registry(root):
    """``(entries, problems)``. A missing registry is empty. Problems mean it cannot be trusted."""
    path = Path(root) / REGISTRY_FILE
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
            problems.append(f"line {number} is not a registry entry")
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


def verify_registry(root):
    entries, problems = read_registry(root)
    return {"ok": not problems, "entries": len(entries), "problems": problems}


def _append(root, fields, now=None):
    root = Path(root)
    entries, problems = read_registry(root)
    if problems:
        raise RegistryError("the registry does not verify, nothing was appended: " + "; ".join(problems[:3]))
    entry = {"schema": ENTRY_SCHEMA, "phase": PHASE_15_1, "seq": len(entries) + 1,
             "at": (now or datetime.now(timezone.utc)).replace(microsecond=0).isoformat(), **fields,
             "prev_sha": entries[-1]["entry_sha"] if entries else GENESIS}
    entry["entry_sha"] = _entry_sha(entry)
    root.mkdir(parents=True, exist_ok=True)
    with open(root / REGISTRY_FILE, "ab") as handle:
        handle.write((json.dumps(entry, ensure_ascii=False) + "\n").encode("utf-8"))
        handle.flush()
        os.fsync(handle.fileno())
    return entry


def store_environment(root, env):
    """Keep an environment record once (content-addressed). Returns its hash."""
    sha = env_mod.environment_sha(env)
    target = Path(root) / ENV_DIR / f"{sha}.json"
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(str(target) + ".tmp")
        tmp.write_bytes((json.dumps(env, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
        os.replace(tmp, target)
    return sha


def read_environment(root, sha):
    data = _read_json(Path(root) / ENV_DIR / f"{sha}.json")
    if not data or env_mod.environment_sha(data) != sha:
        return None
    return data


def _relative(path, base_dir):
    path = Path(path)
    try:
        return path.resolve().relative_to(Path(base_dir).resolve()).as_posix()
    except (ValueError, OSError):
        return str(path)


# ---------------------------------------------------------------------------
# what an item looks like
# ---------------------------------------------------------------------------

def describe_run(folder):
    """Facts and identity of a Stage 13 run folder. Raises ``RegistryError`` when it breaks the run contract."""
    folder = Path(folder)
    problems = rc.check_run_folder(folder)
    if problems:
        raise RegistryError(f"{folder}: not a valid run folder: {problems[0]}")
    meta = rc.read_metadata(folder)
    state = _read_json(folder / "train_state.json") or {}
    summary_sha = ((meta.get("evaluations") or {}).get("validation") or {}).get("summary_sha256")
    summary = _read_json(folder / "validation_summary.json") or {}
    checkpoint = state.get("checkpoint") or {}
    facts = {"run_id": meta.get("run_id"), "run_name": meta.get("run_name"), "status": meta.get("status"),
             "modality": meta.get("modality"), "task_type": meta.get("task_type"), "dataset": meta.get("dataset"),
             "model_id": meta.get("model_id"), "pretrained": meta.get("pretrained"), "seed": meta.get("seed"),
             "spec_sha256": meta.get("spec_sha256"), "manifest_sha256": meta.get("manifest_sha256"),
             "primary_metric": meta.get("primary_metric"), "validation_primary": summary.get("primary"),
             "validation_summary_sha256": summary_sha, "checkpoint_sha256": checkpoint.get("sha256"),
             "epochs_done": state.get("epochs_done"), "test_split_used": bool(meta.get("test_split_used"))}
    identity = f"{meta.get('run_id')}:{meta.get('spec_sha256')}"
    return "run", identity, facts


def describe_prediction(folder):
    folder = Path(folder)
    problems = pc.check_prediction_folder(folder)
    if problems:
        raise RegistryError(f"{folder}: not a valid prediction folder: {problems[0]}")
    meta = pc.read_metadata(folder)
    recorded = meta.get("predictions") or {}
    facts = {"predict_id": meta.get("predict_id"), "predict_name": meta.get("predict_name"),
             "status": meta.get("status"), "modality": meta.get("modality"), "task_type": meta.get("task_type"),
             "dataset": meta.get("dataset"), "model_id": meta.get("model_id"),
             "source_run_id": meta.get("source_run_id"), "source_spec_sha256": meta.get("source_spec_sha256"),
             "spec_sha256": meta.get("spec_sha256"), "test_manifest_sha256": meta.get("test_manifest_sha256"),
             "test_rows": meta.get("test_rows"), "predictions_sha256": recorded.get("sha256"),
             "blend": (meta.get("blend") or {}).get("method") if isinstance(meta.get("blend"), dict) else None,
             "validation_primary": meta.get("validation_primary")}
    return "prediction", f"{meta.get('predict_id')}:{meta.get('spec_sha256')}", facts


def describe_submission(directory):
    directory = Path(directory)
    record = _read_json(directory / pm.RECORD_FILE)
    if not record or record.get("schema") != pm.RECORD_SCHEMA:
        raise RegistryError(f"{directory}: no submission record (map-build first)")
    problems = pm.check_submission_record(directory)
    if problems:
        raise RegistryError(f"{directory}: {problems[0]}")
    ok, reason = pv.validation_is_current(directory)
    report = _read_json(directory / pv.VALIDATION_FILE) or {}
    facts = {"name": record.get("name"), "submission_sha256": record.get("submission_sha256"),
             "predict_id": record.get("predict_id"), "source_run_id": record.get("source_run_id"),
             "model_id": record.get("model_id"), "task_type": record.get("task_type"), "rows": record.get("rows"),
             "predictions_sha256": record.get("predictions_sha256"), "sample_sha256": record.get("sample_sha256"),
             "mapping_sha256": record.get("mapping_sha256"),
             "validation": ("READY" if ok else "NOT_READY" if report else "NOT_VALIDATED"),
             "validation_status": report.get("status")}
    return "submission", str(record.get("submission_sha256")), facts


DESCRIBE = {"run": describe_run, "prediction": describe_prediction, "submission": describe_submission}


def item_id(kind, identity):
    return f"{kind}-{hashlib.sha256(identity.encode('utf-8')).hexdigest()[:12]}"


def state_sha(facts):
    return _canonical(facts)


# ---------------------------------------------------------------------------
# folding the log
# ---------------------------------------------------------------------------

def current_items(entries):
    """``{item_id: item}`` folded from the entries: latest facts, tags, notes, history."""
    items = {}
    for entry in entries:
        if entry["event"] in ("registered", "updated"):
            item = items.setdefault(entry["item"], {"item": entry["item"], "kind": entry["kind"], "tags": [],
                                                   "notes": [], "history": []})
            item.update({"path": entry["path"], "facts": entry["facts"], "state_sha": entry["state_sha"],
                         "environment_sha": entry["environment_sha"], "updated_seq": entry["seq"]})
            item["history"].append({"seq": entry["seq"], "event": entry["event"], "at": entry["at"],
                                    "state_sha": entry["state_sha"]})
            item.setdefault("registered_at", entry["at"])
        elif entry["event"] == "tagged" and entry["item"] in items:
            tags = set(items[entry["item"]]["tags"])
            tags |= set(entry.get("add") or [])
            tags -= set(entry.get("remove") or [])
            items[entry["item"]]["tags"] = sorted(tags)
        elif entry["event"] == "noted" and entry["item"] in items:
            items[entry["item"]]["notes"].append({"seq": entry["seq"], "at": entry["at"], "text": entry["text"]})
    return items


def list_items(root, kind=None, tag=None, status=None):
    entries, problems = read_registry(root)
    items = [i for i in current_items(entries).values()
             if (kind is None or i["kind"] == kind) and (tag is None or tag in i["tags"])
             and (status is None or i["facts"].get("status") == status)]
    return sorted(items, key=lambda i: i["updated_seq"]), problems


def get_item(root, item):
    entries, problems = read_registry(root)
    found = current_items(entries).get(item)
    if found is None:
        raise RegistryError(f"no item {item!r} in the registry")
    return found


# ---------------------------------------------------------------------------
# registering
# ---------------------------------------------------------------------------

def register(root, kind, folder, base_dir=None, env=None, now=None, capture=True):
    """Index one run, prediction or submission folder. Returns the entry, or ``None`` when nothing changed."""
    if kind not in DESCRIBE:
        raise RegistryError(f"kind must be one of {', '.join(KINDS)}")
    base_dir = base_dir or Path.cwd()
    _, identity, facts = DESCRIBE[kind](folder)
    identifier = item_id(kind, identity)
    sha = state_sha(facts)
    entries, problems = read_registry(root)
    if problems:
        raise RegistryError("the registry does not verify, nothing was appended: " + "; ".join(problems[:3]))
    known = current_items(entries).get(identifier)
    if known and known["state_sha"] == sha:
        return None
    if env is None and capture:
        env = env_mod.capture_environment(base_dir, now=now)
    environment_sha = store_environment(root, env) if env else (known or {}).get("environment_sha")
    return _append(root, {"event": "updated" if known else "registered", "item": identifier, "kind": kind,
                          "path": _relative(folder, base_dir), "facts": facts, "state_sha": sha,
                          "environment_sha": environment_sha}, now)


def tag_item(root, item, add=(), remove=(), now=None):
    add, remove = [str(t).strip().lower() for t in add], [str(t).strip().lower() for t in remove]
    for tag in add + remove:
        if not TAG_RE.match(tag):
            raise RegistryError(f"tag {tag!r}: use 1 to 40 characters from a-z, 0-9, dot, underscore, hyphen")
    if not add and not remove:
        raise RegistryError("give a tag to add or to remove")
    found = get_item(root, item)
    if len(set(found["tags"]) | set(add)) - len(set(remove)) > MAX_TAGS:
        raise RegistryError(f"an item can have at most {MAX_TAGS} tags")
    return _append(root, {"event": "tagged", "item": item, "add": add, "remove": remove}, now)


def note_item(root, item, text, now=None):
    if not isinstance(text, str) or not text.strip() or len(text) > MAX_NOTE:
        raise RegistryError(f"a note is text of 1 to {MAX_NOTE} characters")
    get_item(root, item)
    return _append(root, {"event": "noted", "item": item, "text": text.strip()}, now)


def _candidates(runs_root=None, predictions_root=None):
    found = []
    if runs_root:
        for p in sorted(Path(runs_root).rglob(rc.METADATA_FILE)):
            if not any(part in SKIP_DIRS for part in p.parts):
                found.append(("run", p.parent))
    if predictions_root:
        for p in sorted(Path(predictions_root).rglob(pc.METADATA_FILE)):
            if not any(part in SKIP_DIRS for part in p.parts):
                found.append(("prediction", p.parent))
        for p in sorted(Path(predictions_root).rglob(pm.RECORD_FILE)):
            found.append(("submission", p.parent))
    return found


def scan(root, runs_root=None, predictions_root=None, base_dir=None):
    """What is new or changed since the registry last saw it. Reads only; writes nothing."""
    entries, problems = read_registry(root)
    known = current_items(entries)
    result = {"new": [], "changed": [], "unchanged": 0, "invalid": [], "missing": [], "registry_problems": problems}
    seen = set()
    for kind, folder in _candidates(runs_root, predictions_root):
        try:
            _, identity, facts = DESCRIBE[kind](folder)
        except RegistryError as error:
            result["invalid"].append({"kind": kind, "path": str(folder), "problem": str(error)})
            continue
        identifier = item_id(kind, identity)
        seen.add(identifier)
        row = {"item": identifier, "kind": kind, "path": str(folder), "status": facts.get("status")}
        if identifier not in known:
            result["new"].append(row)
        elif known[identifier]["state_sha"] != state_sha(facts):
            result["changed"].append(row)
        else:
            result["unchanged"] += 1
    roots = [Path(r).resolve() for r in (runs_root, predictions_root) if r]
    for identifier, item in known.items():
        if identifier in seen:
            continue
        path = Path(item["path"])
        if not path.is_absolute():
            path = Path(base_dir or Path.cwd()) / path
        if any(r in path.resolve().parents or r == path.resolve() for r in roots) and not path.exists():
            result["missing"].append({"item": identifier, "kind": item["kind"], "path": item["path"]})
    return result


def sync(root, runs_root=None, predictions_root=None, base_dir=None, now=None):
    """Register everything ``scan`` finds new or changed (one environment capture for the whole pass)."""
    found = scan(root, runs_root, predictions_root, base_dir)
    if found["registry_problems"]:
        raise RegistryError("the registry does not verify: " + "; ".join(found["registry_problems"][:3]))
    env = env_mod.capture_environment(base_dir or Path.cwd(), now=now)
    registered = []
    for row in found["new"] + found["changed"]:
        entry = register(root, row["kind"], row["path"], base_dir, env=env, now=now)
        if entry:
            registered.append({"item": entry["item"], "event": entry["event"], "kind": entry["kind"]})
    return {"registered": registered, "invalid": found["invalid"], "missing": found["missing"],
            "unchanged": found["unchanged"]}
