"""Notebooks from experiment records (Stage 15, Phase 15.3).

A notebook is built from a Stage 13 run, a Stage 14 prediction or a Stage 14
submission folder and its reproducibility manifest. It is only WRITTEN: this
module never executes a notebook, never imports a notebook kernel and never
starts a process. The cells it writes are read-only: they open files, hash
them, print and plot them; they write nothing and never read test labels
(prediction and submission notebooks open only prediction files).

Paths inside a notebook are relative to the notebook's own folder, so the
file contains no absolute path and no user name. The notebook is written to
a new file only; an existing file is never overwritten.
"""

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from src.experiment_management import registry as reg
from src.experiment_management import reproducibility as rp

NOTEBOOK_PHASE = "15.3"
NOTEBOOK_FORMAT = 4
NOTEBOOK_MINOR = 5
AICA_KEY = "aica_notebook"
AICA_SCHEMA = "aica-notebook/1"


class NotebookError(rp.ReproError):
    """The notebook cannot be built, written or read."""


def _lines(text):
    parts = text.strip("\n").split("\n")
    return [p + "\n" for p in parts[:-1]] + [parts[-1]]


def _cell(kind, text, index, tag):
    cell_id = hashlib.sha256(f"{index}:{tag}:{text}".encode("utf-8")).hexdigest()[:12]
    cell = {"cell_type": kind, "id": cell_id, "metadata": {"aica": tag}, "source": _lines(text)}
    if kind == "code":
        cell["execution_count"] = None
        cell["outputs"] = []
    return cell


def _lit(value):
    return json.dumps(value, ensure_ascii=True)


def _relative(target, notebook_dir):
    try:
        text = os.path.relpath(os.path.abspath(str(target)), os.path.abspath(str(notebook_dir)))
    except ValueError as error:                                    # another drive on Windows
        raise NotebookError(f"cannot make {target} relative to the notebook folder (another drive?)") from error
    return text.replace("\\", "/")


def _title_cell(kind, manifest, rel_folder):
    ident = manifest["identity"]
    name = ident.get("run_name") or ident.get("predict_name") or ident.get("name") or "-"
    text = (f"# {kind.capitalize()} notebook: {name}\n\n"
            f"- registry item: `{manifest['item']}`\n"
            f"- manifest environment hash: `{manifest['environment_sha'][:16]}`\n"
            f"- folder (relative to this notebook): `{rel_folder}`\n\n"
            "This notebook was **generated, not executed**, by the AI Competition Assistant (Stage 15). "
            "Every cell only reads files and prints; none writes a file. Run the cells yourself, top to "
            "bottom. If a file changed since the notebook was made, the check cell says so.")
    return text


SETUP = '''import hashlib
import json
import sys
from pathlib import Path

HERE = Path.cwd()          # start Jupyter in the folder of this notebook
FOLDER = (HERE / {folder}).resolve()


def read_json(path):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


print("folder exists:", FOLDER.is_dir())'''

CHECK = '''# The files this record was made from, with the SHA-256 recorded when the notebook was written.
RECORDED = {files}
for role, (rel, expected) in RECORDED.items():
    path = (HERE / rel).resolve()
    if expected is None:
        status = "NOT_RECORDED"
    elif not path.is_file():
        status = "MISSING"
    else:
        status = "OK" if file_sha256(path) == expected else "CHANGED"
    print(f"{{status:<13}} {{role:<26}} {{rel}}")'''

ENVIRONMENT = '''# The environment the record was made in, compared with this one (only versions are read).
from importlib import metadata

RECORDED_ENV = {env}
print("python recorded", RECORDED_ENV["python"], "now", sys.version.split()[0])
for package, version in RECORDED_ENV["packages"].items():
    try:
        now = metadata.version(package)
    except metadata.PackageNotFoundError:
        now = None
    print(f"{{'same' if now == version else 'DIFFERENT':<10}} {{package:<24}} recorded {{version}} now {{now}}")
print("git commit recorded:", RECORDED_ENV["git_commit"])'''

PANDAS = '''try:
    import pandas as pd
except ImportError:
    pd = None
    print("pandas is not installed: tables are skipped")'''

RUN_CELLS = [
    ("run_metadata", '''meta = read_json(FOLDER / "run_metadata.json")
print({{key: meta.get(key) for key in ("run_name", "status", "task_type", "modality", "test_split_used")}})
state = read_json(FOLDER / "train_state.json")
print("train state:", state and {{k: state[k] for k in state if k in ("status", "epochs_done", "best_epoch")}})'''),
    ("validation_summary", '''summary = read_json(FOLDER / "validation_summary.json")
print(json.dumps(summary, indent=2)[:4000] if summary else "no validation summary yet")'''),
    ("validation_predictions", '''if pd is not None and (FOLDER / "predictions_validation.csv").is_file():
    frame = pd.read_csv(FOLDER / "predictions_validation.csv")
    print(frame.shape)
    print(frame.head(10))'''),
]

PREDICTION_CELLS = [
    ("prediction_metadata", '''meta = read_json(FOLDER / "predict_metadata.json")
print({{key: meta.get(key) for key in ("predict_name", "status", "task_type", "labels")}})
print("determinism:", read_json(FOLDER / "determinism_check.json"))'''),
    ("prediction_table", '''if pd is not None and (FOLDER / "test_predictions.csv").is_file():
    frame = pd.read_csv(FOLDER / "test_predictions.csv")    # ids, predictions and probabilities only
    print(frame.shape)
    print(frame["y_pred"].value_counts().head(20))
    print(frame.head(10))
else:
    print("no test_predictions.csv yet, or pandas missing")'''),
    ("prediction_probabilities", '''if pd is not None and (FOLDER / "test_predictions.csv").is_file():
    prob = [c for c in frame.columns if c.startswith("prob_")]
    if prob:
        print(frame[prob].describe().T)
        print("rows whose highest probability is below 0.6:", int((frame[prob].max(axis=1) < 0.6).sum()))'''),
]

SUBMISSION_CELLS = [
    ("submission_record", '''record = read_json(FOLDER / "submission_record.json")
print({{key: record.get(key) for key in ("name", "file", "task_type", "submission_sha256")}} if record else "no record")
print("validation:", (read_json(FOLDER / "submission_validation.json") or {{}}).get("status"))'''),
    ("submission_table", '''if pd is not None and record and (FOLDER / record["file"]).is_file():
    frame = pd.read_csv(FOLDER / record["file"])
    print(frame.shape)
    print(frame.head(10))
else:
    print("no submission file, or pandas missing")'''),
]

KIND_CELLS = {"run": RUN_CELLS, "prediction": PREDICTION_CELLS, "submission": SUBMISSION_CELLS}


def build_notebook(kind, folder, output, base_dir=None, models_dir=None, env=None, now=None, manifest=None):
    """The notebook dict for a folder. Writes nothing. ``output`` decides the relative paths."""
    if kind not in rp.BUILDERS:
        raise NotebookError(f"kind must be one of {', '.join(reg.KINDS)}")
    base_dir = Path(base_dir or Path.cwd())
    manifest = manifest or rp.build_manifest(kind, folder, base_dir, models_dir, env, now)
    notebook_dir = Path(output).parent
    rel_folder = _relative(folder, notebook_dir)
    files = {}
    for item in manifest["files"]:
        rel = _relative(rp._resolve(item["path"], base_dir), notebook_dir)
        key = item["role"]
        while key in files:
            key += "_2"
        files[key] = [rel, None if item.get("missing") else item.get("sha256")]
    environment = manifest["environment"]
    recorded_env = {"python": environment.get("python"),
                    "packages": {k: v for k, v in sorted((environment.get("packages") or {}).items()) if v},
                    "git_commit": (environment.get("git") or {}).get("commit")}
    gaps = manifest.get("gaps", [])
    gap_text = "## Known gaps\n\n" + ("\n".join(f"- **{g['severity']}** {g['gap']}: {g['detail']}" for g in gaps)
                                     if gaps else "None recorded.")
    texts = [("md", "title", _title_cell(kind, manifest, rel_folder)),
             ("code", "setup", SETUP.format(folder=_lit(rel_folder))),
             ("md", "files_title", "## Are the files still the ones this record was made from?"),
             ("code", "check_files", CHECK.format(files=json.dumps(files, indent=4, sort_keys=True))),
             ("md", "environment_title", "## Environment"),
             ("code", "environment", ENVIRONMENT.format(env=json.dumps(recorded_env, indent=4, sort_keys=True))),
             ("md", "gaps", gap_text),
             ("md", "content_title", f"## The {kind}"),
             ("code", "pandas", PANDAS)]
    for tag, code in KIND_CELLS[kind]:
        texts.append(("code", tag, code.replace("{{", "{").replace("}}", "}")))
    cells = [_cell("markdown" if k == "md" else "code", text, i, tag) for i, (k, tag, text) in enumerate(texts)]
    stamp = (now or datetime.now(timezone.utc)).replace(microsecond=0).isoformat()
    return {"nbformat": NOTEBOOK_FORMAT, "nbformat_minor": NOTEBOOK_MINOR,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"},
                         AICA_KEY: {"schema": AICA_SCHEMA, "phase": NOTEBOOK_PHASE, "kind": kind, "item": manifest["item"],
                                    "manifest_environment_sha": manifest["environment_sha"], "created_at": stamp,
                                    "executed": False}},
            "cells": cells}


def write_notebook(notebook, path):
    """Write a notebook to a NEW file (ASCII JSON, LF). Returns its SHA-256."""
    path = Path(path)
    if path.exists():
        raise NotebookError(f"notebook file exists: {path}")
    text = json.dumps(notebook, indent=1, ensure_ascii=True) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp")
    tmp.write_bytes(text.encode("ascii"))
    os.replace(tmp, path)
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def read_notebook(path):
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise NotebookError(f"{path}: cannot read notebook: {error}") from error
    if not isinstance(data, dict) or not isinstance(data.get("cells"), list):
        raise NotebookError(f"{path} is not a notebook")
    return data


def generate_notebook(kind, folder, output, base_dir=None, models_dir=None, env=None, now=None):
    """Build and write a notebook. Returns ``{path, sha256, cells, item, gaps}``. Nothing is executed."""
    path = Path(output)
    if path.exists():
        raise NotebookError(f"notebook file exists: {path}")
    if kind not in rp.BUILDERS:
        raise NotebookError(f"kind must be one of {', '.join(reg.KINDS)}")
    manifest = rp.build_manifest(kind, folder, base_dir, models_dir, env, now)
    notebook = build_notebook(kind, folder, path, base_dir, models_dir, env, now, manifest=manifest)
    from src.experiment_management import notebook_guard                # a notebook that fails the guard is not written
    guard = notebook_guard.check_notebook_dict(notebook, path.stem)
    if guard["verdict"] == notebook_guard.VERDICT_FAIL:
        first = [f for f in guard["findings"] if f["severity"] == notebook_guard.FAIL][0]
        raise NotebookError(f"the notebook fails the guard and was not written: {first['check']}: {first['detail']}")
    sha = write_notebook(notebook, path)
    return {"path": str(path), "sha256": sha, "cells": len(notebook["cells"]), "item": manifest["item"],
            "gaps": [dict(g) for g in manifest["gaps"]], "guard": guard["verdict"]}
