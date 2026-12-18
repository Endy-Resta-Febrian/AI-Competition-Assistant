"""Competition notebook and submission bundle (Phase 19.4).

``write_bundle`` copies a trained run (model, encoders, metadata) next to a
generated notebook that:

* explains the task, the tables and how they are joined;
* contains the full code of ``pipeline_core`` (table merging, feature
  building, encoders, training, inference) in one cell;
* by default only runs inference with the saved model (``RETRAIN = False``),
  so the organisers can reproduce the predictions without training again;
* with ``RETRAIN = True`` trains again with the same code.

The notebook has no language model in it. Run it (or use ``--execute``) so
the saved notebook also holds its outputs.
"""

import json
import shutil
from pathlib import Path

from src.task_intelligence import pipeline_core as core

DEPENDENCIES = ("numpy", "pandas", "scikit-learn", "lightgbm", "joblib", "catboost")


def _lines(text):
    text = text.rstrip("\n")
    parts = text.split("\n")
    return [p + "\n" for p in parts[:-1]] + [parts[-1]]


def _md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": _lines(text)}


def _code(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": _lines(text)}


def _versions():
    import importlib.metadata as md
    out = {}
    for name in DEPENDENCIES:
        try:
            out[name] = md.version(name)
        except md.PackageNotFoundError:
            out[name] = "?"
    return out


def build_notebook(meta, spec, core_source):
    cfg = meta["config"]
    classes = meta["classes"]
    pol = meta.get("policies") or {}
    banned = [k for k, v in pol.items() if v == "PROHIBITED"]
    rules = meta.get("rules") or []
    relations = [f"- `{s.get('via', cfg['main_table'])}.{s['left_column']}` -> `{s['table']}.{s['right_key']}` (prefix `{s['prefix']}`)"
                 for s in cfg["plan"] if s["action"] == "merge_lookup"]
    children = [f"- `{s['table']}` per `{s['key']}` (prefix `{s['prefix']}`)" for s in cfg["plan"]
                if s["action"] == "aggregate_child"]
    m = meta["metrics"]
    intro = [f"# {meta.get('spec_name') or spec.get('name') or 'Competition'} - multi-table classification", "",
             f"**Task.** Predict `{cfg['target_column']}` for every `{cfg['id_column']}` of the `{cfg['main_table']}` "
             f"table in the test folder. Classes ({len(classes)}): " + ", ".join(f"`{c}`" for c in classes) + ".", "",
             f"**Metric.** {meta.get('metric') or 'see competition page'}. Holdout result of the saved model: "
             f"macro F1 {m['macro_f1_tuned']:.4f} (argmax {m['macro_f1_argmax']:.4f}), accuracy {m['accuracy']:.4f}.", ""]
    if rules:
        intro += ["**Rules read from the competition text.**"] + [f"- {r}" for r in rules[:8]] + [""]
    intro += ["**How the predictions are made.** The predictions come only from a LightGBM model trained on the "
              "training tables by the code in this notebook. No language model, AutoML, hand-written labels or "
              "hard-coded predictions are used" + (f" (the rules prohibit: {', '.join(banned)})" if banned else "") + ".", "",
              "## 1. Tables and joins", "",
              f"Main table: `{cfg['main_table']}` (one row per `{cfg['id_column']}`). Lookup tables are merged with a "
              "left join (many-to-one, no rows added):", ""] + relations + ["",
              "Child tables (one-to-many) are aggregated per id (row count, numeric mean/sum/max/min/std/last, "
              "category counts, first/last category):", ""] + children + ["",
              "## 2. Files and dependencies", "",
              "`RUN_DIR` must contain `model.txt` (LightGBM), `encoders.joblib` (frequency and target-encoding tables, "
              "category levels) and `model_meta.json`. `DATA_DIR` holds `train/`, `test/` and `sample_submission.csv`. "
              "Dependencies: " + ", ".join(f"{k}=={v}" for k, v in _versions().items()) + "."]
    setup = ('import json, os, time\n'
             'import numpy as np\nimport pandas as pd\n\n'
             'DATA_DIR = r"."          # folder with train/, test/ and sample_submission.csv\n'
             'RUN_DIR = r"."           # folder with model.txt, encoders.joblib and model_meta.json\n'
             'OUT_CSV = "submission.csv"\n'
             'RETRAIN = False          # False: inference only with the saved model. True: train again (slow)\n'
             'SAMPLE_ROWS = None       # e.g. 5000 for a quick smoke test (then the sample submission is not matched)\n')
    load = ('import joblib\n\n'
            'with open(os.path.join(RUN_DIR, "model_meta.json"), encoding="utf-8") as fh:\n'
            '    meta = json.load(fh)\n'
            'cfg = meta["config"]\n'
            'enc = joblib.load(os.path.join(RUN_DIR, "encoders.joblib"))\n'
            'print("classes:", meta["classes"])\n'
            'print("join plan:")\n'
            'for step in cfg["plan"]:\n'
            '    print("  ", step["action"], step["table"], step.get("left_column", step.get("key")))\n')
    feats = ('test_frame, test_report = build_frame(cfg, "test", nrows=SAMPLE_ROWS, levels=enc["levels"],\n'
             '                                     data_dir=DATA_DIR, progress=print)\n'
             'print("test feature frame:", test_frame.shape)\n'
             'pd.DataFrame([{k: v for k, v in s.items() if k in ("action", "table", "status", "added_columns", '
             '"match_share", "id_coverage", "rows_used")} for s in test_report["steps"]])\n')
    train = ('if RETRAIN:\n'
             '    train_frame, train_report = build_frame(cfg, "train", nrows=SAMPLE_ROWS, data_dir=DATA_DIR, progress=print)\n'
             '    classes = meta["classes"]\n'
             '    y = train_frame[cfg["target_column"]].astype(str).map({c: i for i, c in enumerate(classes)}).astype(int).to_numpy()\n'
             '    Xtr, Xte, enc = fit_encoders(train_frame, test_frame, y, classes, cfg, seed=meta.get("seed", 42))\n'
             '    enc["levels"] = train_report["levels"]\n'
             '    model, info, idx_va, proba = train_lgbm(Xtr, y, classes, seed=meta.get("seed", 42), progress=print)\n'
             '    meta["best_iteration"], meta["class_multipliers"] = info["best_iteration"], info["class_multipliers"]\n'
             '    meta["models"] = [{"file": "model.txt", "best_iteration": info["best_iteration"]}]\n'
             '    model.save_model(os.path.join(RUN_DIR, "model.txt"), num_iteration=info["best_iteration"])\n'
             '    joblib.dump(enc, os.path.join(RUN_DIR, "encoders.joblib"), compress=3)\n'
             '    print("retrained; holdout macro F1:", round(info["valid_macro_f1_tuned"], 4))\n'
             'else:\n'
             '    print("RETRAIN = False: nothing is trained; the saved model is used.")\n')
    pred = ('import lightgbm as lgb\n\n'
            'X = apply_encoders(test_frame, enc)\n'
            'proba = predict_models(RUN_DIR, meta, X, test_frame, enc)\n'
            'mult = np.asarray(meta["class_multipliers"])\n'
            'labels = np.asarray(meta["classes"])[(proba * mult).argmax(1)]\n'
            'sub = pd.DataFrame({cfg["id_column"]: test_frame[cfg["id_column"]].to_numpy(), cfg["target_column"]: labels})\n'
            'sample_path = os.path.join(DATA_DIR, "sample_submission.csv")\n'
            'if os.path.exists(sample_path) and SAMPLE_ROWS is None:\n'
            '    sample = pd.read_csv(sample_path, usecols=[cfg["id_column"]])\n'
            '    sub = sample.merge(sub, on=cfg["id_column"], how="left")\n'
            '    assert sub[cfg["target_column"]].notna().all(), "some ids of the sample submission have no prediction"\n'
            '    assert sub[cfg["id_column"]].is_unique\n'
            'sub.to_csv(OUT_CSV, index=False)\n'
            'print("written", OUT_CSV, sub.shape)\n'
            'sub[cfg["target_column"]].value_counts()\n')
    cells = [_md("\n".join(intro)), _code(setup), _md("## 3. Code (table merging, features, encoders, training, inference)"),
             _code(core_source), _md("## 4. Load the saved model and the join plan"), _code(load),
             _md("## 5. Build the test features (merge and aggregate all tables)"), _code(feats),
             _md("## 6. Training (only when `RETRAIN = True`)"), _code(train),
             _md("## 7. Predict with the saved model and write the submission"), _code(pred)]
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}


def write_bundle(run_dir, out_dir, execute=False, data_dir=None):
    """Copy the run files and a generated notebook into ``out_dir``; optionally run the notebook."""
    run = Path(run_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((run / "model_meta.json").read_text(encoding="utf-8"))
    spec_path = run.parent.parent / "competition_spec.json"
    spec = json.loads(spec_path.read_text(encoding="utf-8")) if spec_path.is_file() else {}
    files = ["model.txt", "encoders.joblib", "model_meta.json"] + [m["file"] for m in meta.get("models", [])[1:]]
    for name in files:
        shutil.copyfile(run / name, out / name)
    source = Path(core.__file__).read_text(encoding="utf-8")
    nb = build_notebook(meta, spec, source)
    path = out / "inference.ipynb"
    path.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    (out / "requirements.txt").write_text("\n".join(f"{k}=={v}" for k, v in _versions().items() if v != "?") + "\n",
                                          encoding="utf-8")
    (out / "README.txt").write_text(
        "Open inference.ipynb, set DATA_DIR to the folder with train/, test/ and sample_submission.csv, "
        "keep RUN_DIR = '.' (this folder) and run all cells. RETRAIN = False reproduces the predictions "
        "without training. Dependencies: requirements.txt.\n", encoding="utf-8")
    result = {"bundle": str(out), "notebook": str(path), "executed": False}
    if execute:
        result["executed"] = execute_notebook(path, data_dir)
    return result


def execute_notebook(path, data_dir=None):
    """Run the notebook in place so that it keeps its outputs. Needs nbclient and ipykernel."""
    try:
        import nbclient
    except ImportError as err:
        raise RuntimeError("Executing needs nbclient and ipykernel: pip install nbclient ipykernel") from err
    nb = json.loads(Path(path).read_text(encoding="utf-8"))
    if data_dir:
        for cell in nb["cells"]:
            if cell["cell_type"] == "code" and cell["source"] and cell["source"][0].startswith("import json, os, time"):
                cell["source"] = [l.replace('DATA_DIR = r"."', f'DATA_DIR = r"{data_dir}"') for l in cell["source"]]
    from nbclient import NotebookClient
    import nbformat
    node = nbformat.reads(json.dumps(nb), as_version=4)
    NotebookClient(node, timeout=None, kernel_name="python3", resources={"metadata": {"path": str(Path(path).parent)}}).execute()
    Path(path).write_text(nbformat.writes(node), encoding="utf-8")
    return True
