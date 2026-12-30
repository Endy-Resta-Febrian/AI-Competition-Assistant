"""Competition notebook and submission bundle (Phase 19.4).

``write_bundle`` copies a trained run (model, encoders, metadata) next to a
generated notebook that:

* explains the task, the tables and how they are joined;
* contains the full code of ``pipeline_core`` (table merging, feature
  building, encoders, training, inference) in one cell;
* by default only runs inference with the saved model (``RETRAIN = False``),
  so the organisers can reproduce the predictions without training again;
* with ``RETRAIN = True`` trains one LightGBM model again with the same code
  and writes it to a separate folder.

For a core-3 run the code of ``cross_features`` is pasted in as well, so the
notebook never needs this repository.

The notebook has no language model in it. Run it (or use ``--execute``) so
the saved notebook also holds its outputs.
"""

import json
import shutil
from pathlib import Path

from src.task_intelligence import pipeline_core as core

DEPENDENCIES = ("numpy", "pandas", "scikit-learn", "lightgbm", "joblib", "catboost")
MODEL_NAMES = {"lightgbm": "LightGBM", "catboost": "CatBoost", "xgboost": "XGBoost"}
CROSS_IMPORT = "from src.task_intelligence.pipeline_core import duck_event_sums, table_path, use_duckdb"


def _model_entries(meta):
    return meta.get("models") or [{"file": "model.txt"}]


def _kinds(meta):
    """Libraries of the saved models, in the order of MODEL_NAMES."""
    used = {m.get("kind", "lightgbm") for m in _model_entries(meta)}
    return [k for k in MODEL_NAMES if k in used]


def _run_files(meta):
    """Every file the notebook needs from the run folder."""
    files = ["encoders.joblib", "model_meta.json"]
    for m in _model_entries(meta):
        files += [m["file"]] + ([m["encoders"]] if m.get("encoders") else [])
    return list(dict.fromkeys(files))


def notebook_cross_source(source):
    """``cross_features`` without its one import from this repository (the core cell defines the name)."""
    kept = [line for line in source.split("\n") if not line.startswith(CROSS_IMPORT)]
    if len(kept) != len(source.split("\n")) - 1 or "src.task_intelligence" in "\n".join(kept):
        raise RuntimeError("cross_features has an import that the notebook cannot satisfy")
    return "\n".join(kept)


def _lines(text):
    text = text.rstrip("\n")
    parts = text.split("\n")
    return [p + "\n" for p in parts[:-1]] + [parts[-1]]


def _md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": _lines(text)}


def _code(text):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": _lines(text)}


def _versions(meta=None):
    import importlib.metadata as md
    out = {}
    for name in DEPENDENCIES + (("xgboost",) if meta and "xgboost" in _kinds(meta) else ()):
        try:
            out[name] = md.version(name)
        except md.PackageNotFoundError:
            out[name] = "?"
    try:
        out["duckdb"] = md.version("duckdb")        # optional: the notebook falls back to pandas
    except md.PackageNotFoundError:
        pass
    return out


def build_notebook(meta, spec, core_source, cross_source=None):
    cfg = meta["config"]
    cross = cfg.get("feature_set") == "core-3"
    if cross and not cross_source:
        raise ValueError("a core-3 run needs the source of cross_features")
    names = [MODEL_NAMES[k] for k in _kinds(meta)]
    entries = _model_entries(meta)
    scored = (f"Out-of-fold result of the saved models ({meta['folds']} folds)" if meta.get("kind") == "cv"
              else "Holdout result of the saved model")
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
             f"**Metric.** {meta.get('metric') or 'see competition page'}. {scored}: "
             f"macro F1 {m['macro_f1_tuned']:.4f} (argmax {m['macro_f1_argmax']:.4f}), accuracy {m['accuracy']:.4f}.", ""]
    if rules:
        intro += ["**Rules read from the competition text.**"] + [f"- {r}" for r in rules[:8]] + [""]
    intro += ["**How the predictions are made.** The predictions come only from "
              + (f"a {names[0]} model" if len(entries) == 1 else f"{len(entries)} averaged models ({', '.join(names)})")
              + " trained on the training tables by the code in this notebook"
              + (" (cross-validation: one model per fold)" if meta.get("kind") == "cv" else "")
              + ". No language model, AutoML, hand-written labels or "
              "hard-coded predictions are used" + (f" (the rules prohibit: {', '.join(banned)})" if banned else "") + ".", "",
              "## 1. Tables and joins", "",
              f"Main table: `{cfg['main_table']}` (one row per `{cfg['id_column']}`). Lookup tables are merged with a "
              "left join (many-to-one, no rows added):", ""] + relations + ["",
              "Child tables (one-to-many) are aggregated per id (row count, numeric mean/sum/max/min/std/last, "
              "category counts, first/last category). With `duckdb` installed this runs as SQL, otherwise with pandas; "
              "the results are the same:", ""] + children + ["",
              "## 2. Files and dependencies", "",
              "`RUN_DIR` must contain " + ", ".join(f"`{f}`" for f in _run_files(meta)) + " (models, encoding tables and "
              "category levels, metadata). `DATA_DIR` holds `train/`, `test/` and `sample_submission.csv`. "
              "Dependencies: " + ", ".join(f"{k}=={v}" for k, v in _versions(meta).items()) + "."]
    setup = ('import json, os, time\n'
             'import numpy as np\nimport pandas as pd\n\n'
             'DATA_DIR = r"."          # folder with train/, test/ and sample_submission.csv\n'
             'RUN_DIR = r"."           # folder with the model files, encoders.joblib and model_meta.json\n'
             'OUT_CSV = "submission.csv"\n'
             'RETRAIN = False          # False: inference only with the saved model. True: train again (slow)\n'
             'RETRAIN_DIR = "retrained"   # only used by RETRAIN = True; the saved models are never overwritten\n'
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
             + ('pivot, _ = scan_pivot(cfg, "test", test_frame[cfg["id_column"]], DATA_DIR, enc["cross"].get("event_levels"),\n'
                '                      progress=print)\n'
                'test_frame = pd.concat([test_frame, apply_cross(test_frame, enc["cross"], cfg, pivot)], axis=1)\n'
                if cross else '')
             + 'print("test feature frame:", test_frame.shape)\n'
             'pd.DataFrame([{k: v for k, v in s.items() if k in ("action", "table", "status", "added_columns", '
             '"match_share", "id_coverage", "rows_used")} for s in test_report["steps"]])\n')
    train = ('if RETRAIN:\n'
             '    train_frame, train_report = build_frame(cfg, "train", nrows=SAMPLE_ROWS, data_dir=DATA_DIR, progress=print)\n'
             + ('    ids = cfg["id_column"]\n'
                '    piv_tr, event_levels = scan_pivot(cfg, "train", train_frame[ids], DATA_DIR, progress=print)\n'
                '    test_frame, _ = build_frame(cfg, "test", nrows=SAMPLE_ROWS, levels=train_report["levels"],\n'
                '                                data_dir=DATA_DIR, progress=print)\n'
                '    piv_te, _ = scan_pivot(cfg, "test", test_frame[ids], DATA_DIR, event_levels, progress=print)\n'
                '    cross_state, x_tr, x_te = fit_cross(train_frame, test_frame, cfg, piv_tr, piv_te, print, event_levels)\n'
                '    train_frame = pd.concat([train_frame, x_tr], axis=1)\n'
                '    test_frame = pd.concat([test_frame, x_te], axis=1)\n' if cross else '')
             + '    classes = meta["classes"]\n'
             '    y = train_frame[cfg["target_column"]].astype(str).map({c: i for i, c in enumerate(classes)}).astype(int).to_numpy()\n'
             '    Xtr, Xte, enc = fit_encoders(train_frame, test_frame, y, classes, cfg, seed=meta.get("seed", 42))\n'
             '    enc["levels"] = train_report["levels"]\n'
             + ('    enc["cross"] = cross_state\n' if cross else '')
             + '    RUN_DIR = RETRAIN_DIR\n'
             '    os.makedirs(RUN_DIR, exist_ok=True)\n'
             '    model, info, idx_va, proba = train_lgbm(Xtr, y, classes, seed=meta.get("seed", 42), progress=print)\n'
             '    meta["best_iteration"], meta["class_multipliers"] = info["best_iteration"], info["class_multipliers"]\n'
             '    meta["models"] = [{"file": "model.txt", "best_iteration": info["best_iteration"]}]\n'
             '    model.save_model(os.path.join(RUN_DIR, "model.txt"), num_iteration=info["best_iteration"])\n'
             '    joblib.dump(enc, os.path.join(RUN_DIR, "encoders.joblib"), compress=3)\n'
             '    with open(os.path.join(RUN_DIR, "model_meta.json"), "w", encoding="utf-8") as fh:\n'
             '        json.dump(meta, fh, indent=2)\n'
             '    print("retrained; holdout macro F1:", round(info["valid_macro_f1_tuned"], 4))\n'
             'else:\n'
             '    print("RETRAIN = False: nothing is trained; the saved model is used.")\n')
    pred = (('# predict_models encodes the frame for every saved model (each fold has its own encoders)\n'
             'proba = predict_models(RUN_DIR, meta, None, test_frame, enc)\n') if meta.get("kind") == "cv" else
            ('X = apply_encoders(test_frame, enc)\n'
             'proba = predict_models(RUN_DIR, meta, X, test_frame, enc)\n')) + (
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
             _code(core_source)] + ([_md("Cross-row features (customer, courier and hub statistics; no label is used)"),
                                     _code(cross_source)] if cross else []) + [_md("## 4. Load the saved model and the join plan"), _code(load),
             _md("## 5. Build the test features (merge and aggregate all tables)"), _code(feats),
             _md("## 6. Training (only when `RETRAIN = True`: one LightGBM model)"), _code(train),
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
    for name in _run_files(meta):
        shutil.copyfile(run / name, out / name)
    source = Path(core.__file__).read_text(encoding="utf-8")
    cross_source = None
    if meta["config"].get("feature_set") == "core-3":
        from src.task_intelligence import cross_features
        cross_source = notebook_cross_source(Path(cross_features.__file__).read_text(encoding="utf-8"))
    nb = build_notebook(meta, spec, source, cross_source)
    path = out / "inference.ipynb"
    path.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    (out / "requirements.txt").write_text("\n".join(f"{k}=={v}" for k, v in _versions(meta).items() if v != "?") + "\n",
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
