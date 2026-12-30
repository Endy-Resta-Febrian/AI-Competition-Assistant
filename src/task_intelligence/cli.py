"""Command line for multi-table task intelligence (Phase 19).

  python -m src.task_intelligence map --data DIR [--out DIR] [--refresh] [--json]
  python -m src.task_intelligence context FILE [FILE ...] [--out FILE] [--no-ocr]
  python -m src.task_intelligence understand --data DIR --context FILE [FILE ...] --out DIR
                                   [--name TEXT] [--no-llm] [--no-ocr] [--refresh] [--json]
  python -m src.task_intelligence build --data DIR --out DIR [--sample-rows N] [--format csv|parquet|pkl]
  python -m src.task_intelligence show --out DIR [--json]
  python -m src.task_intelligence train --out DIR [--data DIR] [--sample-rows N] [--threads N] [--refit] [--rebuild]
                                   [--rounds N] [--lr X] [--leaves N] [--min-leaf N] [--max-bin N] [--pause SEC]
  python -m src.task_intelligence predict --run RUN_DIR --data DIR --out submission.csv [--sample-rows N]
  (build, train, cv and predict also take --engine auto|duckdb|pandas: how the child tables are summarised)
  python -m src.task_intelligence notebook --run RUN_DIR --out BUNDLE_DIR [--data DIR] [--execute]
  python -m src.task_intelligence check-llm

``understand`` uses the main local model of config/app.json (section "llm",
Qwen in LM Studio) unless --no-llm. Nothing is sent outside the machine:
the client only accepts localhost URLs. The model never sees data rows.
"""

import argparse
import json
import sys
from pathlib import Path


def _print(msg):
    print(msg, flush=True)


def default_client():
    from src.core.config import load_config
    from src.router.factory import create_llm_client

    return create_llm_client(load_config()["llm"])


def _parser():
    p = argparse.ArgumentParser(prog="python -m src.task_intelligence",
                                description="Multi-table data map and task understanding")
    sub = p.add_subparsers(dest="command", required=True)
    m = sub.add_parser("map", help="find tables, keys and relations (no model)")
    m.add_argument("--data", required=True)
    m.add_argument("--out")
    m.add_argument("--refresh", action="store_true")
    m.add_argument("--sample-rows", type=int, default=50000)
    m.add_argument("--json", action="store_true")
    c = sub.add_parser("context", help="read context files (text, PDF, OCR) and save the text")
    c.add_argument("files", nargs="+")
    c.add_argument("--out")
    c.add_argument("--no-ocr", action="store_true")
    u = sub.add_parser("understand", help="data map + context -> competition spec (model reads the text only)")
    u.add_argument("--data", required=True)
    u.add_argument("--context", nargs="*", default=[])
    u.add_argument("--out", required=True)
    u.add_argument("--name")
    u.add_argument("--no-llm", action="store_true")
    u.add_argument("--no-ocr", action="store_true")
    u.add_argument("--refresh", action="store_true")
    u.add_argument("--json", action="store_true")
    b = sub.add_parser("build", help="join every table into one row per id (train and test)")
    b.add_argument("--data", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--sample-rows", type=int)
    b.add_argument("--format", choices=["csv", "parquet", "pkl"], default="pkl")
    b.add_argument("--chunk-rows", type=int, default=500000)
    b.add_argument("--refresh", action="store_true")
    s = sub.add_parser("show", help="print the saved task report")
    s.add_argument("--out", required=True)
    s.add_argument("--json", action="store_true")
    t = sub.add_parser("train", help="train LightGBM on all tables from an understand folder; writes runs/run_*")
    t.add_argument("--out", required=True, help="the folder written by 'understand'")
    t.add_argument("--data", help="data folder if it moved since 'understand'")
    t.add_argument("--sample-rows", type=int)
    t.add_argument("--valid-size", type=float, default=0.2)
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--rounds", type=int, default=3000)
    t.add_argument("--patience", type=int, default=200)
    t.add_argument("--threads", type=int, default=0, help="0 = half of the cores")
    t.add_argument("--lr", type=float)
    t.add_argument("--leaves", type=int)
    t.add_argument("--min-leaf", type=int)
    t.add_argument("--max-bin", type=int)
    t.add_argument("--chunk-rows", type=int, default=500000)
    t.add_argument("--block-ids", type=int, default=200000)
    t.add_argument("--pause", type=float, default=0.0, help="seconds to pause between aggregation blocks (lower CPU)")
    t.add_argument("--refit", action="store_true", help="refit on all train rows before predicting test")
    t.add_argument("--rebuild", action="store_true", help="ignore the cached features")
    t.add_argument("--feature-set", default="core-1", choices=["core-1", "core-2", "core-3"],
                   help="core-1 (default); core-2 adds sequence features and pair keys (more columns, more RAM, "
                        "no gain on a 150k sample); core-3 = core-1 plus label-free customer/courier/hub aggregates and "
                        "entity x time target encoding (see docs)")
    t.add_argument("--derived", help="JSON file with derived columns (ratios, differences, mismatches) added to the frame")
    t.add_argument("--seeds", type=int, default=1, help="train this many models and average them (default 1)")
    t.add_argument("--catboost-iters", type=int, default=0,
                   help="also train a CatBoost model (native categoricals) with at most this many iterations and blend it in")
    t.add_argument("--cat-lr", type=float, default=0.15)
    t.add_argument("--cat-depth", type=int, default=6)
    t.add_argument("--cat-weight", type=float, default=0.5, help="share of the CatBoost probabilities in the blend")
    cv = sub.add_parser("cv", help="K-fold out-of-fold training with LightGBM/CatBoost/XGBoost blend (Phase 19.10)")
    cv.add_argument("--out", required=True, help="the folder written by 'understand'")
    cv.add_argument("--data")
    cv.add_argument("--sample-rows", type=int)
    cv.add_argument("--folds", type=int, default=5)
    cv.add_argument("--only-folds", type=int, help="run only the first N folds (quick check; scores cover those rows)")
    cv.add_argument("--group-by", help="column whose values never span two folds (e.g. customer_id); default: stratified")
    cv.add_argument("--seed", type=int, default=42)
    cv.add_argument("--rounds", type=int, default=3000)
    cv.add_argument("--patience", type=int, default=200)
    cv.add_argument("--threads", type=int, default=0)
    cv.add_argument("--lr", type=float)
    cv.add_argument("--leaves", type=int)
    cv.add_argument("--min-leaf", type=int)
    cv.add_argument("--feature-set", default="core-3", choices=["core-1", "core-2", "core-3"])
    cv.add_argument("--derived")
    cv.add_argument("--catboost-iters", type=int, default=0, help="0 = no CatBoost")
    cv.add_argument("--cat-lr", type=float, default=0.2)
    cv.add_argument("--cat-depth", type=int, default=6)
    cv.add_argument("--cat-gpu", action="store_true", help="CatBoost on the GPU (needs a CUDA GPU; may run out of 6 GB)")
    cv.add_argument("--xgb-rounds", type=int, default=0, help="0 = no XGBoost")
    cv.add_argument("--xgb-lr", type=float, default=0.05)
    cv.add_argument("--xgb-depth", type=int, default=7)
    cv.add_argument("--xgb-gpu", action="store_true")
    cv.add_argument("--rebuild", action="store_true")
    cv.add_argument("--chunk-rows", type=int, default=500000)
    cv.add_argument("--block-ids", type=int, default=200000)
    cv.add_argument("--pause", type=float, default=0.0)
    rp = sub.add_parser("report", help="print per-class F1 and the confusion matrix of a run (or compare two runs)")
    rp.add_argument("--run", required=True)
    rp.add_argument("--compare", help="a second run folder")
    pr = sub.add_parser("predict", help="saved model + data -> submission.csv (no training)")
    pr.add_argument("--run", required=True)
    pr.add_argument("--data", required=True)
    pr.add_argument("--out", required=True)
    pr.add_argument("--sample-rows", type=int)
    for command in (b, t, cv, pr):
        command.add_argument("--engine", choices=["auto", "duckdb", "pandas"], default="auto",
                             help="summarise the child tables with DuckDB (SQL, fast) or pandas; auto = DuckDB if installed")
    nbk = sub.add_parser("notebook", help="bundle a run with a generated inference notebook")
    nbk.add_argument("--run", required=True)
    nbk.add_argument("--out", required=True)
    nbk.add_argument("--data", help="data folder written into the notebook when --execute is used")
    nbk.add_argument("--execute", action="store_true", help="run the notebook so it keeps its outputs (nbclient, ipykernel)")
    sub.add_parser("check-llm", help="ask the local model one tiny JSON question")
    return p


def cmd_map(a):
    from src.task_intelligence.pipeline import load_or_build_data_map
    from src.task_intelligence.schema import build_data_map, join_plan

    if a.out:
        dm, cached = load_or_build_data_map(a.data, a.out, a.refresh, a.sample_rows, progress=_print)
    else:
        dm = build_data_map(a.data, sample_rows=a.sample_rows, exact_rows=False, progress=_print)
    plan = join_plan(dm)
    if a.json:
        print(json.dumps({"data_map": dm.to_dict(), "join_plan": plan}, indent=2, default=str))
        return 0
    for line in dm.summary_lines(12):
        _print(line)
    _print("rencana gabung:")
    for s in plan:
        if s["action"] == "merge_lookup":
            _print(f"  gabung {s['table']} lewat {s['left_column']} (prefix {s['prefix']})")
        else:
            _print(f"  agregasi {s['table']} per {s['key']} (prefix {s['prefix']}, urut {s['order_column']})")
    for w in dm.warnings:
        _print(f"catatan: {w}")
    return 0 if dm.main_table else 1


def cmd_context(a):
    from src.task_intelligence.context import read_contexts

    docs = read_contexts(a.files, use_ocr=not a.no_ocr)
    text = "\n\n".join(d.text for d in docs)
    for d in docs:
        _print(f"{d.source}: {d.method}, {d.pages} halaman, {len(d.text)} karakter")
        for w in d.warnings:
            _print(f"  catatan: {w}")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(text, encoding="utf-8")
        _print(f"teks disimpan: {a.out} (periksa dan perbaiki bila perlu, lalu pakai sebagai --context)")
    else:
        print(text)
    return 0 if text.strip() else 1


def cmd_understand(a, client=None):
    from src.task_intelligence.pipeline import understand_task

    if not a.no_llm and client is None:
        client = default_client()
    if a.no_llm:
        client = None
    r = understand_task(a.data, a.context, a.out, client=client, name=a.name, use_ocr=not a.no_ocr,
                        refresh=a.refresh, progress=_print)
    if a.json:
        print(json.dumps(r, indent=2, default=str, ensure_ascii=False))
    else:
        _print((Path(a.out) / "task_report.md").read_text(encoding="utf-8"))
        _print(f"hasil: {a.out} (competition_spec.json, task_report.md, join_plan.json)")
    return 0


def cmd_build(a):
    from src.task_intelligence.builder import align_test, build_features, save_frame
    from src.task_intelligence.pipeline import load_or_build_data_map
    from src.task_intelligence.schema import join_plan

    dm, _ = load_or_build_data_map(a.data, a.out, a.refresh, progress=_print)
    plan = join_plan(dm)
    reports = {}
    train, rep = build_features(dm, plan, "train" if "train" in dm.splits else dm.splits[0],
                                nrows=a.sample_rows, chunk_rows=a.chunk_rows, progress=_print)
    reports["train"] = {k: v for k, v in rep.items() if k != "levels"}
    files = {"train": save_frame(train, Path(a.out) / f"features_train.{a.format}")}
    if "test" in dm.splits:
        test, rep_t = build_features(dm, plan, "test", nrows=a.sample_rows, chunk_rows=a.chunk_rows,
                                     levels=rep["levels"], progress=_print)
        test = align_test(train, test, dm.target_columns)
        reports["test"] = {k: v for k, v in rep_t.items() if k != "levels"}
        files["test"] = save_frame(test, Path(a.out) / f"features_test.{a.format}")
    (Path(a.out) / "build_report.json").write_text(json.dumps({"files": files, "reports": reports}, indent=2,
                                                              default=str), encoding="utf-8")
    for k, f in files.items():
        _print(f"{k}: {f}")
    return 0


def cmd_train(a):
    from src.task_intelligence.modeling import train_run

    r = train_run(a.out, a.data, a.sample_rows, a.valid_size, a.seed, a.rounds, a.patience, a.threads, a.lr, a.leaves,
                  a.min_leaf, a.max_bin, a.refit, a.rebuild, a.chunk_rows, a.block_ids, a.pause, _print,
                  a.feature_set, a.derived, a.seeds, a.catboost_iters, a.cat_lr, a.cat_depth, a.cat_weight)
    _print(json.dumps({k: r[k] for k in ("run_dir", "metrics", "best_iteration", "features")}, indent=2))
    _print(format_report(r["run_dir"]))
    _print(f"next: notebook --run \"{r['run_dir']}\" --out <bundle folder>")
    return 0


def cmd_cv(a):
    from src.task_intelligence.cv_blend import run_cv

    models = ["lgbm"] + (["catboost"] if a.catboost_iters > 0 else [])
    r = run_cv(a.out, a.data, a.sample_rows, a.folds, a.seed, a.rounds, a.patience, a.threads, a.lr, a.leaves,
               a.min_leaf, a.group_by, a.only_folds, a.feature_set, a.derived, tuple(models), a.catboost_iters,
               a.cat_lr, a.cat_depth, a.cat_gpu, a.xgb_rounds, a.xgb_lr, a.xgb_depth, a.xgb_gpu, a.rebuild,
               a.chunk_rows, a.block_ids, a.pause, _print)
    _print(json.dumps(r, indent=2, default=str))
    _print(f"submission: {Path(r['run_dir']) / 'submission.csv'}")
    _print(f"next: notebook --run \"{r['run_dir']}\" --out <bundle folder>")
    return 0


def format_report(run_dir, other=None):
    """Per-class precision/recall/F1 and the confusion matrix (rows = true class) from valid_report.json."""
    def load(d):
        return json.loads((Path(d) / "valid_report.json").read_text(encoding="utf-8"))
    r = load(run_dir)
    o = load(other) if other else None
    names = [k for k in r["report"] if k not in ("accuracy", "macro avg", "weighted avg")]
    lines = [f"validation: {json.dumps({k: round(v, 4) for k, v in r['metrics'].items()})}"]
    head = f"{'class':<24}{'precision':>10}{'recall':>9}{'f1':>9}{'support':>10}" + (f"{'f1 other':>10}{'diff':>8}" if o else "")
    lines.append(head)
    for n in names:
        x = r["report"][n]
        row = f"{n:<24}{x['precision']:>10.4f}{x['recall']:>9.4f}{x['f1-score']:>9.4f}{int(x['support']):>10}"
        if o and n in o["report"]:
            f2 = o["report"][n]["f1-score"]
            row += f"{f2:>10.4f}{x['f1-score'] - f2:>+8.4f}"
        lines.append(row)
    lines.append("confusion matrix (rows = true, columns = predicted): " + ", ".join(names))
    for n, row in zip(names, r["confusion_matrix"]):
        lines.append(f"{n:<24}" + "".join(f"{v:>9}" for v in row))
    return "\n".join(lines)


def cmd_report(a):
    _print(format_report(a.run, a.compare))
    return 0


def cmd_predict(a):
    from src.task_intelligence.modeling import predict

    r = predict(a.run, a.data, a.out, a.sample_rows, _print)
    _print(f"written {r['submission']} ({r['rows']} rows)")
    return 0


def cmd_notebook(a):
    from src.task_intelligence.notebook import write_bundle

    r = write_bundle(a.run, a.out, a.execute, a.data)
    _print(f"bundle: {r['bundle']}")
    _print(f"notebook: {r['notebook']} (executed: {r['executed']})")
    if not r["executed"]:
        _print("run it once so it keeps its outputs: python -m src.task_intelligence notebook ... --execute "
               "(needs: pip install nbclient ipykernel) or open it in Jupyter and Run All")
    return 0


def cmd_show(a):
    out = Path(a.out)
    if a.json:
        print((out / "competition_spec.json").read_text(encoding="utf-8"))
    else:
        print((out / "task_report.md").read_text(encoding="utf-8"))
    return 0


def cmd_check_llm(client=None):
    from src.task_intelligence.interpret import ask, _choice

    client = client or default_client()
    v, n, _ = ask(client, 'Reply as {"answer": "yes"} to show you can follow JSON instructions.',
                  lambda o: _choice(o, "answer", ["yes"]))
    _print(f"model OK ({n} percobaan): {getattr(client, 'model', '?')}")
    return 0


def main(argv=None, client=None):
    a = _parser().parse_args(argv)
    if getattr(a, "engine", None):
        from src.task_intelligence.pipeline_core import set_engine
        set_engine(a.engine)
    if a.command == "map":
        return cmd_map(a)
    if a.command == "context":
        return cmd_context(a)
    if a.command == "understand":
        return cmd_understand(a, client)
    if a.command == "build":
        return cmd_build(a)
    if a.command == "show":
        return cmd_show(a)
    if a.command == "train":
        return cmd_train(a)
    if a.command == "cv":
        return cmd_cv(a)
    if a.command == "report":
        return cmd_report(a)
    if a.command == "predict":
        return cmd_predict(a)
    if a.command == "notebook":
        return cmd_notebook(a)
    return cmd_check_llm(client)


if __name__ == "__main__":
    from src.run_log import tracker
    sys.exit(tracker.run("src.task_intelligence", main))
