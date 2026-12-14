"""One-call pipeline: data folder + context files -> task spec (Phase 19.5).

Outputs (in ``out_dir``):
  data_map.json          tables, keys, relations, roles (code only)
  join_plan.json         ordered merge/aggregate steps
  context.md             text read from the context files (edit it and re-run with --context context.md)
  task_interpretation.json  every field with its source (agree/data/model/conflict/fallback)
  competition_spec.json  CompetitionSpec (src.competition.spec) with the multi-table plan in metadata
  task_report.md         short human summary, in Indonesian
"""

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.competition.spec import CompetitionIssue, CompetitionSpec, DatasetMapping
from src.task_intelligence.context import read_contexts
from src.task_intelligence.interpret import interpret_task, needs_review
from src.task_intelligence.schema import build_data_map, data_map_from_dict, join_plan


TARGET_SAMPLE_ROWS = 200000


def _write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return str(path)


def load_or_build_data_map(data_dir, out_dir, refresh=False, sample_rows=50000, exact_rows=False, progress=None):
    cache = Path(out_dir) / "data_map.json"
    if cache.is_file() and not refresh:
        d = json.loads(cache.read_text(encoding="utf-8"))
        if Path(d.get("root", "")) == Path(data_dir):
            return data_map_from_dict(d), True
    dm = build_data_map(data_dir, sample_rows=sample_rows, exact_rows=exact_rows, progress=progress)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    _write_json(cache, dm.to_dict())
    return dm, False


def target_values(dm, target, nrows=TARGET_SAMPLE_ROWS):
    t = dm.table(dm.main_table, "train") or dm.table(dm.main_table)
    if t is None or not target or target not in t.column_names:
        return None
    s = pd.read_csv(t.path, usecols=[target], nrows=nrows, low_memory=False)[target]
    return list(pd.unique(s.dropna()))


def submission_values(dm):
    if not dm.submission_file or len(dm.submission_columns) < 2:
        return None
    path = Path(dm.root) / dm.submission_file
    s = pd.read_csv(path, usecols=[dm.submission_columns[1]], nrows=2000)[dm.submission_columns[1]]
    return list(s.dropna())


def _description(text):
    """First 600 characters of the Description section (or of the text) as the spec description."""
    from src.task_intelligence.context import split_sections
    secs = split_sections(text or "")
    pick = [b for t, b in secs if t.lower().startswith(("desc", "overview", "deskripsi"))] or [b for _, b in secs]
    return " ".join((pick[0] if pick else "").split())[:600]


def to_competition_spec(name, dm, plan, interp, context_sources, context_text=""):
    f = {k: v["value"] for k, v in interp["fields"].items()}
    task_type = f.get("task_type")
    base_task = None
    if task_type:
        base_task = "classification" if "classification" in task_type else task_type
    main_train = dm.table(dm.main_table, "train") or dm.table(dm.main_table)
    main_test = dm.table(dm.main_table, "test")
    target, idc = f.get("target_column"), f.get("id_column")
    issues = []
    for k in needs_review(interp):
        fr = interp["fields"][k]
        msg = f"{k}: source={fr['source']}" + (f" ({'; '.join(fr['errors'])})" if fr["errors"] else "")
        issues.append(CompetitionIssue("task_interpretation", msg, "warning", "task_intelligence", True))
    for w in dm.warnings:
        issues.append(CompetitionIssue("data_map", w, "info", "task_intelligence", False))
    pol = f.get("policies") or {}
    if pol.get("llm_for_predictions") == "PROHIBITED":
        issues.append(CompetitionIssue("compliance", "LLM tidak boleh menghasilkan prediksi submission.",
                                       "info", "task_intelligence", False))
    sub_cols = dm.submission_columns
    spec = CompetitionSpec(
        name=name,
        description=_description(context_text),
        task_type=base_task,
        target_column=target,
        id_column=idc,
        evaluation_metric=f.get("evaluation_metric"),
        metric_direction=f.get("metric_direction"),
        prediction_column=sub_cols[1] if len(sub_cols) > 1 else target,
        constraints=list(f.get("rules") or []),
        dataset=DatasetMapping(
            train_path=main_train.path if main_train else None,
            test_path=main_test.path if main_test else None,
            sample_submission_path=str(Path(dm.root) / dm.submission_file) if dm.submission_file else None,
            id_column=idc, target_column=target),
        issues=issues,
        metadata={
            "generated_by": "task_intelligence",
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "task_type_detail": task_type,
            "classes": interp["data_evidence"].get("classes"),
            "prediction_kind": f.get("prediction_kind"),
            "policies": pol,
            "multi_table": {"data_root": dm.root, "main_table": dm.main_table, "join_plan": plan,
                            "relations": [f"{r.child_table}.{r.child_column} -> {r.parent_table}.{r.parent_column}"
                                          for r in dm.relations]},
            "field_sources": {k: v["source"] for k, v in interp["fields"].items()},
            "context_sources": context_sources,
        })
    errors = spec.validate()
    if errors:
        raise ValueError("Generated spec is invalid: " + "; ".join(errors))
    return spec


def report_markdown(name, dm, plan, interp, docs, review):
    f = interp["fields"]
    lines = [f"# Pemahaman task: {name}", ""]
    lines.append("## Data (dibaca kode)")
    lines.append(f"- Tabel utama: `{dm.main_table}` (id `{dm.id_column}`)")
    roles = {}
    for t in dm.tables:
        roles.setdefault(t.role, set()).add(t.name)
    for r in ("lookup", "child", "other"):
        if roles.get(r):
            lines.append(f"- {r}: " + ", ".join(f"`{x}`" for x in sorted(roles[r])))
    lines.append(f"- Relasi: {len(dm.relations)}; langkah gabung: {len(plan)}")
    for w in dm.warnings:
        lines.append(f"- Catatan: {w}")
    lines += ["", "## Task (ditafsirkan)", "", "| Bidang | Nilai | Sumber |", "|---|---|---|"]
    for k in ("task_type", "target_column", "id_column", "evaluation_metric", "metric_direction", "prediction_kind"):
        if k in f:
            lines.append(f"| {k} | `{f[k]['value']}` | {f[k]['source']} |")
    cls = interp["data_evidence"].get("classes")
    if cls:
        lines.append(f"\nKelas ({len(cls)}): " + ", ".join(f"`{c}`" for c in cls))
    pol = f.get("policies", {}).get("value") or {}
    if pol:
        lines += ["", "## Aturan", ""] + [f"- {k}: {v}" for k, v in pol.items()]
    for r in f.get("rules", {}).get("value") or []:
        lines.append(f"- {r}")
    lines += ["", "## Perlu dicek", ""]
    lines += [f"- {k}: {f[k]['source']} {'; '.join(f[k]['errors'])}" for k in review] or ["- tidak ada"]
    for d in docs:
        for w in d.warnings:
            lines.append(f"- konteks: {w}")
    lines += ["", "Sumber: agree = model dan data sepakat; data = dari data/kata kunci saja; model = hanya model; "
              "conflict = model berbeda dengan data (nilai data dipakai); fallback = model gagal, nilai data dipakai."]
    return "\n".join(lines) + "\n"


def understand_task(data_dir, context_paths, out_dir, client=None, name=None, use_ocr=True, refresh=False,
                    progress=None):
    say = progress or (lambda *_: None)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    say("1. peta tabel")
    dm, cached = load_or_build_data_map(data_dir, out, refresh=refresh, progress=say)
    if cached:
        say("   (pakai data_map.json yang sudah ada; --refresh untuk memindai ulang)")
    plan = join_plan(dm)
    _write_json(out / "join_plan.json", plan)
    say("2. baca konteks")
    docs = read_contexts(context_paths, use_ocr=use_ocr) if context_paths else []
    text = "\n\n".join(d.text for d in docs)
    ctx_path = out / "context.md"
    if docs and not (len(docs) == 1 and Path(docs[0].source).resolve() == ctx_path.resolve()):
        ctx_path.write_text(text, encoding="utf-8")
    say("3. tafsirkan task")
    target = dm.target_columns[0] if dm.target_columns else None
    tv = target_values(dm, target)
    sv = submission_values(dm)
    interp = interpret_task(client, text, dm, tv, sv, progress=say)
    # the model may pick another target than the data guess: reload classes for it
    chosen = interp["fields"].get("target_column", {}).get("value")
    if chosen and chosen != target:
        interp = interpret_task(client, text, dm, target_values(dm, chosen), sv, progress=say)
    _write_json(out / "task_interpretation.json", interp)
    review = needs_review(interp)
    title = name or Path(data_dir).name
    spec = to_competition_spec(title, dm, plan, interp, [d.source for d in docs], text)
    _write_json(out / "competition_spec.json", spec.to_dict())
    (out / "task_report.md").write_text(report_markdown(title, dm, plan, interp, docs, review), encoding="utf-8")
    return {"out_dir": str(out), "spec": spec.to_dict(), "needs_review": review,
            "context_warnings": [w for d in docs for w in d.warnings], "data_map_cached": cached}
