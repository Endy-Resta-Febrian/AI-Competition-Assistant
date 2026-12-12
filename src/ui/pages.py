"""Phase 18.1: HTML rendering (escaped, no scripts, no external resources)."""

import html
import json

CSS = ("body{font-family:system-ui,sans-serif;margin:2rem;color:#1b1f23}"
       "table{border-collapse:collapse}td,th{border:1px solid #d0d7de;padding:.35rem .7rem;text-align:left}"
       "th{background:#f6f8fa}.READY{color:#116329;font-weight:600}.NEXT,.IN{color:#9a6700;font-weight:600}"
       ".PENDING,.UNKNOWN{color:#57606a}nav a{margin-right:1rem}.note{color:#57606a}")


def _e(value):
    return html.escape(str(value), quote=True)


def page(title, body):
    return ("<!DOCTYPE html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
            "<meta http-equiv=\"Content-Security-Policy\" content=\"default-src 'none'; style-src 'unsafe-inline'\">"
            f"<title>{_e(title)}</title><style>{CSS}</style></head><body>"
            "<nav><a href=\"/\">Dashboard</a><a href=\"/datasets\">Datasets</a><a href=\"/competitions\">Competitions</a><a href=\"/models\">Models</a><a href=\"/runs\">Runs</a><a href=\"/experiments\">Experiments</a><a href=\"/knowledge\">Knowledge</a><a href=\"/crosstest\">Cross-tests</a><a href=\"/api/overview\">JSON</a></nav>"
            f"{body}</body></html>\n")


def render_dashboard(ov):
    rows = []
    for s in ov["stages"]:
        cls = _e(s["status"].split()[0]) if s["status"] else "UNKNOWN"
        rows.append(f"<tr><td>{_e(s['stage'])}</td><td>{_e(s['name'])}</td>"
                    f"<td class=\"{cls}\">{_e(s['status'])}</td>"
                    f"<td>{'yes' if s['installed'] else 'no'}</td></tr>")
    note = "" if ov["roadmap_found"] else "<p class=\"note\">docs/ROADMAP.md was not found.</p>"
    nxt = "" if ov["next_stage"] is None else f"<p>Next stage not READY: {_e(ov['next_stage'])}</p>"
    body = (f"<h1>AI Competition Assistant</h1><p class=\"note\">Local read-only interface, phase {_e(ov['phase'])}.</p>"
            f"<p>Stages READY: {_e(ov['ready_count'])} of {_e(ov['total'])}</p>{note}"
            "<table><tr><th>Stage</th><th>Name</th><th>Status</th><th>Installed</th></tr>"
            + "".join(rows) + f"</table>{nxt}")
    return page("AI Competition Assistant", body)


def _table(headers, rows):
    head = "".join(f"<th>{_e(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows)
    return f"<table><tr>{head}</tr>{body}</table>"


def _q(path):
    from urllib.parse import quote
    return quote(path, safe="/")


def render_datasets(listing):
    rows = [[f"<a href=\"/datasets/view?path={_q(f['path'])}\">{_e(f['path'])}</a>", _e(f["bytes"])] for f in listing["files"]]
    note = "" if listing["files"] else "<p class=\"note\">No CSV file found in the data folder.</p>"
    extra = ""
    if listing["skipped_links"]:
        extra += f"<p class=\"note\">Skipped (link leaves the folder): {_e(', '.join(listing['skipped_links']))}</p>"
    if listing["truncated"]:
        extra += "<p class=\"note\">Only the first files are listed.</p>"
    body = ("<h1>Datasets</h1><p class=\"note\">Read only. Only column names, counts and checks are shown, never a cell value.</p>"
            f"<p><a href=\"/datasets/sweep\">Run the compatibility sweep on all files</a></p>{note}"
            + (_table(["File", "Bytes"], rows) if rows else "") + extra)
    return page("Datasets", body)


def _checks_table(checks):
    return _table(["Check", "Status", "Detail"], [[_e(c["check"]), f"<span class=\"{_e(c['status'])}\">{_e(c['status'])}</span>", _e(c["detail"])] for c in checks])


def render_dataset_detail(rec):
    facts = ""
    if "rows" in rec:
        target = rec.get("target", {})
        facts = ("<ul>" + f"<li>Rows: {_e(rec['rows'])}, columns: {_e(rec['columns'])}</li>"
                 f"<li>Modality: {_e(rec.get('modality'))}</li>"
                 f"<li>Delimiter: {_e(rec['delimiter'])}, encoding: {_e(rec['encoding'])}</li>"
                 f"<li>Target: {_e(target.get('column'))}, task: {_e(target.get('task'))} ({_e(target.get('status'))})</li></ul>")
    body = (f"<h1>{_e(rec['path'])}</h1><p>Status: <span class=\"{_e(rec['status'])}\">{_e(rec['status'])}</span></p>"
            f"{facts}{_checks_table(rec['checks'])}<p><a href=\"/datasets\">Back to datasets</a></p>")
    return page(rec["path"], body)


def render_sweep_page(report):
    rows = [[f"<a href=\"/datasets/view?path={_q(r['path'])}\">{_e(r['path'])}</a>", f"<span class=\"{_e(r['status'])}\">{_e(r['status'])}</span>",
             _e(r.get("modality", "")), _e(r.get("rows", "")), _e((r.get("target") or {}).get("task") or "")] for r in report["datasets"]]
    body = (f"<h1>Dataset sweep: {_e(report['verdict'])}</h1><p class=\"note\">{_e(report['note'])}</p>"
            + (_table(["File", "Status", "Modality", "Rows", "Task"], rows) if rows else "<p>No CSV file found.</p>")
            + "<p><a href=\"/datasets\">Back to datasets</a></p>")
    return page("Dataset sweep", body)


def render_competitions(data):
    if not data["competitions"]:
        return page("Competitions", "<h1>Competitions</h1><p class=\"note\">No file in config/competitions.</p>")
    parts = ["<h1>Competitions</h1>"]
    for c in data["competitions"]:
        if "error" in c:
            parts.append(f"<h2>{_e(c['file'])}</h2><p>{_e(c['error'])}</p>")
            continue
        facts = "".join(f"<li>{_e(k)}: {_e(c[k])}</li>" for k in COMPETITION_KEYS_ORDER if k in c)
        parts.append(f"<h2>{_e(c['name'] or c['file'])}</h2><p class=\"note\">{_e(c['description'])}</p><ul>{facts}"
                     f"<li>constraints: {_e(c['constraints'])}, issues: {_e(c['issues'])}</li></ul>")
    return page("Competitions", "".join(parts))


def render_models_index():
    body = ("<h1>Models</h1><p class=\"note\">Read only. Nothing is downloaded, installed or removed.</p><ul>"
            "<li><a href=\"/models/families\">Model families and baselines</a> (add ?modality=tabular&amp;task=classification&amp;data_size=small)</li>"
            "<li><a href=\"/models/installed\">Installed models</a></li>"
            "<li><a href=\"/models/hardware\">This machine's hardware</a></li></ul>")
    return page("Models", body)


def render_families(data):
    rows = [[_e(f["family"]), _e(f["modality"]), _e(", ".join(f["tasks"])), _e(f"{f['params_m'][0]} - {f['params_m'][1]} M"),
             _e(f["speed"]), _e(", ".join(f["data_sizes"])), _e("; ".join(f["strengths"])), _e("; ".join(f["weaknesses"]))]
            for f in data["families"]]
    parts = ["<h1>Model families</h1>"]
    parts.append(_table(["Family", "Modality", "Tasks", "Parameters", "Speed", "Data sizes", "Strengths", "Weaknesses"], rows)
                 if rows else "<p class=\"note\">No family matches.</p>")
    if data["baselines"]:
        brow = [[_e(b.get("name", "")), _e(b.get("baseline_id", "")), _e(b.get("note", ""))] for b in data["baselines"]]
        parts.append("<h2>Baselines</h2>" + _table(["Name", "Id", "Note"], brow))
    return page("Model families", "".join(parts) + "<p><a href=\"/models\">Back to models</a></p>")


def render_installed(data):
    if not data["models_dir_found"]:
        return page("Installed models", "<h1>Installed models</h1><p class=\"note\">No models folder found.</p>")
    rows = [[f"<a href=\"/models/check?key={_q(m['key'])}\">{_e(m['key'])}</a>", _e(m["source"]), _e(m["format"]), _e(m["total_gb"]),
             _e(m["license"]), _e(m["registered_at"])] for m in data["models"]]
    u = data["usage"]
    usage = (f"<p>Registered: {_e(u['registered_gb'])} GB; partial downloads: {_e(u['partial_downloads'])} ({_e(u['leftover_gb'])} GB); "
             f"orphan folders: {_e(u['orphan_folders'])} ({_e(u['orphan_gb'])} GB); missing folders: {_e(', '.join(u['missing_folders']) or 'none')}</p>")
    body = ("<h1>Installed models</h1>" + usage + (_table(["Key", "Source", "Format", "GB", "License", "Registered"], rows) if rows
            else "<p class=\"note\">No model is registered.</p>")
            + "<p class=\"note\">Opening a key re-hashes that model's files (can take a while for large models).</p>")
    return page("Installed models", body)


def render_model_check(data):
    status = "PASS" if data["ok"] else "FAIL"
    items = "".join(f"<li>{_e(p)}</li>" for p in data["problems"])
    return page("Model check", f"<h1>{_e(data['key'])}</h1><p>Files: <span class=\"{status}\">{'unchanged' if data['ok'] else 'problems'}</span></p>"
                f"<ul>{items}</ul><p><a href=\"/models/installed\">Back</a></p>")


def render_hardware(hw):
    gpus = "".join(f"<li>{_e(g)}</li>" for g in hw["gpus"]) or "<li>none detected</li>"
    notes = "".join(f"<li>{_e(n)}</li>" for n in hw["notes"])
    body = (f"<h1>Hardware</h1><ul><li>CPU cores: {_e(hw['cpu_logical_cores'])}</li><li>RAM GB: {_e(hw['ram_gb'])}</li>"
            f"<li>Free disk GB: {_e(hw['disk_free_gb'])}</li><li>GPUs:<ul>{gpus}</ul></li></ul><h2>Notes</h2><ul>{notes}</ul>"
            "<p><a href=\"/models\">Back to models</a></p>")
    return page("Hardware", body)


def _job_row(j):
    return [f"<a href=\"/runs/view?id={_q(j['id'])}\">{_e(j['id'])}</a>", _e(j["kind"]), f"<span class=\"{_e(j['status'])}\">{_e(j['status'])}</span>",
            _e(j["started"]), _e(j.get("finished") or "")]


def _field(name, label, kind, jobs):
    if kind == "check":
        return f"<p><label><input type=\"checkbox\" name=\"{_e(name)}\" value=\"1\"> {_e(label)}</label></p>"
    if kind.startswith("job:"):
        want = kind[4:]
        opts = "".join(f"<option value=\"{_e(j['id'])}\">{_e(j['id'])}</option>" for j in jobs if j["kind"] == want and j["status"] == "done")
        return f"<p><label>{_e(label)} <select name=\"{_e(name)}\">{opts}</select></label></p>"
    return f"<p><label>{_e(label)} <input type=\"text\" name=\"{_e(name)}\"></label></p>"


def render_runs(jobs, kinds, allow_run, token):
    rows = [_job_row(j) for j in jobs]
    table = _table(["Job", "Kind", "Status", "Started", "Finished"], rows) if rows else "<p class=\"note\">No job yet.</p>"
    if not allow_run:
        forms = "<p class=\"note\">Starting jobs is off. Start the server with --allow-run to enable it.</p>"
    else:
        forms = ""
        for kind, spec in kinds.items():
            fields = "".join(_field(n, l, t, jobs) for n, l, t in spec.get("fields", []))
            forms += (f"<form method=\"post\" action=\"/runs/start\"><h3>{_e(spec['label'])}</h3>"
                      f"<input type=\"hidden\" name=\"token\" value=\"{_e(token)}\"><input type=\"hidden\" name=\"kind\" value=\"{_e(kind)}\">"
                      f"{fields}<button type=\"submit\">Start</button></form>")
    return page("Runs", "<h1>Runs</h1><p class=\"note\">Each job writes only into its own new folder under the runs folder. One job at a time.</p>"
                + forms + "<h2>Jobs</h2>" + table)


def render_run_detail(job, log, allow_run, token):
    facts = "".join(f"<li>{_e(k)}: {_e(job.get(k))}</li>" for k in ("kind", "status", "started", "finished", "exit_code", "error") if job.get(k) is not None)
    cancel = ""
    if allow_run and job["status"] == "running":
        cancel = (f"<form method=\"post\" action=\"/runs/cancel\"><input type=\"hidden\" name=\"token\" value=\"{_e(token)}\">"
                  f"<input type=\"hidden\" name=\"id\" value=\"{_e(job['id'])}\"><button type=\"submit\">Cancel</button></form>")
    return page(job["id"], f"<h1>{_e(job['id'])}</h1><ul>{facts}</ul><p>Command: <code>{_e(' '.join(job['command']))}</code></p>{cancel}"
                f"<h2>Log (last part)</h2><pre>{_e(log or '')}</pre><p><a href=\"/runs\">Back to runs</a></p>")


def _not_set(title, option):
    return page(title, f"<h1>{_e(title)}</h1><p class=\"note\">Not set. Start the server with {_e(option)} FOLDER.</p>")


def render_experiments(data):
    if not data["configured"]:
        return _not_set("Experiments", "--registry")
    if not data["found"]:
        return page("Experiments", "<h1>Experiments</h1><p class=\"note\">The registry folder was not found.</p>")
    state = "chain verifies" if data["ok"] else "PROBLEMS: " + "; ".join(data["problems"])
    rows = [[f"<a href=\"/experiments/view?id={_q(i['id'])}\">{_e(i['id'])}</a>", _e(i["kind"]), _e(i["status"]), _e(", ".join(i["tags"]))] for i in data["items"]]
    return page("Experiments", f"<h1>Experiments</h1><p>Registry: <span class=\"{'PASS' if data['ok'] else 'FAIL'}\">{_e(state)}</span>; {_e(data['total'])} item(s)</p>"
                + (_table(["Item", "Kind", "Status", "Tags"], rows) if rows else "<p class=\"note\">No item.</p>"))


def render_experiment_item(data):
    note = "<p class=\"note\">Shortened.</p>" if data["truncated"] else ""
    return page(data["id"], f"<h1>{_e(data['id'])}</h1>{note}<pre>{_e(data['json'])}</pre><p><a href=\"/experiments\">Back</a></p>")


def render_knowledge(data, found=None):
    if not data["configured"]:
        return _not_set("Knowledge", "--graph")
    st = data["status"]
    g = st["graph"]
    parts = [f"<h1>Knowledge</h1><p>Graph: <span class=\"{'PASS' if g['ok'] else 'FAIL'}\">{'ok' if g['ok'] else 'problems'}</span></p>"]
    if g.get("counts"):
        parts.append("<h2>Counts</h2>" + _table(["Kind", "Number"], [[_e(k), _e(v)] for k, v in sorted(g["counts"].items())]))
    if st.get("vault"):
        v = st["vault"]
        parts.append("<h2>Vault</h2><ul>" + "".join(f"<li>{_e(k)}: {_e(v[k])}</li>" for k in ("folder_ok", "stale", "missing", "edited", "extra", "notes", "conflicts") if k in v)
                     + (f"<li>guard: {_e(v['guard']['verdict'])}</li>" if v.get("guard") else "") + "</ul>")
    parts.append("<h2>Next steps</h2><ul>" + "".join(f"<li>{_e(s)}</li>" for s in st["next_steps"]) + "</ul>")
    parts.append("<form method=\"get\" action=\"/knowledge/find\"><label>Text <input type=\"text\" name=\"text\"></label> <label>Kind <input type=\"text\" name=\"kind\"></label> "
                 "<label>Tag <input type=\"text\" name=\"tag\"></label> <button type=\"submit\">Find</button></form>")
    return page("Knowledge", "".join(parts))


def render_knowledge_find(data):
    if not data["configured"]:
        return _not_set("Knowledge", "--graph")
    rows = [[_e(r.get("id")), _e(r.get("kind")), _e(r.get("title")), _e(", ".join(r.get("tags") or []))] for r in data["rows"]]
    return page("Knowledge search", f"<h1>Search</h1><p>{_e(data['total'])} match(es)</p>" + (_table(["Id", "Kind", "Title", "Tags"], rows) if rows else "")
                + "<p><a href=\"/knowledge\">Back</a></p>")


def _matrix_table(cells, modalities, tasks):
    rows = [[_e(m)] + [f"<span class=\"{_e(cells[m][t])}\">{_e(cells[m][t])}</span>" for t in tasks] for m in modalities]
    return _table(["Modality"] + list(tasks), rows)


def render_crosstest(data):
    cov = data["coverage"]
    counts = [[_e(m)] + [_e(cov["matrix"][m][t]) for t in data["tasks"]] for m in data["modalities"]]
    runs = [[f"<a href=\"/crosstest/matrix?job={_q(r['id'])}\">{_e(r['id'])}</a>", _e(r["status"]), _e(r["started"])] for r in data["runs"]]
    body = ("<h1>Cross-tests</h1><h2>Scenario catalog (scenarios per modality and task)</h2>" + _table(["Modality"] + list(data["tasks"]), counts)
            + "<h2>Runs from the UI</h2>" + (_table(["Job", "Status", "Started"], runs) if runs else "<p class=\"note\">No finished run yet. Start one on the Runs page (needs --allow-run).</p>")
            + ("<form method=\"get\" action=\"/crosstest/compare\"><label>Base <input type=\"text\" name=\"base\"></label> <label>Other <input type=\"text\" name=\"other\"></label> "
               "<button type=\"submit\">Compare</button></form>" if len(runs) > 1 else ""))
    return page("Cross-tests", body)


def render_crosstest_matrix(data):
    m = data["matrix"]
    edge = [[_e(k), f"<span class=\"{_e(v['status'])}\">{_e(v['status'])}</span>", _e(len(v["tested"])), _e(len(v["scenarios"]))] for k, v in m["edge_cases"].items() if v["status"] != "none"]
    untested = f"<p class=\"note\">Not in this run: {_e(', '.join(m['untested_scenarios']))}</p>" if m["untested_scenarios"] else ""
    return page("Cross-test matrix", f"<h1>{_e(data['job'])}</h1><p>Verdict: {_e(data['verdict'])}; totals: {_e(json.dumps(data['totals']))}</p>"
                + _matrix_table(m["cells"], data["modalities"], data["tasks"]) + "<h2>Edge cases</h2>"
                + _table(["Case", "Status", "Tested", "Scenarios"], edge) + untested + "<p><a href=\"/crosstest\">Back</a></p>")


def render_crosstest_compare(data):
    c = data["compare"]
    rows = [[_e(r["scenario"]), _e(r["step"]), _e(r["before"]), _e(r["after"])] for r in c["status_changes"]]
    return page("Cross-test compare", f"<h1>{_e(data['base'])} vs {_e(data['other'])}</h1><p>Verdict: <b>{_e(c['verdict'])}</b>; same fixtures: {_e(c['same_fixtures'])}; "
                f"same result: {_e(c['same_result'])}; regressions: {_e(len(c['regressions']))}; improvements: {_e(len(c['improvements']))}</p>"
                + (_table(["Scenario", "Step", "Before", "After"], rows) if rows else "<p class=\"note\">No status change.</p>") + "<p><a href=\"/crosstest\">Back</a></p>")


COMPETITION_KEYS_ORDER = ("task_type", "target_column", "id_column", "evaluation_metric", "metric_direction",
                          "audit_fraction", "prediction_column")
