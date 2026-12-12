"""One-stop knowledge status (Stage 16, Phase 16.6 close-out).

``knowledge_status`` puts the Stage 16 pieces side by side, reading only:
the graph (Phase 16.1: verifies, counts, open ends of Phase 16.5) and, when a
vault is given, the vault record (Phase 16.2), your notes (Phase 16.3: how
many notes hold your text, how many are in conflict, what a sync would do)
and the vault guard (Phase 16.4). ``render_status`` prints it as text.

Nothing is written, run or uploaded; your note text is never part of the
status (only counts), and Graphify is not involved.
"""

from src.knowledge_management import graph as kg
from src.knowledge_management import guard as kgd
from src.knowledge_management import notes as kn
from src.knowledge_management import query as kq
from src.knowledge_management import vault as kv

PHASE_16_6 = "16.6"
STATUS_SCHEMA = "aica-knowledge-status/1"
OPEN_ENDS = ("runs_without_predictions", "predictions_not_submitted", "submissions_not_scored", "stale_links", "unlinked")


def knowledge_status(graph, vault=None):
    """The status dict. ``graph`` is a graph dict (``read_graph``); ``vault`` an optional vault folder."""
    problems = kg.check_graph(graph)
    status = {"schema": STATUS_SCHEMA, "phase": PHASE_16_6, "graph": {"ok": not problems, "problems": problems[:5],
                                                                      "graph_sha256": graph.get("graph_sha256")},
              "vault": None, "next_steps": []}
    if problems:
        status["next_steps"].append("rebuild the graph with 'build' (it does not verify)")
        return status
    info = kq.insights(graph)
    status["graph"].update({"counts": info["counts"], "edges": info["edges"], "tags": len(info["tags"]),
                            "open_ends": {k: len(info[k]) for k in OPEN_ENDS},
                            "best_scores": {m: rows[0]["score"] for m, rows in info["best_scores"].items()},
                            "unresolved": info["unresolved"], "dropped": info["dropped"]})
    if vault is None:
        status["next_steps"].append("write a vault with 'vault' to read and annotate the items in Obsidian")
        return status
    row = {"folder_ok": True}
    try:
        verify = kv.verify_vault(vault)
        notes = kn.read_vault_notes(vault)
        plan = kn.plan_sync(graph, vault)
    except kg.GraphError as error:
        row = {"folder_ok": False, "problem": str(error).replace(str(vault), "<vault>")[:200]}
        guard = kgd.check_vault(vault, graph)
        row["guard"] = {"verdict": guard["verdict"], "counts": guard["counts"]}
        status["vault"] = row
        status["next_steps"].append("the vault cannot be used: write a new one with 'vault'")
        return status
    guard = kgd.check_vault(vault, graph)
    by_check = {}
    for f in guard["findings"]:
        by_check[f["check"]] = by_check.get(f["check"], 0) + 1
    row.update({
        "recorded_graph": (verify["graph_sha256"] or "")[:16],
        "stale": verify["graph_sha256"] != graph["graph_sha256"],
        "missing": len(verify["missing"]), "edited": len(verify["edited"]), "extra": len(verify["extra"]),
        "notes": len(notes["notes"]), "with_your_text": notes["with_text"], "conflicts": notes["conflicts"],
        "sync": {k: v for k, v in plan["counts"].items() if v},
        "guard": {"verdict": guard["verdict"], "counts": guard["counts"], "by_check": dict(sorted(by_check.items()))},
    })
    status["vault"] = row
    if row["stale"] or plan["counts"]["update"] or plan["counts"]["create"] or plan["counts"]["restore"]:
        status["next_steps"].append("run 'sync' to see the plan, then 'sync --apply' (your notes are kept)")
    if row["conflicts"] or plan["counts"]["conflict"]:
        status["next_steps"].append("fix the conflicts listed by 'sync' (move your text below '## My notes', or --reset)")
    if guard["verdict"] == kgd.VERDICT_FAIL:
        status["next_steps"].append("run 'guard' and fix every FAIL before you share the vault or prepare Graphify input")
    if not status["next_steps"]:
        status["next_steps"].append("nothing to do; 'graphify-prepare' writes an input folder if you want Graphify")
    return status


def render_status(status):
    """The status as plain text lines (ASCII)."""
    g = status["graph"]
    lines = ["Knowledge status (Stage 16)", ""]
    if not g["ok"]:
        lines.append("graph: does NOT verify: " + "; ".join(g["problems"][:2]))
    else:
        lines.append(f"graph {g['graph_sha256'][:16]}: " + (", ".join(f"{v} {k}" for k, v in g["counts"].items()) or "empty")
                     + f"; {g['edges']} link(s), {g['tags']} tag(s)")
        lines.append("open ends: " + ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in g["open_ends"].items()))
        if g["best_scores"]:
            lines.append("best public score: " + ", ".join(f"{m} {s}" for m, s in g["best_scores"].items()))
    v = status["vault"]
    if v is not None:
        if not v["folder_ok"]:
            lines.append(f"vault: cannot be used ({v['problem']}); guard {v['guard']['verdict']}")
        else:
            lines.append(f"vault: {v['notes']} note(s), {v['with_your_text']} with your text, {v['conflicts']} conflict(s); "
                         f"{v['missing']} missing, {v['extra']} extra; " + ("OLDER than the graph" if v["stale"] else "up to date"))
            lines.append("sync would: " + (", ".join(f"{k} {n}" for k, n in v["sync"].items()) or "nothing"))
            lines.append(f"guard: {v['guard']['verdict']} ({v['guard']['counts']['FAIL']} FAIL, {v['guard']['counts']['WARN']} WARN"
                         + (": " + ", ".join(f"{k} {n}" for k, n in v["guard"]["by_check"].items()) if v["guard"]["by_check"] else "")
                         + ")")
    lines += ["", "next:"] + [f"- {step}" for step in status["next_steps"]]
    lines.append("Nothing was changed.")
    return "\n".join(lines)
