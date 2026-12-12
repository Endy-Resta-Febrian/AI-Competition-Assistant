"""Phase 18.1: read-only project state for the user interface."""

import os
import re

UI_SCHEMA = "aica-ui-1"
PHASE_18_1 = "18.1"


class UiError(Exception):
    """A readable problem (bad folder, bad argument)."""


# (stage number, package folder under src that shows the stage is installed; "" = not checkable)
STAGE_PACKAGES = {
    1: "core", 2: "technical_evaluation", 3: "dataset", 4: "features", 5: "vision",
    6: "nlp", 7: "audio", 8: "video", 9: "multimodal", 10: "model_discovery",
    11: "model_recommendation", 12: "model_installation", 13: "shared_training",
    14: "prediction_submission", 15: "experiment_management", 16: "knowledge_management",
    17: "cross_testing", 18: "ui",
}
_ROW = re.compile(r"^\|\s*(\d+)\s*\|\s*(.+?)\s*\|\s*([A-Z ]+?)\s*\|\s*$")


def default_repo_root():
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _read_text(path):
    with open(path, encoding="utf-8-sig", errors="replace", newline="") as fh:
        return fh.read().replace("\r\n", "\n")


def parse_roadmap(text):
    """Return [{stage, name, status}] from the roadmap table (never raises on junk)."""
    rows = []
    for line in str(text).split("\n"):
        m = _ROW.match(line.strip())
        if m:
            rows.append({"stage": int(m.group(1)), "name": m.group(2), "status": m.group(3).strip()})
    return rows


def project_overview(repo_root=None):
    """Read-only overview: stages (roadmap status + installed package), counts, next stage."""
    root = os.path.abspath(repo_root or default_repo_root())
    if not os.path.isdir(root):
        raise UiError("repository folder not found")
    roadmap_path = os.path.join(root, "docs", "ROADMAP.md")
    rows = parse_roadmap(_read_text(roadmap_path)) if os.path.isfile(roadmap_path) else []
    by_stage = {r["stage"]: r for r in rows}
    stages = []
    for n in sorted(set(by_stage) | set(STAGE_PACKAGES)):
        pkg = STAGE_PACKAGES.get(n, "")
        row = by_stage.get(n, {})
        stages.append({
            "stage": n,
            "name": row.get("name", ""),
            "status": row.get("status", "UNKNOWN"),
            "package": pkg,
            "installed": bool(pkg) and os.path.isdir(os.path.join(root, "src", pkg)),
        })
    ready = [s["stage"] for s in stages if s["status"] == "READY"]
    pending = [s for s in stages if s["status"] != "READY"]
    return {
        "schema": UI_SCHEMA,
        "phase": PHASE_18_1,
        "roadmap_found": bool(rows),
        "stages": stages,
        "ready_count": len(ready),
        "total": len(stages),
        "next_stage": pending[0]["stage"] if pending else None,
        "tests_files": (len([f for f in os.listdir(os.path.join(root, "tests")) if f.startswith("test_") and f.endswith(".py")])
                        if os.path.isdir(os.path.join(root, "tests")) else 0),
    }


def render_overview_text(ov):
    lines = [f"AI Competition Assistant - overview (UI phase {ov['phase']})",
             f"Stages READY: {ov['ready_count']} of {ov['total']}"
             + ("" if ov["roadmap_found"] else "   (docs/ROADMAP.md not found)")]
    for s in ov["stages"]:
        mark = "installed" if s["installed"] else "not installed"
        lines.append(f"  {s['stage']:>2}  {s['status']:<12} {mark:<14} {s['name']}")
    if ov["next_stage"] is not None:
        lines.append(f"Next stage not READY: {ov['next_stage']}")
    return "\n".join(lines)
