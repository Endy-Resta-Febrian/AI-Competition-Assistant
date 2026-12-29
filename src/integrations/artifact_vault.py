"""Phase 20.2: a vault of your own work, scanned from the artifacts folders (no Stage 15 registry needed).

Reads run_metadata.json / validation_summary.json / training_history.json, other small JSON files, and file lists
(name, size, date; CSV: column names and row count only, never values) under the configured artifact roots, and writes
one Obsidian note per folder plus an index with a run comparison table.

Safety: writes only into its own vault folder (``artifact_vault_dir``), which must be new/empty or carry this tool's marker.
Each note has a managed block (between two marker comments) that is regenerated; everything else, including your
"## My notes", is never touched. A note whose markers you edited away is left alone and counted as a conflict. Nothing is
deleted. Absolute paths and model weights are never copied (weights are listed by name and size only). No network.
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

MARKER_FILE = ".aica-artifact-vault.json"
START, END = "<!-- aica:managed:start -->", "<!-- aica:managed:end -->"
NOTES_DIR = "Artifacts"
INDEX = "Artifacts Index.md"
INTERESTING = {".json", ".csv", ".md", ".txt", ".pt", ".pth", ".pkl", ".joblib", ".npy", ".onnx", ".log", ".yaml", ".yml", ".ckpt"}
SKIP_DIRS = {"__pycache__", ".git", "knowledge", "venv", ".venv", "node_modules"}
MAX_DEPTH, MAX_FILES, MAX_JSON = 8, 5000, 1_000_000
RUN_KEYS = ["run_id", "model_id", "task_type", "status", "initialization", "pretrained", "device", "gpu_name", "image_size",
            "batch_size", "max_epochs", "learning_rate", "weight_decay", "early_stopping_patience", "seed", "train_images",
            "validation_images", "test_images", "training_seconds", "best_epoch", "best_validation_loss"]
METRIC_KEYS = ["evaluation_split", "sample_count", "accuracy", "macro_f1", "balanced_accuracy"]
PATHISH = re.compile(r"^[A-Za-z]:[\\/]|^[\\/]|\\\\")


def _num(v):
    return f"{v:.4f}" if isinstance(v, float) else str(v)


def _clean_scalar(v):
    if isinstance(v, bool) or isinstance(v, (int, float)):
        return _num(v)
    if isinstance(v, str) and len(v) <= 80 and not PATHISH.search(v) and "\n" not in v:
        return v
    return None


def _read_json(p: Path):
    try:
        if p.stat().st_size > MAX_JSON:
            return None
        return json.loads(p.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None


def _csv_info(p: Path) -> str:
    try:
        size = p.stat().st_size
        with open(p, "rb") as fh:
            head = fh.readline().decode("utf-8-sig", errors="replace").strip()
            if size > 200_000_000:
                return f"columns: {head[:200]} (rows not counted: file is large)"
            rows = sum(1 for _ in fh)
        return f"columns: {head[:200]}; rows: {rows}"
    except OSError:
        return ""


def _size(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024


def _date(ts: float) -> str:
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(ts))


def _expand(root: Path, rel_root: str) -> list[str]:
    """The folders that match a root such as artifacts/*/task*; a plain root stays as it is."""
    if "*" not in rel_root:
        return [rel_root]
    return sorted(p.relative_to(root).as_posix() for p in Path(root).glob(rel_root) if p.is_dir())


def scan(root: Path, roots: list[str]) -> list[dict]:
    """Return one record per folder that directly holds files of interest. Reads only."""
    out, count = [], 0
    for rel_root in roots:
        base = (Path(root) / rel_root)
        if not base.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(base):
            depth = len(Path(dirpath).relative_to(base).parts)
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS] if depth < MAX_DEPTH else []
            files = sorted(f for f in filenames if Path(f).suffix.lower() in INTERESTING)
            if not files:
                continue
            count += len(files)
            if count > MAX_FILES:
                return out
            d = Path(dirpath)
            out.append({"rel": d.relative_to(root).as_posix(), "dir": d, "files": files})
    return out


def _slug(rel: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", rel.replace("/", "__")).strip("_")[:150] or "root"


def render_folder(rec: dict, links: list[str] | None = None) -> tuple[str, dict]:
    """Managed text for one folder, plus a summary row for the index."""
    d, files = rec["dir"], rec["files"]
    lines, summary = (["## Links", ""] + links + [""]) if links else [], {"kind": "folder"}
    meta = _read_json(d / "run_metadata.json") if "run_metadata.json" in files else None
    if isinstance(meta, dict):
        summary["kind"] = "run"
        lines += ["## Run", "", "| field | value |", "|---|---|"]
        for k in RUN_KEYS:
            if k in meta and _clean_scalar(meta[k]) is not None:
                lines.append(f"| {k} | {_clean_scalar(meta[k])} |")
        classes = meta.get("class_mapping")
        if isinstance(classes, dict):
            lines.append("| classes | " + ", ".join(str(k) for k in classes) + " |")
        summary.update(model=meta.get("model_id"), status=meta.get("status"))
        lines.append("")
    val = _read_json(d / "validation_summary.json") if "validation_summary.json" in files else None
    if isinstance(val, dict):
        lines += ["## Validation", "", "| metric | value |", "|---|---|"]
        for k in METRIC_KEYS:
            if k in val and _clean_scalar(val[k]) is not None:
                lines.append(f"| {k} | {_clean_scalar(val[k])} |")
        per = val.get("per_class_metrics")
        if isinstance(per, dict):
            lines += ["", "| class | support | recall |", "|---|---|---|"]
            for name, row in per.items():
                if isinstance(row, dict):
                    lines.append(f"| {name} | {_num(row.get('support', ''))} | {_num(row.get('recall', ''))} |")
        summary.update(accuracy=val.get("accuracy"), macro_f1=val.get("macro_f1"))
        lines.append("")
    hist = _read_json(d / "training_history.json") if "training_history.json" in files else None
    if isinstance(hist, list) and hist and all(isinstance(h, dict) for h in hist):
        vm = [h["validation_metric"] for h in hist if isinstance(h.get("validation_metric"), (int, float))]
        lines += ["## Training history", "", f"- epochs logged: {len(hist)}"]
        if vm:
            lines.append(f"- validation_metric: first {_num(vm[0])}, lowest {_num(min(vm))}, last {_num(vm[-1])}")
        lines.append("")
    other = [f for f in files if f.endswith(".json") and f not in ("run_metadata.json", "validation_summary.json", "training_history.json", "run_metadata_initial.json")]
    for f in other[:6]:
        data = _read_json(d / f)
        if isinstance(data, dict):
            rows = [(k, _clean_scalar(v)) for k, v in data.items() if _clean_scalar(v) is not None][:20]
            if rows:
                lines += [f"## {f}", "", "| key | value |", "|---|---|"] + [f"| {k} | {v} |" for k, v in rows] + [""]
    lines += ["## Files", "", "| file | size | modified | note |", "|---|---|---|---|"]
    latest = 0.0
    for f in files:
        p = d / f
        try:
            st = p.stat()
        except OSError:
            continue
        latest = max(latest, st.st_mtime)
        note = _csv_info(p) if f.endswith(".csv") else ("model weights (not copied)" if Path(f).suffix.lower() in (".pt", ".pth", ".ckpt", ".onnx", ".pkl", ".joblib") else "")
        if f.endswith(".csv") and summary["kind"] == "folder" and "submission" in rec["rel"].lower():
            summary["kind"] = "submission"
        lines.append(f"| {f} | {_size(st.st_size)} | {_date(st.st_mtime)} | {note} |")
    summary["modified"] = _date(latest) if latest else ""
    return "\n".join(lines).rstrip() + "\n", summary


def _stems(records: list[dict]) -> dict:
    """Short, unique note names: folder name, else parent/name, else the full path."""
    out, names = {}, {}
    for r in records:
        names.setdefault(Path(r["rel"]).name, []).append(r["rel"])
    for r in records:
        rel, n = r["rel"], Path(r["rel"]).name
        out[rel] = _slug(n) if len(names[n]) == 1 else _slug("/".join(Path(rel).parts[-2:]))
    seen = {}
    for rel, st in out.items():
        seen.setdefault(st, []).append(rel)
    for st, rels in seen.items():
        if len(rels) > 1:
            for rel in rels:
                out[rel] = _slug(rel)
    return out


def _parent(rel: str, by_rel: dict):
    parts = Path(rel).parts
    for k in range(len(parts) - 1, 0, -1):
        cand = "/".join(parts[:k])
        if cand in by_rel:
            return cand
    return None


def _drop_legacy(notes_dir: Path, old_stem: str, new_stem: str) -> int:
    """Phase 20.2 wrote notes named by the full path. Remove such a note only if it is a pure copy of generated text
    (nothing written under '## My notes'); otherwise keep it. Returns 1 when removed."""
    if old_stem == new_stem:
        return 0
    old = notes_dir / f"{old_stem}.md"
    try:
        text = old.read_text(encoding="utf-8")
    except OSError:
        return 0
    if END in text and not text.split("## My notes", 1)[-1].strip() and text.count(START) == 1:
        old.unlink()
        return 1
    return 0


def _frontmatter(rec, summary) -> str:
    return f"---\ntype: artifact-{summary['kind']}\nfolder: {rec['rel']}\naliases: [{Path(rec['rel']).name}]\nmodified: {summary['modified']}\nfiles: {len(rec['files'])}\ntags: [aica/artifact, aica/{summary['kind']}]\n---\n"


def _merge(path: Path, managed: str, head: str, title: str) -> str:
    """created | updated | unchanged | conflict. Only the block between the markers is ever rewritten."""
    block = f"{START}\n{managed}{END}"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"{head}# {title}\n\n{block}\n\n## My notes\n\n", encoding="utf-8", newline="\n")
        return "created"
    text = path.read_text(encoding="utf-8")
    if text.count(START) != 1 or text.count(END) != 1 or text.index(START) > text.index(END):
        return "conflict"
    i, j = text.index(START), text.index(END) + len(END)
    new = text[:i] + block + text[j:]
    if new == text:
        return "unchanged"
    tmp = path.with_suffix(".md.tmp")
    tmp.write_text(new, encoding="utf-8", newline="\n")
    os.replace(tmp, path)
    return "updated"


def refresh_artifacts(root: Path, vault_dir: Path, roots: list[str]) -> dict:
    root, vault = Path(root), Path(vault_dir)
    roots = [found for r in roots for found in _expand(root, r)]
    marker = vault / MARKER_FILE
    if vault.exists() and any(vault.iterdir()) and not marker.is_file():
        raise ValueError(f"{vault} is not empty and was not created by this tool; choose another folder")
    for r in roots:  # the vault must not sit inside what we scan
        base = (root / r).resolve()
        if vault.resolve() == base or base in vault.resolve().parents:
            raise ValueError("artifact_vault_dir must be outside the scanned folders")
    records = scan(root, roots)
    if not records:
        return {"status": "empty", "detail": "no artifact files found under " + ", ".join(roots)}
    vault.mkdir(parents=True, exist_ok=True)
    if not marker.is_file():
        marker.write_text(json.dumps({"tool": "aica-artifact-vault", "schema": 1}), encoding="utf-8")
    counts = {"created": 0, "updated": 0, "unchanged": 0, "conflict": 0}
    stems = _stems(records)
    by_rel = {r["rel"]: r for r in records}
    prepared = []
    for rec in records:
        prepared.append((rec, render_folder(rec, [])[1]))          # first pass: summaries (modified date) for ordering
    mod = {rec["rel"]: summ.get("modified", "") for rec, summ in prepared}
    siblings = {}
    for rec in records:
        siblings.setdefault(str(Path(rec["rel"]).parent), []).append(rec["rel"])
    for k in siblings:
        siblings[k].sort(key=lambda r: (mod[r], r))
    rows = []
    legacy = 0
    for rec in records:
        rel = rec["rel"]
        links = []
        parent = _parent(rel, by_rel)
        if parent:
            links.append(f"- Parent: [[{stems[parent]}|{Path(parent).name}]]")
        sib = siblings[str(Path(rel).parent)]
        i = sib.index(rel)
        if i > 0:
            links.append(f"- Previous: [[{stems[sib[i - 1]]}|{Path(sib[i - 1]).name}]]")
        if i + 1 < len(sib):
            links.append(f"- Next: [[{stems[sib[i + 1]]}|{Path(sib[i + 1]).name}]]")
        links.append("- Index: [[Artifacts Index]]")
        managed, summary = render_folder(rec, links)
        counts[_merge(vault / NOTES_DIR / f"{stems[rel]}.md", managed, _frontmatter(rec, summary), Path(rel).name)] += 1
        legacy += _drop_legacy(vault / NOTES_DIR, _slug(rel), stems[rel])
        rows.append((stems[rel], rel, summary))
    lines = ["## Runs", "", "| run | model | status | accuracy | macro_f1 | modified |", "|---|---|---|---|---|---|"]
    for stem, rel, s in sorted(rows, key=lambda r: r[2].get("modified", ""), reverse=True):
        if s["kind"] == "run":
            lines.append(f"| [[{stem}\\|{Path(rel).name}]] | {s.get('model', '')} | {s.get('status', '')} | "
                         f"{_num(s['accuracy']) if s.get('accuracy') is not None else ''} | "
                         f"{_num(s['macro_f1']) if s.get('macro_f1') is not None else ''} | {s.get('modified', '')} |")
    lines += ["", "## All folders", ""] + [f"- [[{stem}|{rel}]] ({s['kind']})" for stem, rel, s in sorted(rows, key=lambda r: r[1])]
    idx = _merge(vault / INDEX, "\n".join(lines) + "\n", "---\ntags: [aica/index]\n---\n", "Artifacts index")
    counts[idx] += 1
    res = {"status": "updated" if counts["created"] or counts["updated"] or legacy else "unchanged", "vault": str(vault), "folders": len(records), "legacy_removed": legacy, **counts}
    return res
