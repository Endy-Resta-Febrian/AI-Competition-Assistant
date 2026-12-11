"""One-stop Stage 12 report (Phase 12.6).

``run_install_report`` takes a verified Stage 11 decision folder and, in
one new output folder, answers *where does this model stand?*:

1. pre-flight (Phase 12.1);
2. if the model must be downloaded: the plan (offline), the exact file
   list (``online``) or the download itself (``online`` + ``execute``,
   Phase 12.3);
3. if weights on disk are to be reused: registered only when
   ``register_local_weights`` is given (Phase 12.2);
4. if the model is in the registry afterwards: integrity check and
   optional smoke test (Phase 12.4), read-only.

Writes ``stage12_report.json`` and ``stage12_summary.md`` (LF) with the
status and the exact next command. Nothing is downloaded unless
``online`` and ``execute`` are both given.
"""

import json
from pathlib import Path

from src.model_installation.download import install_model
from src.model_installation.preflight import BLOCKED, NOTHING, READY, REUSE, InstallationError, preflight
from src.model_installation.registry import entry_key, find_entry, load_registry, register_local
from src.model_installation.verify import verify_model

PHASE_12_6 = "12.6"
REPORT_FILE = "stage12_report.json"
SUMMARY_FILE = "stage12_summary.md"


def _quote(path):
    text = str(path)
    return f'"{text}"' if " " in text else text


def run_install_report(decision_dir, models_dir, output_dir, online=False, execute=False, allow_pickle=False,
                       register_local_weights=False, smoke=False, max_gb=None, environ=None, **injected):
    """Run the steps that apply and write the report. Returns the report dict (with ``files``)."""
    out = Path(output_dir)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise InstallationError(f"output folder must be new or empty: {out}")
    if execute and not online:
        raise InstallationError("--execute needs --online")
    kwargs = {key: value for key, value in injected.items() if key in ("find_spec", "free_bytes")}
    pre = preflight(decision_dir, models_dir, environ=environ, **kwargs)
    report = {"phase": PHASE_12_6, "decision": str(decision_dir), "models_dir": str(models_dir),
              "preflight": pre, "install": None, "registration": None, "verification": None,
              "status": pre["overall"], "next_steps": list(pre["next_steps"])}
    choice = pre.get("choice") or {}
    key = None
    if pre["overall"] == READY:
        report["install"] = install_model(decision_dir, models_dir, online, execute, allow_pickle, max_gb,
                                          environ=environ, **injected)
        if report["install"]["downloaded"]:
            key = report["install"]["registry_key"]
            report["status"] = "INSTALLED"
    elif pre["overall"] == REUSE:
        if register_local_weights:
            entry = register_local(decision_dir, models_dir, allow_pickle, environ=environ)
            report["registration"] = {"key": entry["key"], "files": len(entry["files"]), "format": entry["format"]}
            key = entry["key"]
            report["status"] = "REGISTERED_LOCAL"
        else:
            report["next_steps"] = ["register the local weights: add --register-local (copies nothing)"]
    elif pre["overall"] == NOTHING:
        report["status"] = "NOTHING_TO_INSTALL"
    if key is None and pre["overall"] in (READY, REUSE) and choice.get("repo_id"):
        probe = entry_key(choice["repo_id"], choice.get("revision"))
        if find_entry(load_registry(models_dir), probe) is not None:
            key = probe
    if key is not None:
        report["verification"] = verify_model(models_dir, key, smoke=smoke, record=False)
        if report["verification"]["overall"] == "FAILED":
            report["status"] = "INSTALLED_BUT_FAILED_VERIFICATION"
    report["next_steps"] = _next_steps(report, decision_dir, models_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / REPORT_FILE).write_bytes((json.dumps(report, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    (out / SUMMARY_FILE).write_bytes(render_report(report).encode("utf-8"))
    report["files"] = {"report": str(out / REPORT_FILE), "summary": str(out / SUMMARY_FILE)}
    return report


def _next_steps(report, decision_dir, models_dir):
    base = ".\\.venv\\Scripts\\python.exe -m src.model_installation"
    decision, models = _quote(decision_dir), _quote(models_dir)
    status = report["status"]
    if status == BLOCKED:
        return list(report["next_steps"])
    if status == READY:
        install = report["install"] or {}
        if install.get("mode") == "online_plan":
            return [f"download: {base} download --decision {decision} --models-dir {models} --online --execute"]
        return [f"list the exact files (metadata only): {base} download --decision {decision} --models-dir "
                f"{models} --online", "then add --execute to download"]
    if status in ("INSTALLED", "REGISTERED_LOCAL"):
        return [f"smoke test: {base} verify --models-dir {models} --smoke --record",
                "Stage 13 trains or fine-tunes from the registered model"]
    if status == "NOTHING_TO_INSTALL":
        return ["no weights to install; Stage 13 trains this baseline"]
    return list(report["next_steps"])


def render_report(report):
    pre = report["preflight"]
    lines = ["# Stage 12 Report", "", f"Phase {report['phase']}. **Status: {report['status']}**", "",
             f"- Decision: {report['decision']}", f"- Models folder: {report['models_dir']}", "",
             "## Pre-flight", "", f"Overall: {pre['overall']}", "", "| Check | Status | Detail |", "|---|---|---|"]
    for check in pre["checks"]:
        lines.append(f"| {check['check']} | {check['status']} | {str(check['detail']).replace('|', '/')} |")
    install = report.get("install")
    if install:
        lines += ["", "## Install", "", f"Mode: {install['mode']}"]
        for item in install["files"]:
            lines.append(f"- {item['path']} ({item['bytes']} bytes)")
        for warning in install["warnings"]:
            lines.append(f"- note: {warning}")
    if report.get("registration"):
        lines += ["", "## Registration", "", f"Registered {report['registration']['key']} "
                                              f"({report['registration']['files']} files, nothing copied)."]
    verification = report.get("verification")
    if verification:
        lines += ["", "## Verification", "", f"{verification['key']}: {verification['overall']}", "",
                  "| Check | Status | Detail |", "|---|---|---|"]
        for check in verification["checks"]:
            lines.append(f"| {check['check']} | {check['status']} | {str(check['detail']).replace('|', '/')} |")
    lines += ["", "## Next", ""] + [f"- {step}" for step in report["next_steps"]]
    return "\n".join(lines) + "\n"
