"""One-stop Stage 11 run (Phase 11.6).

``run_pipeline`` chains the two stages into one output folder:

1. Stage 10 combined report (``python -m src.model_discovery report``),
   with every Stage 10 option passed through unchanged (offline unless
   ``--online``), written to ``<output>/discovery``; or an existing
   Phase 10.6 report given with ``from_discovery_report``;
2. Stage 11 recommendation (Phases 11.1-11.4) with optional local
   evidence, written to ``<output>/recommendation``;
3. ``<output>/stage11_summary.md``: headline, file paths, and the exact
   ``decide`` command for the primary model.

The decision itself (Phase 11.5) stays a separate, explicit user step:
nothing here chooses, downloads, or installs a model.
"""

from pathlib import Path

from src.model_recommendation.recommender import (
    RecommendationError,
    recommend_from_file,
    write_recommendation,
)

PHASE_11_6 = "11.6"
SUMMARY_FILE = "stage11_summary.md"


def _quote(path):
    text = str(path)
    return f'"{text}"' if " " in text else text


def run_pipeline(output_dir, config=None, stage10_argv=(), from_discovery_report=None, evidence=None,
                 stage10_main=None):
    """Run Stage 10 (unless a report is given) and Stage 11. Returns a dict with the paths and the result."""
    out = Path(output_dir)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise RecommendationError(f"output folder must be new or empty: {out}")
    stage10_argv = list(stage10_argv)
    if from_discovery_report is not None:
        if stage10_argv:
            raise RecommendationError("Stage 10 options cannot be combined with --from-discovery-report: "
                                      + " ".join(stage10_argv))
        report_path = Path(from_discovery_report)
    else:
        if "--output-dir" in stage10_argv:
            raise RecommendationError("do not pass --output-dir to Stage 10; it is set by Stage 11")
        if stage10_main is None:
            from src.model_discovery.discovery_report import main as stage10_main
        out.mkdir(parents=True, exist_ok=True)
        try:
            code = stage10_main(stage10_argv + ["--output-dir", str(out / "discovery")])
        except SystemExit as exit_error:  # argparse errors in the Stage 10 options
            code = exit_error.code
        if code not in (0, None):
            raise RecommendationError(f"Stage 10 report failed (exit code {code}); see the message above")
        report_path = out / "discovery"
    result = recommend_from_file(report_path, config, evidence)
    out.mkdir(parents=True, exist_ok=True)
    paths = write_recommendation(result, out / "recommendation")
    lines = ["# Stage 11 Run", "", f"Phase {PHASE_11_6}. {result.headline()}", "",
             f"- Status: {result.status}",
             f"- Stage 10 report: {result.source.get('path')}",
             f"- Recommendation: {paths['result']}",
             f"- Readable summary: {paths['summary']}"]
    if result.portfolio and result.portfolio.get("members"):
        lines.append("- Shortlist: " + ", ".join(m["repo_id"] for m in result.portfolio["members"]))
    lines += ["", "## Next step (your decision)", ""]
    recommendation_folder = _quote(out / "recommendation")
    decision_folder = _quote(out / "decision")
    if result.primary is not None:
        flags = ""
        if result.primary.conditions:
            flags += " --accept-conditions"
        lines += ["Read the summary, then record your choice (checks run again; nothing is downloaded):", "",
                  "```powershell",
                  f".\\.venv\\Scripts\\python.exe -m src.model_recommendation decide --recommendation "
                  f"{recommendation_folder} --model {result.primary.repo_id}{flags} --output-dir {decision_folder}",
                  "```"]
    elif result.status == "BASELINE_ONLY" and result.baselines:
        lines += ["Pretrained models are prohibited. Record the baseline choice:", "", "```powershell",
                  f".\\.venv\\Scripts\\python.exe -m src.model_recommendation decide --recommendation "
                  f"{recommendation_folder} --baseline {result.baselines[0]['baseline_id']} --output-dir "
                  f"{decision_folder}", "```"]
    else:
        lines.append("No model can be chosen yet: fill in and verify the competition policy, then run again "
                     "(PROVISIONAL picks must not be used).")
    if result.warnings:
        lines += ["", "## Warnings", ""] + [f"- {w}" for w in result.warnings[:30]]
    summary_path = out / SUMMARY_FILE
    summary_path.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    return {"result": result, "report": str(report_path), "recommendation": paths["result"],
            "summary": str(summary_path)}
