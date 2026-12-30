"""Combined model discovery report and one-stop CLI (Stage 10, Phase 10.6).

``compile_model_report`` joins, per model, the results of the earlier
phases:

* relevance ranking (Phase 10.2): rank, score, components, reasons;
* license and metadata review (Phase 10.3): category, commercial-use
  hint, gated, lineage, card completeness;
* competition policy (Phase 10.4): ALLOWED / PROHIBITED / RESTRICTED /
  UNKNOWN with every check and its rule;
* hardware fit (Phase 10.5): FIT / TIGHT / NO_FIT / UNKNOWN per mode.

Each model gets an overall shortlist status:

* ``blocked``                    policy PROHIBITED
* ``not_cleared``                policy UNKNOWN (always the case without a
                                 verified policy file)
* ``does_not_fit``               cleared, but NO_FIT in every checked mode
* ``candidate_with_conditions``  policy RESTRICTED (conditions listed)
* ``candidate``                  policy ALLOWED and fits (or hardware not
                                 checked)

A candidate is still not a decision to use the model: model choice is
Stage 11, installation Stage 12. UNKNOWN is never permission.

``write_model_report`` writes ``model_discovery_report.json`` and
``model_discovery_summary.md`` into a new or empty folder.
CLI: ``python -m src.model_discovery report ...`` (offline by default).
"""

import argparse
import json
import sys
from pathlib import Path

from src.model_discovery.competition_policy import (
    evaluate_model,
    load_model_policy,
)
from src.model_discovery.hardware_fit import (
    DEFAULT_MARGIN,
    MODES,
    NO_FIT,
    RUN_DTYPES,
    assess_fit,
    detect_hardware,
    hardware_from_mapping,
    merge_hardware,
)
from src.model_discovery.license_review import records_from_report, review_records
from src.model_discovery.model_card import (
    POLICY_ALLOWED,
    POLICY_PROHIBITED,
    POLICY_RESTRICTED,
    ModelCardRecord,
    utc_now_iso,
)
from src.model_discovery.ranking import RankingResult, discover_for_task, rank_models

PHASE_10_6 = "10.6"
REPORT_FILE = "model_discovery_report.json"
SUMMARY_FILE = "model_discovery_summary.md"
OVERALL_STATUSES = ("candidate", "candidate_with_conditions", "does_not_fit", "not_cleared", "blocked")
DISCLAIMER = (
    "Model discovery report (metadata only, no weights downloaded). Ranking is "
    "relevance only; the license review is a heuristic, not legal advice; the "
    "competition status applies the user's policy file and UNKNOWN is never "
    "permission; hardware numbers are rough rules of thumb. A 'candidate' is "
    "not a decision to use a model (Stage 11)."
)


class ReportError(ValueError):
    """Invalid report input or output folder."""


def _overall(decision, fits):
    status = decision.status
    if status == POLICY_PROHIBITED:
        return "blocked", "do not use: " + decision.summary
    if status not in (POLICY_ALLOWED, POLICY_RESTRICTED):
        rules = [c.rule for c in decision.checks if c.status not in (POLICY_ALLOWED, POLICY_RESTRICTED,
                                                                     "NOT_APPLICABLE") and c.rule]
        return "not_cleared", ("clear the competition rules first (fill in and verify the policy file): "
                               + decision.summary + (f" (field: {', '.join(rules)})" if rules else ""))
    if fits and all(f.verdict == NO_FIT for f in fits):
        return "does_not_fit", "allowed by the policy but does not fit this hardware in any checked mode"
    if status == POLICY_RESTRICTED:
        return "candidate_with_conditions", "meet the listed conditions before using it"
    return "candidate", "candidate for Stage 11 model selection"


def compile_model_report(records=None, ranking=None, profile=None, policy=None, hardware=None,
                         modes=MODES, dtype="fp32", margin=DEFAULT_MARGIN, client=None,
                         max_base_lookups=10, warnings=(), plan=None, network_used=False):
    """Build the combined report dict.

    Give ``ranking`` (a Phase 10.2 ``RankingResult``) or plain ``records``;
    plain records are ranked when a ``profile`` is given.
    """
    if ranking is None:
        records = list(records or [])
        if not all(isinstance(r, ModelCardRecord) for r in records):
            raise ReportError("records must be ModelCardRecord objects")
        if profile is not None:
            ranking = rank_models(records, profile, plan)
    elif not isinstance(ranking, RankingResult):
        raise ReportError("ranking must be a RankingResult")
    if ranking is not None:
        ranked = [(item.rank, item.record, item) for item in ranking.ranked]
        excluded = [{"repo_id": r, "reason": why} for r, why in ranking.excluded]
    else:
        ranked = [(None, record, None) for record in records]
        excluded = []
    for mode in modes:
        if mode not in MODES:
            raise ReportError(f"mode must be one of {MODES}")
    all_warnings = list(warnings)
    reviews, review_warnings = review_records([r for _, r, _ in ranked], client, max_base_lookups)
    all_warnings.extend(review_warnings)
    if policy is None:
        all_warnings.append("no policy file: every model is UNKNOWN (not cleared)")
    if hardware is None:
        all_warnings.append("hardware not checked")

    models = []
    counts = {s: 0 for s in OVERALL_STATUSES}
    for (rank, record, ranked_item), review in zip(ranked, reviews):
        decision = evaluate_model(record, policy, review)
        fits = [assess_fit(record, hardware, mode, dtype, margin) for mode in modes] if hardware else []
        overall, next_step = _overall(decision, fits)
        counts[overall] += 1
        flags = list(ranked_item.flags) if ranked_item else []
        flags.extend(f for f in review.flags if f not in flags)
        models.append({
            "rank": rank,
            "repo_id": record.repo_id,
            "source": record.source,
            "revision": record.revision,
            "url": record.url,
            "pipeline_tag": record.pipeline_tag,
            "base_models": list(record.base_models),
            "base_model_relation": record.base_model_relation,
            "architectures": list(record.architectures),
            "weights_available_locally": record.weights_available_locally,
            "local_path": record.local_path,
            "relevance": None if ranked_item is None else {
                "score": ranked_item.score, "components": dict(ranked_item.components),
                "reasons": list(ranked_item.reasons)},
            "license": {"text": review.license.license_text, "category": review.license.category,
                        "commercial_use": review.license.commercial_use,
                        "review_required": review.license.review_required, "notes": list(review.license.notes)},
            "metadata": {"gated": review.gated, "card_completeness": review.card_completeness,
                         "missing_fields": list(review.missing_fields), "datasets": list(review.datasets),
                         "lineage": [dict(item) for item in review.lineage]},
            "competition": {"status": decision.status, "summary": decision.summary,
                            "conditions": list(decision.conditions),
                            "checks": [c.to_dict() for c in decision.checks]},
            "hardware": {f.mode: {"verdict": f.verdict, "device": f.device, "required": f.required,
                                  "reasons": f.reasons, "warnings": f.warnings, "formula": f.formula}
                         for f in fits} or None,
            "flags": flags,
            "overall": {"status": overall, "next_step": next_step},
        })
    return {
        "phase": PHASE_10_6,
        "created_at": utc_now_iso(),
        "disclaimer": DISCLAIMER,
        "network_used": bool(network_used),
        "profile": profile.to_dict() if profile is not None else None,
        "plan": plan.to_dict() if plan is not None else None,
        "policy": policy.to_summary() if policy is not None else None,
        "hardware": hardware.to_dict() if hardware is not None else None,
        "hardware_modes": list(modes) if hardware else [],
        "dtype": dtype,
        "summary": {"models": len(models), "by_overall_status": counts,
                    "excluded": len(excluded)},
        "warnings": all_warnings,
        "excluded": excluded,
        "models": models,
    }


def _cell(value):
    return str(value).replace("|", "/").replace("\n", " ")


def render_text_summary(report, top=20):
    """Markdown summary of a combined report."""
    lines = ["# Model Discovery Summary", "",
             f"Phase {report.get('phase')} report, created {report.get('created_at')}.", "",
             "> " + report.get("disclaimer", ""), ""]
    profile = report.get("profile")
    if profile:
        lines.append(f"- Task: {profile.get('modality')} / {profile.get('task')}, data size "
                     f"{profile.get('data_size')}, classes {profile.get('num_classes')}, "
                     f"language {profile.get('language')}")
    policy = report.get("policy")
    if policy:
        verified = "verified" if policy.get("verified_by_user") else "NOT verified (no model can be ALLOWED)"
        lines.append(f"- Policy: {policy.get('path')} ({verified}), sha256 {str(policy.get('sha256'))[:12]}")
    else:
        lines.append("- Policy: none, so every model is UNKNOWN (not cleared)")
    hardware = report.get("hardware")
    if hardware:
        lines.append(f"- Hardware ({hardware.get('source')}): RAM {hardware.get('ram_gb')} GB, best GPU "
                     f"{hardware.get('best_gpu_gb')} GB, free disk {hardware.get('disk_free_gb')} GB")
    else:
        lines.append("- Hardware: not checked")
    lines.append(f"- Network used: {report.get('network_used')}")
    counts = (report.get("summary") or {}).get("by_overall_status") or {}
    lines += ["", "Overall: " + ", ".join(f"{k} {v}" for k, v in counts.items()), ""]
    modes = report.get("hardware_modes") or []
    header = ["Rank", "Model", "Score", "License", "Policy"] + [f"Fit {m}" for m in modes] + ["Overall"]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "---|" * len(header))
    for model in (report.get("models") or [])[:top]:
        relevance = model.get("relevance") or {}
        row = [model.get("rank") or "-", model.get("repo_id"), relevance.get("score", "-"),
               f"{model['license']['category']} ({model['license']['text'] or 'none'})",
               model["competition"]["status"]]
        row += [((model.get("hardware") or {}).get(m) or {}).get("verdict", "-") for m in modes]
        row.append(model["overall"]["status"])
        lines.append("| " + " | ".join(_cell(v) for v in row) + " |")
    if len(report.get("models") or []) > top:
        lines.append(f"\n{len(report['models']) - top} more models in the JSON report.")
    lines += ["", "## Next steps", ""]
    for model in (report.get("models") or [])[:top]:
        lines.append(f"- {model['repo_id']}: {model['overall']['next_step']}")
        for condition in model["competition"]["conditions"]:
            lines.append(f"  - condition: {condition}")
    if report.get("warnings"):
        lines += ["", "## Warnings", ""] + [f"- {w}" for w in report["warnings"][:50]]
    return "\n".join(lines) + "\n"


def write_model_report(report, output_dir, top=20):
    folder = Path(output_dir)
    if folder.exists() and (not folder.is_dir() or any(folder.iterdir())):
        raise ReportError(f"output folder must be new or empty: {folder}")
    folder.mkdir(parents=True, exist_ok=True)
    json_path = folder / REPORT_FILE
    md_path = folder / SUMMARY_FILE
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_path.write_text(render_text_summary(report, top), encoding="utf-8")
    return {"report": str(json_path), "summary": str(md_path)}


def load_model_report(path):
    path = Path(path)
    if path.is_dir():
        path = path / REPORT_FILE
    if not path.is_file():
        raise FileNotFoundError(f"no {REPORT_FILE} at {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("phase") != PHASE_10_6 or "models" not in data:
        raise ReportError("not a Phase 10.6 model discovery report")
    return data


# ---------------------------------------------------------------------------
# CLI: python -m src.model_discovery report ...
# ---------------------------------------------------------------------------

def build_parser():
    from src.model_discovery.hub_client import DEFAULT_CACHE_DIR
    from src.model_discovery.model_card import MODALITIES

    parser = argparse.ArgumentParser(
        prog="python -m src.model_discovery report",
        description="Phase 10.6 one-stop model discovery: discover + rank + license review + "
                    "competition policy + hardware fit -> JSON report and text summary. "
                    "Offline by default; add --online to query the Hugging Face Hub.")
    source = parser.add_argument_group("task / source")
    source.add_argument("--profile-json")
    source.add_argument("--modality", choices=MODALITIES)
    source.add_argument("--task")
    source.add_argument("--num-classes", type=int)
    source.add_argument("--num-samples", type=int)
    source.add_argument("--language")
    source.add_argument("--memory-budget-gb", type=float)
    source.add_argument("--from-report", help="use the models of a search / info / discover JSON instead of searching")
    source.add_argument("--family-queries", type=int, default=3)
    source.add_argument("--limit", type=int, default=20)
    source.add_argument("--top", type=int, default=20)
    source.add_argument("--online", action="store_true")
    source.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    source.add_argument("--local-root", action="append", default=[])
    checks = parser.add_argument_group("checks")
    checks.add_argument("--policy", help="competition policy JSON (Phase 10.4)")
    checks.add_argument("--no-hardware", action="store_true")
    checks.add_argument("--no-detect", action="store_true", help="use only declared hardware values")
    checks.add_argument("--hardware-json")
    checks.add_argument("--ram-gb", type=float)
    checks.add_argument("--gpu-vram-gb", type=float)
    checks.add_argument("--gpu-name")
    checks.add_argument("--disk-free-gb", type=float)
    checks.add_argument("--mode", action="append", choices=MODES)
    checks.add_argument("--dtype", default="fp32", choices=tuple(RUN_DTYPES))
    checks.add_argument("--margin", type=float, default=DEFAULT_MARGIN)
    parser.add_argument("--output-dir", help="NEW or empty folder for the JSON report and the summary")
    return parser


def resolve_hardware(declared_values, detect=True):
    declared = hardware_from_mapping(declared_values) if declared_values else None
    if not detect:
        if declared is None:
            raise ReportError("--no-detect needs declared hardware values")
        return declared
    return merge_hardware(detect_hardware(), declared)


def main(argv=None, transport=None, hardware_detector=None):
    args = build_parser().parse_args(argv)
    from src.model_discovery.competition_policy import PolicyError
    from src.model_discovery.hardware_fit import HardwareError
    from src.model_discovery.hub_client import DiscoveryConfig, DiscoveryError, HubDiscoveryClient
    from src.model_discovery.local_source import LocalModelSource
    from src.model_discovery.model_card import ModelCardError
    from src.model_discovery.ranking import RankingError
    from src.model_discovery.task_profile import (
        TaskProfileError,
        build_task_profile,
        plan_queries,
        task_profile_from_mapping,
    )

    try:
        profile = None
        if args.profile_json:
            data = json.loads(Path(args.profile_json).read_text(encoding="utf-8-sig"))
            overrides = {k: v for k, v in {"modality": args.modality, "task": args.task,
                                           "num_classes": args.num_classes, "num_samples": args.num_samples,
                                           "language": args.language,
                                           "memory_budget_gb": args.memory_budget_gb}.items() if v is not None}
            profile = task_profile_from_mapping({**data, **overrides} if isinstance(data, dict) else data)
        elif args.task:
            profile = build_task_profile(args.modality, args.task, args.num_classes, args.num_samples,
                                         False, None, args.language, args.memory_budget_gb)
        if profile is None and not args.from_report:
            raise ReportError("give a task (--modality/--task or --profile-json) or --from-report")
        policy = load_model_policy(args.policy) if args.policy else None
        hardware = None
        if not args.no_hardware:
            declared = {}
            if args.hardware_json:
                declared.update(json.loads(Path(args.hardware_json).read_text(encoding="utf-8-sig")))
            for key, value in (("ram_gb", args.ram_gb), ("gpu_vram_gb", args.gpu_vram_gb),
                               ("gpu_name", args.gpu_name), ("disk_free_gb", args.disk_free_gb)):
                if value is not None:
                    declared[key] = value
            if hardware_detector is not None and not args.no_detect:
                hardware = merge_hardware(hardware_detector(),
                                          hardware_from_mapping(declared) if declared else None)
            else:
                hardware = resolve_hardware(declared, detect=not args.no_detect)
        client = HubDiscoveryClient(
            DiscoveryConfig(allow_network=args.online, cache_dir=args.cache_dir), transport=transport,
            local_source=LocalModelSource(args.local_root) if args.local_root else None)
        modes = tuple(args.mode or MODES)
        if args.from_report:
            records = records_from_report(json.loads(Path(args.from_report).read_text(encoding="utf-8")))
            plan = plan_queries(profile, 0) if profile else None
            report = compile_model_report(records=records, profile=profile, policy=policy, hardware=hardware,
                                          modes=modes, dtype=args.dtype, margin=args.margin, client=client,
                                          plan=plan)
        else:
            discovery = discover_for_task(client, profile, args.family_queries, args.limit, top=args.top)
            report = compile_model_report(ranking=discovery.ranking, profile=profile, policy=policy,
                                          hardware=hardware, modes=modes, dtype=args.dtype, margin=args.margin,
                                          client=client, warnings=discovery.warnings, plan=discovery.plan,
                                          network_used=discovery.network_used)
        if args.output_dir:
            paths = write_model_report(report, args.output_dir, args.top)
            print(f"written: {paths['report']}")
            print(f"written: {paths['summary']}")
        else:
            print(render_text_summary(report, args.top))
    except (DiscoveryError, ModelCardError, PolicyError, HardwareError, RankingError, TaskProfileError,
            ReportError, OSError, ValueError) as error:
        print(f"Model discovery report error: {error}", file=sys.stderr)
        return 2
    return 0
