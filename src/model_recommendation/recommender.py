"""Model recommendation core (Stage 11, Phase 11.1).

Input: a Phase 10.6 combined model discovery report
(``model_discovery_report.json``). Output: a transparent recommendation
with one primary model, ranked alternatives, provisional picks, and the
reason every other model was not recommended.

Safety rules (UNKNOWN is never permission):

* Only models whose competition status is ALLOWED (overall
  ``candidate``) or RESTRICTED (overall ``candidate_with_conditions``)
  can be recommended, and both need a policy marked
  ``verified_by_user`` in the report (stricter than Phase 10.6, where an
  unverified policy can still give RESTRICTED).
* The overall status in the report is re-derived from the competition
  status and the hardware verdicts. A report that claims more than its
  own checks support (for example a hand-edited ``candidate`` whose
  policy status is UNKNOWN) is treated as not cleared, with a warning.
* ``not_cleared`` models are never recommended. The best of them are
  listed as PROVISIONAL: what would be recommended once the policy file
  is filled in, verified, and the Stage 10 report is run again.
* ``blocked`` and ``does_not_fit`` models are rejected with the reason.

Scoring is a weighted mean of components in 0..1 (relevance, hardware,
compliance, license, metadata, efficiency, local weights) with weights
from an objective preset (balanced, accuracy, speed, low_risk) or user
weights. Every number, weight, reason, caution, and condition is kept in
the result. Nothing is downloaded or installed (Stage 12) and nothing is
trained (Stage 13). Standard library only.

Phase 11.2 adds the offline knowledge base (``knowledge_base.py``): each
recommended model is annotated with its architecture family profile and
cautions when the family does not suit the task or the data size, and
the result lists non-pretrained baselines for the task. When the policy
PROHIBITS pretrained models and nothing else is eligible, the status is
``BASELINE_ONLY``. The scores themselves are unchanged from Phase 11.1.

Phase 11.3 adds a starting training plan to every listed model
(``training_strategy.py``: approach, device, precision, batch size,
learning rate, epochs, input, augmentation, validation, rough time) and
a settings hint to every baseline. Scores and statuses are unchanged.

Phase 11.4 adds evidence from local experiments (``evidence.py``): when
an ``EvidenceSummary`` is given, an ``evidence`` component (weight
``evidence_weight``) scores each model's family by its best local
result; without evidence the scores are unchanged. It also adds a
diverse shortlist (``portfolio``) of cleared models within an optional
training-time budget, with an ensembling method for the task.
"""

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from src.model_recommendation.evidence import (
    DEFAULT_EVIDENCE_WEIGHT,
    NEUTRAL,
    EvidenceError,
    EvidenceSummary,
    build_portfolio,
)
from src.model_recommendation.knowledge_base import baseline_dicts, family_notes, knowledge_for, match_family
from src.model_recommendation.training_strategy import (
    DEFAULT_CPU_TFLOPS,
    DEFAULT_GPU_TFLOPS,
    baseline_hint,
    plan_training,
)

PHASE_11_1 = "11.1"
PHASE_11_2 = "11.2"
PHASE_11_3 = "11.3"
PHASE_11_4 = "11.4"
RESULT_PHASE = PHASE_11_4
READABLE_PHASES = (PHASE_11_1, PHASE_11_2, PHASE_11_3, PHASE_11_4)
SOURCE_PHASE = "10.6"
RESULT_FILE = "model_recommendation.json"
SUMMARY_FILE = "model_recommendation.md"

MODES = ("inference", "finetune_head", "finetune_full")
# Lighter modes to fall back to when the target mode does not fit.
FALLBACK_MODES = {
    "finetune_full": ("finetune_head", "inference"),
    "finetune_head": ("inference",),
    "inference": (),
}
FIT, TIGHT, NO_FIT, HW_UNKNOWN = "FIT", "TIGHT", "NO_FIT", "UNKNOWN"
HARDWARE_SCORES = {FIT: 1.0, TIGHT: 0.5, HW_UNKNOWN: 0.25}
HARDWARE_NOT_CHECKED_SCORE = 0.5
FALLBACK_FACTOR = 0.5

ALLOWED, RESTRICTED, PROHIBITED, UNKNOWN = "ALLOWED", "RESTRICTED", "PROHIBITED", "UNKNOWN"
COMPLIANCE_SCORES = {ALLOWED: 1.0, RESTRICTED: 0.6}

LICENSE_SCORES = {
    "permissive": 1.0,
    "weak_copyleft": 0.8,
    "copyleft": 0.6,
    "use_restricted": 0.5,
    "non_commercial": 0.4,
    "custom": 0.3,
    "unknown": 0.1,
}

# (upper parameter bound, score); larger models score lower on efficiency.
EFFICIENCY_STEPS = ((25_000_000, 1.0), (100_000_000, 0.8), (350_000_000, 0.6), (1_000_000_000, 0.4))
EFFICIENCY_LARGE = 0.2
EFFICIENCY_UNKNOWN = 0.3
RELEVANCE_MISSING = 0.5

COMPONENTS = ("relevance", "hardware", "compliance", "license", "metadata", "efficiency", "local", "evidence")
OBJECTIVES = {
    "balanced": {"relevance": 0.40, "hardware": 0.15, "compliance": 0.10, "license": 0.10,
                 "metadata": 0.10, "efficiency": 0.10, "local": 0.05},
    "accuracy": {"relevance": 0.60, "hardware": 0.10, "compliance": 0.10, "license": 0.05,
                 "metadata": 0.05, "efficiency": 0.05, "local": 0.05},
    "speed": {"relevance": 0.30, "hardware": 0.20, "compliance": 0.05, "license": 0.05,
              "metadata": 0.05, "efficiency": 0.30, "local": 0.05},
    "low_risk": {"relevance": 0.30, "hardware": 0.05, "compliance": 0.20, "license": 0.25,
                 "metadata": 0.15, "efficiency": 0.05, "local": 0.0},
}
DEFAULT_OBJECTIVE = "balanced"
DEFAULT_MODE = "finetune_full"
DEFAULT_ALTERNATIVES = 3
DEFAULT_PROVISIONAL = 3
DEFAULT_BASELINES = 3

OVERALL_CANDIDATE = "candidate"
OVERALL_CONDITIONS = "candidate_with_conditions"
OVERALL_DOES_NOT_FIT = "does_not_fit"
OVERALL_NOT_CLEARED = "not_cleared"
OVERALL_BLOCKED = "blocked"
OVERALL_STATUSES = (OVERALL_CANDIDATE, OVERALL_CONDITIONS, OVERALL_DOES_NOT_FIT,
                    OVERALL_NOT_CLEARED, OVERALL_BLOCKED)

STATUS_RECOMMENDED = "RECOMMENDED"
STATUS_WITH_CONDITIONS = "RECOMMENDED_WITH_CONDITIONS"
STATUS_PROVISIONAL = "PROVISIONAL_ONLY"
STATUS_NONE = "NO_ELIGIBLE_MODEL"
STATUS_BASELINE = "BASELINE_ONLY"
RESULT_STATUSES = (STATUS_RECOMMENDED, STATUS_WITH_CONDITIONS, STATUS_PROVISIONAL, STATUS_NONE, STATUS_BASELINE)

DISCLAIMER = (
    "Model recommendation (Stage 11) computed from a Stage 10 discovery report. "
    "It is advice with every reason shown, not a final decision: you choose the model. "
    "Only models the competition policy marks ALLOWED or RESTRICTED can be recommended; "
    "UNKNOWN is never permission, so PROVISIONAL picks must not be used until the policy "
    "is verified and the report is run again. License notes are heuristics, not legal "
    "advice. Family profiles and baselines are offline rules of thumb, not benchmarks. "
    "Nothing is downloaded (Stage 12) or trained (Stage 13)."
)


class RecommendationError(ValueError):
    """Invalid recommendation input, configuration, or output folder."""


def utc_now_iso():
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


# ---------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------

@dataclass
class RecommendationConfig:
    objective: str = DEFAULT_OBJECTIVE
    weights: dict | None = None
    target_mode: str = DEFAULT_MODE
    alternatives: int = DEFAULT_ALTERNATIVES
    provisional: int = DEFAULT_PROVISIONAL
    allow_conditions: bool = True
    commercial_use_required: bool = False
    require_local_weights: bool = False
    max_parameters: int | None = None
    exclude: tuple = ()
    baselines: int = DEFAULT_BASELINES
    training_plans: bool = True
    gpu_tflops: float = DEFAULT_GPU_TFLOPS
    cpu_tflops: float = DEFAULT_CPU_TFLOPS
    evidence_weight: float = DEFAULT_EVIDENCE_WEIGHT
    portfolio_size: int = 3
    time_budget_hours: float | None = None

    def resolved_weights(self):
        if self.objective not in OBJECTIVES:
            raise RecommendationError(f"objective must be one of {tuple(OBJECTIVES)}")
        weights = dict(OBJECTIVES[self.objective])
        if self.weights is not None:
            if not isinstance(self.weights, dict):
                raise RecommendationError("weights must be a mapping of component -> number")
            for key, value in self.weights.items():
                if key not in COMPONENTS:
                    raise RecommendationError(f"unknown weight '{key}'; components are {COMPONENTS}")
                if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0 or value != value:
                    raise RecommendationError(f"weight '{key}' must be a number >= 0")
                weights[key] = float(value)
        if sum(weights.values()) <= 0:
            raise RecommendationError("at least one weight must be above 0")
        return weights

    def validate(self):
        self.resolved_weights()
        if self.target_mode not in MODES:
            raise RecommendationError(f"target_mode must be one of {MODES}")
        for name in ("alternatives", "provisional", "baselines", "portfolio_size"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 20:
                raise RecommendationError(f"{name} must be an integer from 0 to 20")
        if self.max_parameters is not None and (
                isinstance(self.max_parameters, bool) or not isinstance(self.max_parameters, int)
                or self.max_parameters <= 0):
            raise RecommendationError("max_parameters must be a positive integer")
        for name in ("gpu_tflops", "cpu_tflops"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value < 10000:
                raise RecommendationError(f"{name} must be a number above 0")
        if isinstance(self.evidence_weight, bool) or not isinstance(self.evidence_weight, (int, float)) \
                or not 0 <= self.evidence_weight <= 10:
            raise RecommendationError("evidence_weight must be a number from 0 to 10")
        if self.time_budget_hours is not None and (
                isinstance(self.time_budget_hours, bool) or not isinstance(self.time_budget_hours, (int, float))
                or self.time_budget_hours <= 0):
            raise RecommendationError("time_budget_hours must be a positive number")
        if isinstance(self.exclude, str) or not all(isinstance(x, str) and x.strip() for x in self.exclude):
            raise RecommendationError("exclude must be a list of repo ids")
        return self

    def to_dict(self):
        data = asdict(self)
        data["exclude"] = list(self.exclude)
        data["resolved_weights"] = self.resolved_weights()
        return data


# ---------------------------------------------------------------------------
# result records
# ---------------------------------------------------------------------------

@dataclass
class ModelRecommendation:
    repo_id: str
    role: str                      # primary / alternative / provisional
    score: float
    components: dict
    source_rank: int | None
    source_overall: str
    competition_status: str
    revision: str | None
    url: str | None
    suggested_mode: str | None
    hardware_verdict: str | None
    license_category: str | None
    parameters: int | None
    weights_available_locally: bool
    reasons: list = field(default_factory=list)
    cautions: list = field(default_factory=list)
    conditions: list = field(default_factory=list)
    next_steps: list = field(default_factory=list)
    position: int = 0
    family: str | None = None
    knowledge: dict | None = None
    training_plan: dict | None = None
    evidence: dict | None = None

    def to_dict(self):
        return asdict(self)


@dataclass
class RecommendationResult:
    status: str
    primary: ModelRecommendation | None
    alternatives: list
    provisional: list
    rejected: list
    config: RecommendationConfig
    source: dict
    warnings: list
    created_at: str = field(default_factory=utc_now_iso)
    baselines: list = field(default_factory=list)
    pretrained_status: str = UNKNOWN
    evidence: dict | None = None
    portfolio: dict | None = None
    weights_used: dict | None = None

    def headline(self):
        if self.status == STATUS_RECOMMENDED:
            return f"Recommended: {self.primary.repo_id} (score {self.primary.score})"
        if self.status == STATUS_WITH_CONDITIONS:
            return (f"Recommended with conditions: {self.primary.repo_id} (score {self.primary.score}); "
                    "meet every condition first")
        if self.status == STATUS_BASELINE:
            return ("The competition policy PROHIBITS pretrained models. Start with the non-pretrained "
                    f"baseline: {self.baselines[0]['name']}")
        if self.status == STATUS_PROVISIONAL:
            return ("No model is cleared by the competition policy. PROVISIONAL best: "
                    f"{self.provisional[0].repo_id}; do not use it until the policy is verified")
        return "No model can be recommended from this report"

    def to_dict(self):
        return {
            "phase": RESULT_PHASE,
            "created_at": self.created_at,
            "disclaimer": DISCLAIMER,
            "status": self.status,
            "headline": self.headline(),
            "primary": self.primary.to_dict() if self.primary else None,
            "alternatives": [m.to_dict() for m in self.alternatives],
            "provisional": [m.to_dict() for m in self.provisional],
            "rejected": [dict(r) for r in self.rejected],
            "pretrained_status": self.pretrained_status,
            "baselines": [dict(b) for b in self.baselines],
            "evidence": self.evidence,
            "portfolio": self.portfolio,
            "weights_used": self.weights_used,
            "config": self.config.to_dict(),
            "source": dict(self.source),
            "warnings": list(self.warnings),
            "summary": {
                "recommended": (1 if self.primary else 0) + len(self.alternatives),
                "provisional": len(self.provisional),
                "rejected": len(self.rejected),
                "baselines": len(self.baselines),
            },
        }


# ---------------------------------------------------------------------------
# report reading and checks
# ---------------------------------------------------------------------------

def _sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def load_discovery_report(path):
    """Read a Phase 10.6 report (file or folder). Returns (report, source info)."""
    path = Path(path)
    if path.is_dir():
        path = path / "model_discovery_report.json"
    if not path.is_file():
        raise RecommendationError(f"no Stage 10 report at {path}")
    raw = path.read_bytes()
    try:
        report = json.loads(raw.decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RecommendationError(f"report is not valid JSON: {error}") from error
    validate_discovery_report(report)
    return report, {"path": str(path), "sha256": _sha256_bytes(raw)}


def validate_discovery_report(report):
    if not isinstance(report, dict):
        raise RecommendationError("report must be a JSON object")
    if report.get("phase") != SOURCE_PHASE:
        raise RecommendationError(
            f"not a Phase {SOURCE_PHASE} model discovery report (phase {report.get('phase')!r}); "
            "run 'python -m src.model_discovery report ... --output-dir FOLDER' first")
    models = report.get("models")
    if not isinstance(models, list):
        raise RecommendationError("report has no 'models' list")
    for index, model in enumerate(models):
        if not isinstance(model, dict) or not isinstance(model.get("repo_id"), str) or not model["repo_id"]:
            raise RecommendationError(f"model #{index + 1} has no repo_id")
        for key in ("competition", "overall", "license"):
            if not isinstance(model.get(key), dict):
                raise RecommendationError(f"{model['repo_id']}: '{key}' section missing")
    return report


def _policy_verified(report):
    policy = report.get("policy")
    return isinstance(policy, dict) and policy.get("verified_by_user") is True


def _hardware_map(model):
    hardware = model.get("hardware")
    return hardware if isinstance(hardware, dict) else {}


def _verdict(model, mode):
    entry = _hardware_map(model).get(mode)
    if not isinstance(entry, dict):
        return None
    verdict = entry.get("verdict")
    return verdict if verdict in (FIT, TIGHT, NO_FIT, HW_UNKNOWN) else HW_UNKNOWN


def derive_overall(model, policy_verified):
    """Re-derive the Phase 10.6 overall status from the model's own checks.

    Returns (status, note). The note explains a downgrade when the stored
    status claims more than the checks support.
    """
    status = model["competition"].get("status")
    stored = model["overall"].get("status")
    if status == PROHIBITED:
        derived = OVERALL_BLOCKED
    elif status not in (ALLOWED, RESTRICTED):
        derived = OVERALL_NOT_CLEARED
    elif not policy_verified:
        # Stricter than Phase 10.6: RESTRICTED also needs a verified policy.
        derived = OVERALL_NOT_CLEARED
    else:
        verdicts = [_verdict(model, m) for m in _hardware_map(model)]
        if verdicts and all(v == NO_FIT for v in verdicts):
            derived = OVERALL_DOES_NOT_FIT
        elif status == RESTRICTED:
            derived = OVERALL_CONDITIONS
        else:
            derived = OVERALL_CANDIDATE
    note = None
    if stored != derived:
        order = {OVERALL_BLOCKED: 0, OVERALL_NOT_CLEARED: 1, OVERALL_DOES_NOT_FIT: 2,
                 OVERALL_CONDITIONS: 3, OVERALL_CANDIDATE: 4}
        if stored in order and order[stored] < order[derived]:
            derived = stored  # the stored status is stricter: keep it
        else:
            note = (f"{model['repo_id']}: report says '{stored}' but its checks give '{derived}'; "
                    f"using '{derived}'")
    return derived, note


# ---------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------

def _parameters(model, mode):
    hardware = _hardware_map(model)
    for name in (mode,) + MODES:
        entry = hardware.get(name)
        if isinstance(entry, dict) and isinstance(entry.get("required"), dict):
            value = entry["required"].get("parameters")
            if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0:
                return int(value)
    return None


def efficiency_score(parameters):
    if parameters is None:
        return EFFICIENCY_UNKNOWN
    for bound, score in EFFICIENCY_STEPS:
        if parameters <= bound:
            return score
    return EFFICIENCY_LARGE


def _hardware_choice(model, target_mode):
    """Return (mode, verdict, score, cautions) or (None, NO_FIT, 0, reasons) when nothing fits."""
    hardware = _hardware_map(model)
    if not hardware:
        return target_mode, None, HARDWARE_NOT_CHECKED_SCORE, [
            "hardware was not checked in the Stage 10 report; run it again without --no-hardware"]
    verdict = _verdict(model, target_mode)
    if verdict is None:
        return target_mode, HW_UNKNOWN, HARDWARE_SCORES[HW_UNKNOWN], [
            f"mode '{target_mode}' was not checked in the Stage 10 report (add --mode {target_mode})"]
    if verdict != NO_FIT:
        cautions = []
        if verdict == TIGHT:
            cautions.append(f"{target_mode} is TIGHT on this hardware: use fp16/bf16, a smaller batch, "
                            "or gradient accumulation")
        elif verdict == HW_UNKNOWN:
            cautions.append(f"{target_mode} memory need is UNKNOWN (model size unknown)")
        return target_mode, verdict, HARDWARE_SCORES[verdict], cautions
    for fallback in FALLBACK_MODES[target_mode]:
        other = _verdict(model, fallback)
        if other in (FIT, TIGHT):
            return fallback, other, round(HARDWARE_SCORES[other] * FALLBACK_FACTOR, 4), [
                f"{target_mode} does NOT fit this hardware; suggested mode is {fallback} ({other})"]
    return None, NO_FIT, 0.0, [f"{target_mode} does not fit and no lighter checked mode fits"]


def score_model(model, config, weights=None, evidence=None):
    """Return (score, components, mode, verdict, parameters, cautions).

    ``evidence`` (an ``EvidenceSummary``) adds the ``evidence`` component.
    """
    weights = weights or config.resolved_weights()
    mode, verdict, hw_score, cautions = _hardware_choice(model, config.target_mode)
    relevance = model.get("relevance")
    if isinstance(relevance, dict) and isinstance(relevance.get("score"), (int, float)) \
            and not isinstance(relevance.get("score"), bool):
        relevance_score = min(1.0, max(0.0, float(relevance["score"])))
    else:
        relevance_score = RELEVANCE_MISSING
        cautions = cautions + ["no relevance score in the report (no task profile); neutral 0.5 used"]
    metadata = model.get("metadata") if isinstance(model.get("metadata"), dict) else {}
    completeness = metadata.get("card_completeness")
    if not isinstance(completeness, (int, float)) or isinstance(completeness, bool):
        completeness = 0.0
    parameters = _parameters(model, mode or config.target_mode)
    components = {
        "relevance": round(relevance_score, 4),
        "hardware": round(hw_score, 4),
        "compliance": COMPLIANCE_SCORES.get(model["competition"].get("status"), 0.0),
        "license": LICENSE_SCORES.get(model["license"].get("category"), LICENSE_SCORES["unknown"]),
        "metadata": round(min(1.0, max(0.0, float(completeness))), 4),
        "efficiency": efficiency_score(parameters),
        "local": 1.0 if model.get("weights_available_locally") else 0.0,
    }
    if isinstance(evidence, EvidenceSummary) and weights.get("evidence", 0) > 0:
        family = match_family(model["repo_id"], [a for a in (model.get("architectures") or [])
                                                  if isinstance(a, str)])
        value = evidence.score_for(family.family if family else None)
        components["evidence"] = NEUTRAL if value is None else value
        if value is None:
            cautions = cautions + ["no local experiment result for this family (neutral evidence 0.5)"]
    used = {k: w for k, w in weights.items() if w > 0 and k in components}
    total = sum(used.values())
    score = sum(components[k] * w for k, w in used.items()) / total
    return round(score, 4), components, mode, verdict, parameters, cautions


def _reasons(model, components, mode, verdict, parameters):
    reasons = []
    rank = model.get("rank")
    if rank is not None:
        reasons.append(f"Stage 10 relevance rank {rank} (score {components['relevance']})")
    competition = model["competition"].get("status")
    reasons.append(f"competition policy: {competition}")
    if verdict in (FIT, TIGHT):
        reasons.append(f"hardware: {verdict} for {mode}")
    category = model["license"].get("category")
    reasons.append(f"license: {category} ({model['license'].get('text') or 'none'})")
    if parameters is not None:
        reasons.append(f"about {parameters / 1e6:.1f}M parameters")
    if model.get("weights_available_locally"):
        reasons.append("weights already on this machine")
    return reasons


def _next_steps(model, mode, verdict, provisional):
    steps = []
    if provisional:
        steps.append("fill in the competition policy file from the official rules, set verified_by_user "
                     "to true, and run the Stage 10 report again; do not use this model before that")
    for condition in model["competition"].get("conditions") or []:
        steps.append(f"meet condition: {condition}")
    if not model.get("revision"):
        steps.append("pin a revision (commit sha) before installing (Stage 12)")
    gated = (model.get("metadata") or {}).get("gated") if isinstance(model.get("metadata"), dict) else None
    if gated in ("auto", "manual"):
        steps.append(f"gated model ({gated}): accept the access terms on the Hub before Stage 12")
    if model["license"].get("review_required"):
        steps.append(f"read the license text ({model['license'].get('category')}); the category is a heuristic")
    if verdict == TIGHT:
        steps.append(f"plan {mode} with fp16/bf16 and a small batch")
    if model.get("weights_available_locally"):
        steps.append(f"weights are local ({model.get('local_path') or 'path not recorded'}); Stage 12 can reuse them")
    else:
        steps.append("Stage 12 will download the weights (not done here)")
    return steps


def _task_context(report):
    profile = report.get("profile") if isinstance(report.get("profile"), dict) else {}
    return {"modality": profile.get("modality"), "task": profile.get("task"),
            "data_size": profile.get("data_size"), "num_samples": profile.get("num_samples"),
            "num_classes": profile.get("num_classes"),
            "hardware": report.get("hardware") if isinstance(report.get("hardware"), dict) else None}


def _make(model, role, config, weights, provisional=False, context=None, evidence=None):
    score, components, mode, verdict, parameters, cautions = score_model(model, config, weights, evidence)
    flags = [f for f in (model.get("flags") or []) if isinstance(f, str)]
    architectures = [a for a in (model.get("architectures") or []) if isinstance(a, str)]
    family = match_family(model["repo_id"], architectures)
    context = context or {}
    if family is not None:
        cautions = list(cautions) + family_notes(family, context.get("modality"), context.get("task"),
                                                 context.get("data_size"))
    item = ModelRecommendation(
        repo_id=model["repo_id"], role=role, score=score, components=components,
        source_rank=model.get("rank"), source_overall=model["overall"].get("status"),
        competition_status=model["competition"].get("status"), revision=model.get("revision"),
        url=model.get("url"), suggested_mode=mode, hardware_verdict=verdict,
        license_category=model["license"].get("category"), parameters=parameters,
        weights_available_locally=bool(model.get("weights_available_locally")),
        reasons=_reasons(model, components, mode, verdict, parameters),
        cautions=list(cautions) + [f"flag: {f}" for f in flags if "competition status UNKNOWN" not in f],
        conditions=list(model["competition"].get("conditions") or []),
        next_steps=_next_steps(model, mode, verdict, provisional),
        family=family.family if family else None,
        knowledge=knowledge_for(model["repo_id"], architectures),
    )
    if isinstance(evidence, EvidenceSummary) and family is not None and family.family in evidence.family_best:
        best = evidence.family_best[family.family]
        item.evidence = {"metric": evidence.metric, "value": best["value"], "model": best["model"],
                         "pretrained": best["pretrained"], "family_score": evidence.family_scores.get(family.family)}
        item.reasons.append(f"local evidence: family {family.family} best {evidence.metric} {best['value']:g} "
                            f"({best['model']})")
    if config.training_plans:
        entry = _hardware_map(model).get(mode) if mode else None
        item.training_plan = plan_training(item, context, context.get("hardware"), config.gpu_tflops,
                                           config.cpu_tflops, entry).to_dict()
    return item


def _sort_key(item):
    rank = item.source_rank if isinstance(item.source_rank, int) else 10 ** 9
    return (-item.score, rank, item.repo_id.lower())


# ---------------------------------------------------------------------------
# main entry points
# ---------------------------------------------------------------------------

def pretrained_status_of(report):
    """PROHIBITED / RESTRICTED / ALLOWED / UNKNOWN from the pretrained_models checks in the report."""
    statuses = set()
    for model in report["models"]:
        for check in model["competition"].get("checks") or []:
            if isinstance(check, dict) and check.get("check") == "pretrained_models":
                statuses.add(check.get("status"))
    for status in (PROHIBITED, UNKNOWN, RESTRICTED, ALLOWED):
        if status in statuses:
            return status
    return UNKNOWN


def recommend_from_report(report, config=None, source=None, evidence=None):
    """Build a ``RecommendationResult`` from a Phase 10.6 report dict.

    ``evidence``: optional ``EvidenceSummary`` from local experiments (Phase 11.4).
    """
    config = (config or RecommendationConfig()).validate()
    validate_discovery_report(report)
    if evidence is not None and not isinstance(evidence, EvidenceSummary):
        raise RecommendationError("evidence must be an EvidenceSummary")
    weights = config.resolved_weights()
    evidence_warnings = []
    if evidence is not None and evidence.family_scores:
        if not (config.weights and "evidence" in config.weights):
            weights["evidence"] = float(config.evidence_weight)
    else:
        if weights.get("evidence", 0) > 0:
            evidence_warnings.append("an evidence weight is set but there is no usable local evidence; ignored")
        weights.pop("evidence", None)
        if evidence is not None:
            evidence_warnings.append("no local experiment result matched a known model family; evidence not used")
    evidence_used = evidence if weights.get("evidence", 0) > 0 else None
    verified = _policy_verified(report)
    warnings = list(evidence_warnings)
    if evidence is not None:
        warnings.extend(evidence.warnings)
    if report.get("policy") is None:
        warnings.append("the Stage 10 report has no policy file: no model can be recommended, "
                        "only PROVISIONAL picks are shown")
    elif not verified:
        warnings.append("the policy in the Stage 10 report is NOT verified_by_user: no model can be "
                        "recommended (ALLOWED and RESTRICTED both need a verified policy)")
    excluded_ids = {x.strip().lower() for x in config.exclude}
    context = _task_context(report)
    eligible, provisional, rejected = [], [], []
    seen = set()
    for model in report["models"]:
        repo_id = model["repo_id"]
        key = (repo_id.lower(), model.get("revision"))
        if key in seen:
            warnings.append(f"duplicate entry skipped: {repo_id}")
            continue
        seen.add(key)
        overall, note = derive_overall(model, verified)
        if note:
            warnings.append(note)

        def reject(reason, _model=model, _overall=overall):
            rejected.append({"repo_id": _model["repo_id"], "overall": _overall, "reason": reason})

        if repo_id.lower() in excluded_ids:
            reject("excluded by the user")
            continue
        if overall == OVERALL_BLOCKED:
            reject("blocked by the competition policy: " + str(model["competition"].get("summary") or "PROHIBITED"))
            continue
        if overall == OVERALL_DOES_NOT_FIT:
            reject("does not fit this hardware in any checked mode")
            continue
        if config.commercial_use_required and model["license"].get("commercial_use") == "not_allowed":
            reject("license does not allow commercial use (commercial use required)")
            continue
        if config.require_local_weights and not model.get("weights_available_locally"):
            reject("weights are not on this machine (local weights required)")
            continue
        item = _make(model, "candidate", config, weights, provisional=(overall == OVERALL_NOT_CLEARED),
                     context=context, evidence=evidence_used)
        if item.hardware_verdict == NO_FIT and item.suggested_mode is None:
            reject("does not fit this hardware in the target mode or a lighter mode")
            continue
        if config.max_parameters is not None and item.parameters is not None \
                and item.parameters > config.max_parameters:
            reject(f"{item.parameters} parameters is above the limit {config.max_parameters}")
            continue
        if overall == OVERALL_NOT_CLEARED:
            provisional.append(item)
            continue
        if overall == OVERALL_CONDITIONS and not config.allow_conditions:
            reject("policy RESTRICTED and conditions are not accepted (--no-conditions)")
            continue
        eligible.append(item)

    eligible.sort(key=_sort_key)
    provisional.sort(key=_sort_key)
    primary = eligible[0] if eligible else None
    alternatives = eligible[1:1 + config.alternatives]
    for extra in eligible[1 + config.alternatives:]:
        rejected.append({"repo_id": extra.repo_id, "overall": extra.source_overall,
                         "reason": f"eligible, score {extra.score}, below the top {1 + config.alternatives}"})
    shown_provisional = provisional[:config.provisional] if primary is None else []
    portfolio = None
    if config.portfolio_size and eligible:
        try:
            portfolio = build_portfolio(eligible, config.portfolio_size, config.time_budget_hours, context["task"])
        except EvidenceError as error:
            raise RecommendationError(str(error)) from error
    for position, item in enumerate([primary] + alternatives if primary else [], start=1):
        item.role = "primary" if position == 1 else "alternative"
        item.position = position
    for position, item in enumerate(shown_provisional, start=1):
        item.role = "provisional"
        item.position = position
    not_shown = provisional if primary is not None else provisional[config.provisional:]
    for item in not_shown:
        rejected.append({"repo_id": item.repo_id, "overall": OVERALL_NOT_CLEARED,
                         "reason": "not cleared by the competition policy (UNKNOWN is never permission)"})

    pretrained = pretrained_status_of(report)
    baselines = []
    if config.baselines:
        if context["modality"] and context["task"]:
            baselines = baseline_dicts(context["modality"], context["task"], context["data_size"], config.baselines)
            for baseline in baselines:
                baseline["training_hint"] = baseline_hint(baseline["baseline_id"])
            if not baselines:
                warnings.append(f"no non-pretrained baseline in the knowledge base for "
                                f"{context['modality']} / {context['task']}")
        else:
            warnings.append("the Stage 10 report has no task profile: no baselines suggested")
    if pretrained == PROHIBITED:
        warnings.append("the competition policy PROHIBITS pretrained models: use a non-pretrained baseline")
    if primary is None and pretrained == PROHIBITED and baselines:
        status = STATUS_BASELINE
        shown_provisional = []
    elif primary is None:
        status = STATUS_PROVISIONAL if shown_provisional else STATUS_NONE
    elif primary.conditions or primary.competition_status == RESTRICTED:
        status = STATUS_WITH_CONDITIONS
    else:
        status = STATUS_RECOMMENDED
    source_info = {
        "phase": report.get("phase"),
        "created_at": report.get("created_at"),
        "policy": report.get("policy"),
        "hardware_modes": list(report.get("hardware_modes") or []),
        "dtype": report.get("dtype"),
        "profile": report.get("profile"),
        "models_in_report": len(report["models"]),
    }
    source_info.update(source or {})
    if "sha256" not in source_info:
        source_info["sha256"] = _sha256_bytes(json.dumps(report, sort_keys=True).encode("utf-8"))
    return RecommendationResult(status=status, primary=primary, alternatives=alternatives,
                                provisional=shown_provisional, rejected=rejected, config=config,
                                source=source_info, warnings=warnings, baselines=baselines,
                                pretrained_status=pretrained,
                                evidence=evidence.to_dict() if evidence is not None else None,
                                portfolio=portfolio, weights_used=dict(weights))


def recommend_from_file(path, config=None, evidence=None):
    report, source = load_discovery_report(path)
    return recommend_from_report(report, config, source, evidence)


# ---------------------------------------------------------------------------
# output
# ---------------------------------------------------------------------------

def _cell(value):
    return str(value).replace("|", "/").replace("\n", " ")


def _item_lines(item):
    lines = [f"### {item.position}. {item.repo_id} ({item.role}, score {item.score})", ""]
    lines.append(f"- Suggested mode: {item.suggested_mode or '-'} (hardware {item.hardware_verdict or 'not checked'})")
    lines.append(f"- Competition: {item.competition_status}; license: {item.license_category}; "
                 f"revision: {item.revision or 'NOT PINNED'}")
    lines.append("- Components: " + ", ".join(f"{k} {v}" for k, v in item.components.items()))
    if item.knowledge:
        k = item.knowledge
        lines.append(f"- Family: {k['family']} (typical {k['params_m'][0]}-{k['params_m'][1]}M parameters, "
                     f"{k['typical_input']}, speed {k['speed']}, suits {'/'.join(k['data_sizes'])} data)")
        lines += [f"- Strength: {x}" for x in k["strengths"][:2]]
    plan = item.training_plan
    if plan:
        rate = "-".join(f"{v:g}" for v in plan["learning_rate"]) or "-"
        lines.append(f"- Training plan: {plan['approach']} on {plan['device']} ({plan['precision']}); batch "
                     f"{plan['batch_size']} x accumulation {plan['gradient_accumulation']}; {plan['optimizer']}, "
                     f"lr {rate}; epochs {plan['epochs'][0]}-{plan['epochs'][1]}; {plan['validation']}")
        hours = (plan.get("time_estimate") or {}).get("hours_total")
        if hours is not None:
            lines.append(f"- Rough time (upper epochs, all folds): about {hours:g} h "
                         f"(assumes {plan['time_estimate']['device_tflops_assumed']:g} TFLOPS; low confidence)")
        lines += [f"- Plan note: {n}" for n in plan.get("notes", [])]
    lines += [f"- Why: {r}" for r in item.reasons]
    lines += [f"- Caution: {c}" for c in item.cautions]
    lines += [f"- Condition: {c}" for c in item.conditions]
    lines += [f"- Next: {s}" for s in item.next_steps]
    return lines + [""]


def render_recommendation(result):
    data = result if isinstance(result, dict) else result.to_dict()
    lines = ["# Model Recommendation", "", f"Phase {data['phase']}, created {data['created_at']}.", "",
             "> " + data["disclaimer"], "", f"**{data['status']}**: {data['headline']}", ""]
    source = data.get("source") or {}
    policy = source.get("policy")
    lines.append(f"- Source report: {source.get('path', '(in memory)')} (sha256 {str(source.get('sha256'))[:12]})")
    if policy:
        lines.append(f"- Policy: {policy.get('path') or '(no path)'} "
                     f"({'verified' if policy.get('verified_by_user') else 'NOT verified'})")
    else:
        lines.append("- Policy: none (no model can be recommended)")
    config = data["config"]
    weights = data.get("weights_used") or config["resolved_weights"]
    lines.append(f"- Objective: {config['objective']}; target mode: {config['target_mode']}; weights: "
                 + ", ".join(f"{k} {v}" for k, v in weights.items()))
    evidence = data.get("evidence")
    if evidence:
        lines.append(f"- Local evidence: {evidence['runs_used']} of {evidence['runs_total']} runs used, metric "
                     f"{evidence['metric']} ({'higher' if evidence['higher_is_better'] else 'lower'} is better), "
                     f"dataset {evidence['dataset']}")
    lines.append("")
    items = ([data["primary"]] if data["primary"] else []) + data["alternatives"]
    rows = items or data["provisional"]
    if rows:
        lines.append("| # | Model | Role | Score | Mode | Hardware | Policy | License |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for item in rows:
            lines.append("| " + " | ".join(_cell(v) for v in (
                item["position"], item["repo_id"], item["role"], item["score"], item["suggested_mode"] or "-",
                item["hardware_verdict"] or "not checked", item["competition_status"],
                item["license_category"])) + " |")
        lines.append("")
    for item in rows:
        lines += _item_lines(ModelRecommendation(**item))
    portfolio = data.get("portfolio")
    if portfolio and portfolio.get("members"):
        lines += ["## Diverse shortlist (ensemble candidates)", ""]
        budget = portfolio.get("time_budget_hours")
        lines.append(f"Ensemble method: {portfolio['ensemble_method']}. Total rough training time "
                     f"{portfolio['total_hours']:g} h" + (f" of a {budget:g} h budget." if budget else "."))
        lines.append("")
        for member in portfolio["members"]:
            hours = "unknown" if member["hours"] is None else f"{member['hours']:g} h"
            lines.append(f"- {member['repo_id']} (family {member['family'] or '-'}, score {member['score']}, "
                         f"about {hours})")
        lines += [f"- skipped {s['repo_id']}: {s['reason']}" for s in portfolio.get("skipped", [])]
        lines += [f"- note: {n}" for n in portfolio.get("notes", [])]
        lines.append("")
    if evidence and evidence.get("family_best"):
        lines += ["## Local experiment evidence", "", f"| Family | Best {evidence['metric']} | Model | Pretrained | Scaled |",
                  "|---|---|---|---|---|"]
        for family, best in sorted(evidence["family_best"].items(),
                                   key=lambda kv: -evidence["family_scores"].get(kv[0], 0)):
            lines.append("| " + " | ".join(_cell(v) for v in (family, f"{best['value']:g}", best["model"],
                                                               best["pretrained"],
                                                               evidence["family_scores"].get(family))) + " |")
        for run in evidence.get("baseline_runs", [])[:10]:
            lines.append(f"\nOther local run: {run['model']} {evidence['metric']} {run['value']:g}")
        lines.append("")
    baselines = data.get("baselines") or []
    if baselines:
        lines += ["## Non-pretrained baselines", "",
                  f"Pretrained models in the policy: {data.get('pretrained_status', UNKNOWN)}. These need no "
                  "pretrained weights; train one first as a score floor to beat (other competition rules "
                  "still apply).", ""]
        for b in baselines:
            module = f" (project: {b['project_module']})" if b.get("project_module") else ""
            lines.append(f"- **{b['name']}**{module}: {b['description']} Speed {b['speed']}; needs "
                         f"{', '.join(b['dependencies'])}." + (f" Note: {b['note']}." if b.get("note") else "")
                         + (f" Start: {b['training_hint']}." if b.get("training_hint") else ""))
        lines.append("")
    if data["rejected"]:
        lines += ["## Not recommended", ""]
        lines += [f"- {r['repo_id']} ({r['overall']}): {r['reason']}" for r in data["rejected"][:50]]
        if len(data["rejected"]) > 50:
            lines.append(f"- ... {len(data['rejected']) - 50} more in the JSON file")
        lines.append("")
    if data["warnings"]:
        lines += ["## Warnings", ""] + [f"- {w}" for w in data["warnings"][:50]] + [""]
    return "\n".join(lines)


def write_recommendation(result, output_dir):
    folder = Path(output_dir)
    if folder.exists() and (not folder.is_dir() or any(folder.iterdir())):
        raise RecommendationError(f"output folder must be new or empty: {folder}")
    folder.mkdir(parents=True, exist_ok=True)
    data = result.to_dict()
    json_path = folder / RESULT_FILE
    md_path = folder / SUMMARY_FILE
    json_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_path.write_text(render_recommendation(data), encoding="utf-8")
    return {"result": str(json_path), "summary": str(md_path)}


def load_recommendation(path):
    path = Path(path)
    if path.is_dir():
        path = path / RESULT_FILE
    if not path.is_file():
        raise RecommendationError(f"no {RESULT_FILE} at {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("phase") not in READABLE_PHASES \
            or data.get("status") not in RESULT_STATUSES:
        raise RecommendationError("not a Stage 11 model recommendation (Phase 11.1 to 11.4)")
    return data
