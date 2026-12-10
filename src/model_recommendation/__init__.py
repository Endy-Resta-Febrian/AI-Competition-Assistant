"""Model intelligence and recommendation components (Stage 11).

Phase 11.1: recommendation core. ``recommend_from_report`` /
``recommend_from_file`` read a Phase 10.6 model discovery report and
return a ``RecommendationResult``: one primary model, ranked
alternatives, PROVISIONAL picks when nothing is cleared, and the reason
every other model was not recommended. Only ALLOWED (verified policy)
and RESTRICTED models can be recommended; UNKNOWN is never permission.
The report's overall status is re-derived from its own checks, so a
hand-edited report cannot grant permission. Scores are weighted means of
transparent components (relevance, hardware, compliance, license,
metadata, efficiency, local weights) with objective presets. Offline,
standard library only; nothing is downloaded, installed, or trained.

Phase 11.2: offline knowledge base (``knowledge_base.py``).
``FAMILY_PROFILES`` describes architecture families (tasks, parameter
range, input, speed, data-size fit, strengths, weaknesses);
``match_family`` finds a model's family; ``BASELINES`` /
``recommend_baselines`` list methods that need no pretrained weights.
Recommendations carry the family profile and data-size cautions, list
baselines, and use status ``BASELINE_ONLY`` when the policy prohibits
pretrained models. Scores are unchanged from Phase 11.1.

Phase 11.3: ``plan_training`` (``training_strategy.py``) gives every
listed model a starting training plan (approach, device, precision,
batch size and accumulation, optimiser and learning-rate range,
schedule, epochs, input, augmentation, validation, imbalance hints, and
an order-of-magnitude time estimate); baselines get a settings hint.
Rules of thumb, not tuned values; nothing is trained (Stage 13).

Phase 11.4: ``collect_evidence`` / ``summarize_evidence``
(``evidence.py``) read local experiment results (run folders with
``run_metadata.json`` / ``validation_summary.json``, or a hand-written
CSV / JSON) and score each architecture family by its best result;
this becomes an optional ``evidence`` score component.
``build_portfolio`` picks a diverse shortlist of cleared models within
a training-time budget and names an ensembling method.

Phase 11.5: ``decide`` (``decision.py``) records the model you choose
after re-checking it at decision time (it is a recommended primary /
alternative, the Stage 10 report and the policy file are unchanged, the
policy still clears it, the revision is a pinned commit, conditions /
license / gated terms are acknowledged) and writes
``model_decision.json``, the Stage 12 ``install_manifest.json`` (status
PENDING_STAGE_12; nothing is downloaded), and ``model_decision.md``.
``verify_decision`` re-checks the hashes before Stage 12.

Phase 11.6: ``run_pipeline`` (``pipeline.py``, CLI ``report``) runs the
Stage 10 combined report (or reads an existing one) and the Stage 11
recommendation into one folder, with ``stage11_summary.md`` naming the
exact ``decide`` command; the decision stays a user step. The agent gets
read-only tools (``src/agent/model_recommendation_tools.py``) and the
orchestrator gets ``/model-recommend``.
"""

from src.model_recommendation.decision import (
    DecisionError,
    check_decision,
    decide,
    load_decision,
    render_decision,
    verify_decision,
)
from src.model_recommendation.evidence import (
    EvidenceError,
    EvidenceRun,
    EvidenceSummary,
    build_portfolio,
    collect_evidence,
    read_evidence_file,
    scan_run_folders,
    summarize_evidence,
)
from src.model_recommendation.knowledge_base import (
    BASELINES,
    FAMILY_PROFILES,
    Baseline,
    FamilyProfile,
    KnowledgeError,
    baseline_dicts,
    family_notes,
    knowledge_for,
    list_families,
    match_family,
    recommend_baselines,
)
from src.model_recommendation.pipeline import PHASE_11_6, SUMMARY_FILE, run_pipeline
from src.model_recommendation.training_strategy import (
    BASELINE_HINTS,
    TrainingPlan,
    TrainingPlanError,
    baseline_hint,
    estimate_time,
    plan_training,
)

from src.model_recommendation.recommender import (
    COMPONENTS,
    DEFAULT_MODE,
    DEFAULT_OBJECTIVE,
    OBJECTIVES,
    RESULT_STATUSES,
    ModelRecommendation,
    RecommendationConfig,
    RecommendationError,
    RecommendationResult,
    derive_overall,
    efficiency_score,
    pretrained_status_of,
    load_discovery_report,
    load_recommendation,
    recommend_from_file,
    recommend_from_report,
    render_recommendation,
    score_model,
    validate_discovery_report,
    write_recommendation,
)

__all__ = [
    "DecisionError",
    "check_decision",
    "decide",
    "load_decision",
    "render_decision",
    "verify_decision",
    "EvidenceError",
    "EvidenceRun",
    "EvidenceSummary",
    "build_portfolio",
    "collect_evidence",
    "read_evidence_file",
    "scan_run_folders",
    "summarize_evidence",
    "PHASE_11_6",
    "SUMMARY_FILE",
    "run_pipeline",
    "BASELINE_HINTS",
    "TrainingPlan",
    "TrainingPlanError",
    "baseline_hint",
    "estimate_time",
    "plan_training",
    "BASELINES",
    "FAMILY_PROFILES",
    "Baseline",
    "FamilyProfile",
    "KnowledgeError",
    "baseline_dicts",
    "family_notes",
    "knowledge_for",
    "list_families",
    "match_family",
    "recommend_baselines",
    "pretrained_status_of",
    "COMPONENTS",
    "DEFAULT_MODE",
    "DEFAULT_OBJECTIVE",
    "OBJECTIVES",
    "RESULT_STATUSES",
    "ModelRecommendation",
    "RecommendationConfig",
    "RecommendationError",
    "RecommendationResult",
    "derive_overall",
    "efficiency_score",
    "load_discovery_report",
    "load_recommendation",
    "recommend_from_file",
    "recommend_from_report",
    "render_recommendation",
    "score_model",
    "validate_discovery_report",
    "write_recommendation",
]
