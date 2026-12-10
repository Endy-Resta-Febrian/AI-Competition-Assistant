"""Model discovery components (Stage 10).

Phase 10.1: read-only discovery of model metadata. ``HubDiscoveryClient``
queries the Hugging Face Hub metadata API (``/api/models``) only when
network is explicitly enabled; by default it is offline and answers from
an on-disk cache. ``LocalModelSource`` lists models whose weights are
already on this machine (Hugging Face cache layout or plain folders).
Every result is a normalised ``ModelCardRecord`` (task / pipeline tag,
modality, architecture, license text, files and sizes, revision, gated
status, popularity, rough hardware estimate, local availability).

Weights are never downloaded. Queries carry only validated task,
modality, and keyword values. Competition policy is NOT evaluated:
``competition_status`` is always ``UNKNOWN``, and UNKNOWN is never
permission. No new required dependency (standard library only).

Phase 10.2: task-aware discovery. ``DiscoveryTaskProfile`` describes the
task with generic values (modality, task, class and sample counts,
language, memory budget), built by hand or from a Stage 3-9 profile
dict. ``plan_queries`` turns it into validated Hub queries (pipeline
tags and architecture family keywords only), and ``rank_models`` /
``discover_for_task`` rank the results with transparent components
(task match, family, size vs budget, popularity, recency, metadata,
language, local weights). Ranking is relevance only, not permission.

Phase 10.3: heuristic license and metadata review (not legal advice).
``classify_license`` maps card license identifiers to a category from a
fixed table (permissive, weak_copyleft, copyleft, non_commercial,
use_restricted, custom, unknown) with commercial-use, attribution,
share-alike, and use-restriction hints. ``review_record`` /
``review_records`` add gated terms, base-model lineage, datasets, and
model-card completeness. Competition status stays UNKNOWN.
"""

from src.model_discovery.hub_client import (
    DiscoveryCache,
    DiscoveryConfig,
    DiscoveryError,
    DiscoveryNetworkError,
    DiscoveryOfflineError,
    DiscoveryQuery,
    DiscoveryQueryError,
    DiscoveryResult,
    HubDiscoveryClient,
    ModelNotFoundError,
    build_queries,
    resolve_pipeline_tags,
)
from src.model_discovery.local_source import (
    LocalModelSource,
    mark_local_availability,
    parse_front_matter,
    read_safetensors_parameter_counts,
)
from src.model_discovery.license_review import (
    LICENSE_CATEGORIES,
    LICENSE_TABLE,
    LicenseAssessment,
    MetadataReview,
    build_review_report,
    card_completeness,
    classify_license,
    records_from_report,
    review_record,
    review_records,
)
from src.model_discovery.ranking import (
    DEFAULT_WEIGHTS,
    DiscoveryReport,
    RankedModel,
    RankingError,
    RankingResult,
    discover_for_task,
    rank_models,
    score_record,
)
from src.model_discovery.task_profile import (
    DiscoveryTaskProfile,
    QueryPlan,
    TaskProfileError,
    build_task_profile,
    match_families,
    normalize_task_name,
    plan_queries,
    task_profile_from_mapping,
)
from src.model_discovery.model_card import (
    POLICY_STATUSES,
    POLICY_UNKNOWN,
    HardwareEstimate,
    ModelCardError,
    ModelCardRecord,
    ModelFile,
    estimate_hardware,
    modality_for_pipeline_tag,
    normalize_hub_model,
)

__all__ = [
    "LICENSE_CATEGORIES",
    "LICENSE_TABLE",
    "LicenseAssessment",
    "MetadataReview",
    "build_review_report",
    "card_completeness",
    "classify_license",
    "records_from_report",
    "review_record",
    "review_records",
    "DEFAULT_WEIGHTS",
    "DiscoveryReport",
    "DiscoveryTaskProfile",
    "QueryPlan",
    "RankedModel",
    "RankingError",
    "RankingResult",
    "TaskProfileError",
    "build_task_profile",
    "discover_for_task",
    "match_families",
    "normalize_task_name",
    "plan_queries",
    "rank_models",
    "score_record",
    "task_profile_from_mapping",
    "DiscoveryCache",
    "DiscoveryConfig",
    "DiscoveryError",
    "DiscoveryNetworkError",
    "DiscoveryOfflineError",
    "DiscoveryQuery",
    "DiscoveryQueryError",
    "DiscoveryResult",
    "HardwareEstimate",
    "HubDiscoveryClient",
    "LocalModelSource",
    "ModelCardError",
    "ModelCardRecord",
    "ModelFile",
    "ModelNotFoundError",
    "POLICY_STATUSES",
    "POLICY_UNKNOWN",
    "build_queries",
    "estimate_hardware",
    "mark_local_availability",
    "modality_for_pipeline_tag",
    "normalize_hub_model",
    "parse_front_matter",
    "read_safetensors_parameter_counts",
    "resolve_pipeline_tags",
]
