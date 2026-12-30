"""Relevance ranking of discovered models (Stage 10, Phase 10.2).

``rank_models`` scores each ``ModelCardRecord`` against a
``DiscoveryTaskProfile`` with transparent components (0..1 each):

* task:        pipeline tag equals the task tag (1.0), a related tag
               (0.6, for example a fill-mask BERT for text
               classification), same modality (0.3), unknown tag (0.1),
               other modality (0.0, excluded unless ``strict_modality``
               is False); 1.0 for a model of the known list
* origin:      only for tasks that get a new last layer (classification,
               regression, NER): general model (1.0 for the known list,
               0.7 when a model for the asked language exists,
               0.9 for a model without a finished head, 0.8 for one
               trained on a general dataset such as ImageNet), finished
               classifier with unknown labels (0.2), fine-tuned or
               converted from another model (0.1)
* family:      architecture family in the planned list (1.0 for the
               first, lower further down), other known family (0.3),
               unknown (0.0)
* size:        estimated memory within the budget (1.0), up to 1.5x the
               budget (0.3), above (0.0); parameter count above the
               data-size preference halves the value; unknown size 0.4
* popularity:  log10(downloads + 1) / 7, capped at 1
* recency:     last modified < 1 year 1.0, < 3 years 0.6, older 0.3,
               unknown 0.3 (measured against ``reference_time``)
* metadata:    share of license, commit sha, pipeline tag, safetensors,
               architecture present
* language:    text / multimodal only: language listed (1.0),
               "multilingual" (0.7), none listed (0.3), other (0.0)
* local:       weights already on this machine (1.0) or not (0.0)

The score is the weighted mean of the applicable components. Ties are
broken by downloads, then repo id, so the order is deterministic.

The ranking is relevance only. It is not a recommendation (Stage 11),
does not interpret licenses (Phase 10.3), and is not competition
permission: ``competition_status`` stays UNKNOWN (Phase 10.4).
Disabled models are excluded; gated models, missing licenses, and
over-budget models are kept with flags.
"""

import argparse
import json
import math
import sys
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path

from src.model_discovery.hub_client import (
    DEFAULT_CACHE_DIR,
    DiscoveryConfig,
    DiscoveryError,
    DiscoveryNetworkError,
    DiscoveryOfflineError,
    HubDiscoveryClient,
    ModelNotFoundError,
)
from src.model_discovery.model_card import (
    MODALITIES,
    PIPELINE_TAG_MODALITY,
    POLICY_UNKNOWN,
    SOURCE_HUGGINGFACE,
    ModelCardError,
    normalize_hub_model,
    utc_now_iso,
)
from src.model_discovery.task_profile import (
    LANGUAGE_BACKBONES,
    PHASE_10_2,
    DiscoveryTaskProfile,
    TaskProfileError,
    build_task_profile,
    match_families,
    plan_queries,
    task_profile_from_mapping,
)

DEFAULT_WEIGHTS = {
    "task": 0.35, "family": 0.15, "size": 0.15, "popularity": 0.10,
    "recency": 0.05, "metadata": 0.10, "language": 0.05, "local": 0.05, "origin": 0.30,
}
HEADLESS_TAGS = ("image-feature-extraction", "feature-extraction", "fill-mask")
GENERAL_DATASETS = {"imagenet-1k", "imagenet-12k", "imagenet-21k", "imagenet-22k", "laion-2b", "laion2b",
                    "audioset", "agkphysics/audioset", "kinetics", "kinetics-400"}
SIZE_LOOKUPS = 10
DISCLAIMER = (
    "Relevance ranking only. Not a recommendation to use a model, not a "
    "license review, and not competition permission: competition_status is "
    "UNKNOWN for every model, and UNKNOWN is never permission."
)


class RankingError(ValueError):
    """Raised for invalid ranking input."""


@dataclass(frozen=True)
class RankedModel:
    rank: int
    record: object
    score: float
    components: dict
    reasons: tuple
    flags: tuple

    def to_dict(self):
        return {"rank": self.rank, "repo_id": self.record.repo_id, "source": self.record.source,
                "score": self.score, "components": dict(self.components),
                "reasons": list(self.reasons), "flags": list(self.flags),
                "record": self.record.to_dict()}


@dataclass
class RankingResult:
    ranked: list = field(default_factory=list)
    excluded: list = field(default_factory=list)  # (repo_id, reason)
    weights: dict = field(default_factory=dict)

    def to_dict(self):
        return {"ranked": [r.to_dict() for r in self.ranked],
                "excluded": [{"repo_id": r, "reason": why} for r, why in self.excluded],
                "weights": dict(self.weights)}


def _parse_time(text):
    if not isinstance(text, str) or not text:
        return None
    try:
        value = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


def _validate_weights(weights):
    merged = dict(DEFAULT_WEIGHTS)
    if weights:
        unknown = set(weights) - set(DEFAULT_WEIGHTS)
        if unknown:
            raise RankingError(f"unknown weight names: {sorted(unknown)}")
        for name, value in weights.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0 \
                    or value != value or value == float("inf"):
                raise RankingError(f"weight {name} must be a number >= 0")
            merged[name] = float(value)
    if sum(merged.values()) <= 0:
        raise RankingError("at least one weight must be > 0")
    return merged


def _task_component(record, expected, related, modality):
    tag = record.pipeline_tag
    if tag is None:
        return 0.1, "task unknown (no pipeline tag)"
    if tag in expected:
        return 1.0, f"pipeline tag {tag} matches the task"
    if tag in related:
        return 0.6, f"pipeline tag {tag} is a usable starting point for the task"
    tag_modality = PIPELINE_TAG_MODALITY.get(tag, "other")
    if tag_modality == modality or (modality == "multimodal" and tag_modality in MODALITIES):
        return 0.3, f"pipeline tag {tag} is the same modality, different task"
    return 0.0, f"pipeline tag {tag} is a different modality ({tag_modality})"


def _origin_component(record, profile, known):
    """How well the model works as a starting point for a new set of labels."""
    if known:
        special = LANGUAGE_BACKBONES.get(profile.language) if profile.modality == "text" else None
        if special and record.repo_id not in special:
            return 0.7, f"general multilingual model; one made for '{profile.language}' comes first"
        return 1.0, "general model, good to train further"
    if record.base_models:
        how = "fine-tuned" if record.base_model_relation in (None, "finetune") else record.base_model_relation
        return 0.1, f"{how} from {record.base_models[0]}, probably for another task"
    heads = [a for a in record.architectures if not a.endswith(("Model", "ForMaskedLM", "ForPreTraining"))]
    if not heads and (record.architectures or record.pipeline_tag in HEADLESS_TAGS):
        return 0.9, "general model without a finished head"
    if (record.author or "").lower() == "timm" or GENERAL_DATASETS & {str(d).lower() for d in record.datasets}:
        return 0.8, "trained on a general dataset"
    return 0.2, "finished model, its labels are probably for another task"


def _family_component(record, families):
    planned = match_families(record, families)
    if planned:
        position = min(families.index(f) for f in planned)
        value = max(0.5, 1.0 - 0.1 * position)
        return value, planned, f"architecture family {', '.join(planned)} suits the task"
    other = match_families(record)
    if other:
        return 0.3, other, f"architecture family {', '.join(other)} (not in the planned list)"
    return 0.0, (), "architecture family not recognised"


def _size_component(record, profile, flags):
    hardware = record.hardware
    memory = hardware.estimated_memory_gb
    if memory is None:
        flags.append("size unknown")
        return 0.4, "model size unknown"
    value = 1.0
    reason = f"about {memory:g} GB for weights"
    budget = profile.memory_budget_gb
    if budget is not None:
        if memory > budget * 1.5:
            value = 0.0
            flags.append("exceeds memory budget")
            reason += f", above the {budget:g} GB budget"
        elif memory > budget:
            value = 0.3
            flags.append("near or above memory budget")
            reason += f", slightly above the {budget:g} GB budget"
        else:
            reason += f", within the {budget:g} GB budget"
    preferred = profile.preferred_max_parameters
    if preferred is not None and hardware.parameter_count is not None and hardware.parameter_count > preferred:
        value *= 0.5
        reason += f"; {hardware.parameter_count / 1e6:.0f}M parameters is large for {profile.data_size} data"
    return value, reason


def _language_component(record, language):
    languages = {str(v).lower() for v in record.languages}
    tags = {str(t).lower() for t in record.tags}
    if language in languages:
        return 1.0, f"lists language {language}"
    if "multilingual" in languages or "multilingual" in tags:
        return 0.7, "multilingual model"
    if not languages:
        return 0.3, "no language listed"
    return 0.0, f"languages {', '.join(sorted(languages)[:5])} do not include {language}"


def _metadata_component(record):
    checks = (record.license is not None, record.revision is not None, record.pipeline_tag is not None,
              record.has_safetensors, bool(record.architectures or record.model_type))
    return sum(checks) / len(checks)


def score_record(record, profile, plan=None, weights=None, reference_time=None):
    """Return (score, components, reasons, flags) for one record."""
    if not isinstance(profile, DiscoveryTaskProfile):
        raise RankingError("profile must be a DiscoveryTaskProfile")
    plan = plan or plan_queries(profile, max_family_queries=0)
    weights = _validate_weights(weights)
    now = reference_time or datetime.now(timezone.utc)
    components, reasons, flags = {}, [], []

    components["task"], reason = _task_component(record, plan.expected_pipeline_tags,
                                                 plan.related_pipeline_tags, profile.modality)
    reasons.append(reason)
    components["family"], _, reason = _family_component(record, profile.architecture_families())
    reasons.append(reason)
    if profile.needs_new_head:
        known = record.repo_id.lower() in {name.lower() for name in profile.backbones()}
        components["origin"], reason = _origin_component(record, profile, known)
        reasons.append(reason)
        if known:
            components["task"] = components["family"] = 1.0
            reasons[:2] = [f"known starting point for {profile.modality} {profile.task}"]
        elif components["origin"] <= 0.2:
            flags.append("trained for other labels: check the model card")
    components["size"], reason = _size_component(record, profile, flags)
    reasons.append(reason)
    downloads = record.downloads or 0
    components["popularity"] = round(min(1.0, math.log10(downloads + 1) / 7), 4)
    modified = _parse_time(record.last_modified)
    if modified is None:
        components["recency"] = 0.3
    else:
        age_days = (now - modified).days
        components["recency"] = 1.0 if age_days < 365 else 0.6 if age_days < 3 * 365 else 0.3
    components["metadata"] = round(_metadata_component(record), 4)
    if profile.language and profile.modality in ("text", "multimodal"):
        components["language"], reason = _language_component(record, profile.language)
        reasons.append(reason)
    components["local"] = 1.0 if record.weights_available_locally else 0.0
    if record.weights_available_locally:
        reasons.append("weights already on this machine")

    if record.gated in ("auto", "manual"):
        flags.append(f"gated ({record.gated})")
    if record.license is None:
        flags.append("no license")
    if record.competition_status == POLICY_UNKNOWN:
        flags.append("competition status UNKNOWN (not cleared)")

    used = {k: w for k, w in weights.items() if k in components and w > 0}
    total = sum(used.values())
    score = sum(components[k] * w for k, w in used.items()) / total if total else 0.0
    return round(score, 4), components, tuple(reasons), tuple(flags)


def rank_models(records, profile, plan=None, weights=None, reference_time=None,
                strict_modality=True, top=None):
    """Rank records for a profile. Returns ``RankingResult``."""
    if top is not None and (isinstance(top, bool) or not isinstance(top, int) or top < 1):
        raise RankingError("top must be a positive integer")
    plan = plan or plan_queries(profile, max_family_queries=0)
    merged_weights = _validate_weights(weights)
    result = RankingResult(weights=merged_weights)
    scored = []
    seen = set()
    for record in records:
        key = (record.repo_id.lower(), record.source, record.revision)
        if key in seen:
            continue
        seen.add(key)
        if record.disabled:
            result.excluded.append((record.repo_id, "disabled on the Hub"))
            continue
        score, components, reasons, flags = score_record(record, profile, plan, merged_weights, reference_time)
        if strict_modality and components["task"] == 0.0:
            result.excluded.append((record.repo_id, reasons[0]))
            continue
        scored.append((score, record, components, reasons, flags))
    scored.sort(key=lambda item: (-item[0], -(item[1].downloads or 0), item[1].repo_id.lower(), item[1].source))
    if top is not None:
        scored = scored[:top]
    result.ranked = [RankedModel(i + 1, record, score, components, reasons, flags)
                     for i, (score, record, components, reasons, flags) in enumerate(scored)]
    return result


@dataclass
class DiscoveryReport:
    plan: object
    ranking: RankingResult
    origin: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)
    network_used: bool = False
    created_at: str = field(default_factory=utc_now_iso)

    def to_dict(self):
        return {"phase": PHASE_10_2, "created_at": self.created_at, "disclaimer": DISCLAIMER,
                "network_used": self.network_used, "plan": self.plan.to_dict(),
                "origin": dict(self.origin), "warnings": list(self.warnings),
                **self.ranking.to_dict()}


def _unreachable(error):
    """No connection, or still too many requests: more questions are useless."""
    return isinstance(error, DiscoveryNetworkError) and error.status in (None, 429)


def _look_up(client, names, warnings):
    """Records of these models, by lower-case repo id. Problems become warnings."""
    found, offline = {}, []
    for name in names:
        try:
            found[name.lower()] = client.get_model(name)
        except DiscoveryOfflineError:
            offline.append(name)
        except (DiscoveryError, ModelCardError) as error:
            warnings.append(f"{name}: {error}")
            if _unreachable(error):
                break
    if offline:
        warnings.append(f"offline and not in the cache: {', '.join(offline)}")
    return found


def discover_for_task(client, profile, max_family_queries=3, limit=20, weights=None,
                      reference_time=None, strict_modality=True, top=None):
    """Plan queries for a profile, run them with ``client``, and rank the results.

    The known general models are looked up by name, and so is the size of the
    first models when the search did not say it.

    Offline clients answer from the cache and local folders only; queries
    without a cached answer are reported in ``warnings``.
    """
    if not isinstance(client, HubDiscoveryClient):
        raise RankingError("client must be a HubDiscoveryClient")
    plan = plan_queries(profile, max_family_queries=max_family_queries, limit=limit)
    records, origin, warnings, network_used = [], {}, [], False
    failure = None
    for index, query in enumerate(plan.queries):
        label = query.pipeline_tag + (f" + {query.keywords[0]}" if query.keywords else "")
        try:
            payload, source, fetch_warnings = client._fetch_json("/api/models", query.to_params())
        except (DiscoveryOfflineError, ModelNotFoundError, DiscoveryNetworkError) as error:
            origin[label] = "none"
            warnings.append(f"{label}: {error}")
            if isinstance(error, DiscoveryNetworkError):
                failure = error
                if _unreachable(error):
                    break
            continue
        origin[label] = source
        network_used = network_used or source == "network"
        warnings.extend(f"{label}: {w}" for w in fetch_warnings)
        if not isinstance(payload, list):
            warnings.append(f"{label}: unexpected search response (not a list)")
            continue
        for item in payload:
            try:
                records.append(normalize_hub_model(item, from_cache=source != "network",
                                                   endpoint=client.config.endpoint))
            except ModelCardError as error:
                warnings.append(f"{label}: skipped malformed entry ({error})")
    if not _unreachable(failure):
        found = {r.repo_id.lower() for r in records}
        known = _look_up(client, [name for name in plan.backbones if name.lower() not in found], warnings)
        records.extend(known.values())
        network_used = network_used or any(not r.from_cache for r in known.values())
    if failure is not None and not records:
        raise failure
    if client.local_source is not None:
        from src.model_discovery.local_source import mark_local_availability

        local_records, local_warnings = client.local_source.scan()
        warnings.extend(f"local: {w}" for w in local_warnings)
        records = mark_local_availability(records, local_records)
        hub_ids = {r.repo_id.lower() for r in records}
        records.extend(r for r in local_records if r.repo_id.lower() not in hub_ids)
    ranking = rank_models(records, profile, plan, weights, reference_time, strict_modality, top)
    unknown = [r.record.repo_id for r in ranking.ranked if r.record.hardware.estimated_memory_gb is None
               and r.record.source == SOURCE_HUGGINGFACE][:SIZE_LOOKUPS]
    sized = {} if _unreachable(failure) else _look_up(client, unknown, warnings)
    if sized:
        records = [replace(r, files=sized[r.repo_id.lower()].files, hardware=sized[r.repo_id.lower()].hardware)
                   if r.repo_id.lower() in sized else r for r in records]
        ranking = rank_models(records, profile, plan, weights, reference_time, strict_modality, top)
    return DiscoveryReport(plan=plan, ranking=ranking, origin=origin, warnings=warnings,
                           network_used=network_used)


# ---------------------------------------------------------------------------
# CLI: python -m src.model_discovery discover ...
# ---------------------------------------------------------------------------

def build_parser():
    parser = argparse.ArgumentParser(
        prog="python -m src.model_discovery discover",
        description="Phase 10.2 task-aware discovery and relevance ranking (metadata only). "
                    "Offline by default; add --online to query the Hugging Face Hub.")
    parser.add_argument("--profile-json", help="Stage 3-9 profile / summary JSON (only generic values are read)")
    parser.add_argument("--modality", choices=MODALITIES)
    parser.add_argument("--task")
    parser.add_argument("--num-classes", type=int)
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--multilabel", action="store_true")
    parser.add_argument("--language")
    parser.add_argument("--memory-budget-gb", type=float)
    parser.add_argument("--max-parameters", type=int)
    parser.add_argument("--family-queries", type=int, default=3)
    parser.add_argument("--limit", type=int, default=20, help="results per query")
    parser.add_argument("--top", type=int, default=20)
    parser.add_argument("--online", action="store_true")
    parser.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    parser.add_argument("--local-root", action="append", default=[])
    parser.add_argument("--plan-only", action="store_true", help="print the queries, send nothing")
    parser.add_argument("--output", help="write JSON to this NEW file instead of stdout")
    return parser


def main(argv=None, transport=None):
    args = build_parser().parse_args(argv)
    from src.model_discovery.hub_client import _write_output
    from src.model_discovery.local_source import LocalModelSource

    try:
        if args.profile_json:
            data = json.loads(Path(args.profile_json).read_text(encoding="utf-8"))
            overrides = {k: v for k, v in {
                "modality": args.modality, "task": args.task, "num_classes": args.num_classes,
                "num_samples": args.num_samples, "language": args.language,
                "memory_budget_gb": args.memory_budget_gb, "max_parameters": args.max_parameters,
            }.items() if v is not None}
            if isinstance(data, dict):
                data = {**data, **overrides}
            profile = task_profile_from_mapping(data)
        else:
            profile = build_task_profile(args.modality, args.task, args.num_classes, args.num_samples,
                                         args.multilabel, None, args.language, args.memory_budget_gb,
                                         args.max_parameters)
        if args.plan_only:
            plan = plan_queries(profile, args.family_queries, args.limit)
            _write_output(plan.to_dict(), args.output)
            return 0
        client = HubDiscoveryClient(
            DiscoveryConfig(allow_network=args.online, cache_dir=args.cache_dir),
            transport=transport,
            local_source=LocalModelSource(args.local_root) if args.local_root else None)
        report = discover_for_task(client, profile, args.family_queries, args.limit, top=args.top)
        _write_output(report.to_dict(), args.output)
    except (DiscoveryError, TaskProfileError, RankingError, OSError, ValueError) as error:
        print(f"Discovery error: {error}", file=sys.stderr)
        return 2
    return 0
