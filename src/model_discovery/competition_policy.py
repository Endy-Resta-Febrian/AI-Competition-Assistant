"""Competition compliance policy for discovered models (Stage 10, Phase 10.4).

The rules come ONLY from a policy file that the user fills in from the
official competition rules. Nothing is guessed: every value starts as
UNKNOWN, and UNKNOWN is never permission.

Policy file (JSON, ``schema = "aica-model-policy/1"``), standalone or
embedded in a competition spec under ``metadata.model_policy``::

    {
      "schema": "aica-model-policy/1",
      "competition": "Name of the competition",
      "rules_source": "where the rules were read (page, section, date)",
      "verified_by_user": false,
      "pretrained_models": {"status": "UNKNOWN", "conditions": [], "rule_text": ""},
      "external_data": {"status": "UNKNOWN", "applies_to_pretrained_weights": null,
                        "conditions": [], "rule_text": "",
                        "allowed_datasets": [], "prohibited_datasets": []},
      "licenses": {"default": "UNKNOWN", "by_category": {}, "by_id": {}, "rule_text": ""},
      "models": {"only_listed": false, "allowed": [], "prohibited": [], "restricted": [],
                 "rule_text": ""},
      "limits": {"max_parameters": null, "max_memory_gb": null,
                 "gated_models": "UNKNOWN", "require_pinned_revision": false, "rule_text": ""},
      "notes": ""
    }

Statuses: ALLOWED, PROHIBITED, RESTRICTED (allowed only under the listed
conditions), UNKNOWN. Model patterns use shell wildcards on the repo id
(``org/*``). ``restricted`` entries are ``{"pattern": ..., "conditions": [...]}``.

Evaluation (``evaluate_model``) runs one check per rule area and keeps,
for every check, the status, the reason, the policy field it came from,
and the rule text the user copied. The overall status is the most severe
check: PROHIBITED > UNKNOWN > RESTRICTED > ALLOWED (checks that do not
apply are ignored). ALLOWED needs at least one affirmative check and
``verified_by_user = true``; otherwise the result is UNKNOWN. Without a
policy file every model is UNKNOWN.

This applies the user's reading of the rules. It does not read the rules
itself, it is not legal advice, and a decision is only as good as the
policy file.
"""

import argparse
import copy
import fnmatch
import hashlib
import json
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path

from src.model_discovery.model_card import (
    POLICY_ALLOWED,
    POLICY_PROHIBITED,
    POLICY_RESTRICTED,
    POLICY_STATUSES,
    POLICY_UNKNOWN,
    ModelCardError,
    ModelCardRecord,
    utc_now_iso,
)

PHASE_10_4 = "10.4"
SCHEMA = "aica-model-policy/1"
NOT_APPLICABLE = "NOT_APPLICABLE"
SEVERITY = {POLICY_PROHIBITED: 3, POLICY_UNKNOWN: 2, POLICY_RESTRICTED: 1, POLICY_ALLOWED: 0}
DISCLAIMER = (
    "Applies the rules written in the policy file by the user; it does not read "
    "the competition rules itself and is not legal advice. UNKNOWN is never "
    "permission. ALLOWED requires a policy file marked verified_by_user."
)
RULE_HINT_WORDS = ("pretrain", "pre-train", "pre train", "external data", "external dataset",
                   "additional data", "third-party", "third party", "hugging face", "huggingface",
                   "publicly available", "open source", "open-source", "license", "licence",
                   "foundation model", "model weights", "large language model")

TEMPLATE = {
    "schema": SCHEMA,
    "competition": "",
    "rules_source": "",
    "verified_by_user": False,
    "pretrained_models": {"status": POLICY_UNKNOWN, "conditions": [], "rule_text": ""},
    "external_data": {"status": POLICY_UNKNOWN, "applies_to_pretrained_weights": None,
                      "conditions": [], "rule_text": "",
                      "allowed_datasets": [], "prohibited_datasets": []},
    "licenses": {"default": POLICY_UNKNOWN, "by_category": {}, "by_id": {}, "rule_text": ""},
    "models": {"only_listed": False, "allowed": [], "prohibited": [], "restricted": [], "rule_text": ""},
    "limits": {"max_parameters": None, "max_memory_gb": None, "gated_models": POLICY_UNKNOWN,
               "require_pinned_revision": False, "rule_text": ""},
    "notes": "",
}
LICENSE_CATEGORY_NAMES = ("permissive", "weak_copyleft", "copyleft", "non_commercial",
                          "use_restricted", "custom", "unknown")


class PolicyError(ValueError):
    """The policy file is missing, malformed, or has unknown fields."""


# ---------------------------------------------------------------------------
# Loading and validation
# ---------------------------------------------------------------------------

def _status(value, where):
    if not isinstance(value, str) or value.strip().upper() not in POLICY_STATUSES:
        raise PolicyError(f"{where} must be one of {POLICY_STATUSES}, got {value!r}")
    return value.strip().upper()


def _strings(value, where):
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(v, str) and v.strip() for v in value):
        raise PolicyError(f"{where} must be a list of non-empty strings")
    return [v.strip() for v in value]


def _text(value, where):
    if value is None:
        return ""
    if not isinstance(value, str):
        raise PolicyError(f"{where} must be text")
    return value


def _check_keys(section, allowed, where):
    if not isinstance(section, dict):
        raise PolicyError(f"{where} must be an object")
    unknown = sorted(set(section) - set(allowed))
    if unknown:
        raise PolicyError(f"unknown field(s) in {where}: {unknown} (typo?)")


def _positive_number(value, where, integer=False):
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        raise PolicyError(f"{where} must be a positive number or null")
    if integer and int(value) != value:
        raise PolicyError(f"{where} must be a whole number")
    return int(value) if integer else float(value)


def validate_policy(data):
    """Return a normalised copy of a policy dict, or raise ``PolicyError``."""
    _check_keys(data, TEMPLATE.keys(), "policy")
    if data.get("schema") != SCHEMA:
        raise PolicyError(f"schema must be {SCHEMA!r}")
    policy = copy.deepcopy(TEMPLATE)
    policy["competition"] = _text(data.get("competition"), "competition")
    policy["rules_source"] = _text(data.get("rules_source"), "rules_source")
    policy["notes"] = _text(data.get("notes"), "notes")
    verified = data.get("verified_by_user", False)
    if not isinstance(verified, bool):
        raise PolicyError("verified_by_user must be true or false")
    policy["verified_by_user"] = verified

    section = data.get("pretrained_models", {})
    _check_keys(section, TEMPLATE["pretrained_models"], "pretrained_models")
    policy["pretrained_models"] = {
        "status": _status(section.get("status", POLICY_UNKNOWN), "pretrained_models.status"),
        "conditions": _strings(section.get("conditions"), "pretrained_models.conditions"),
        "rule_text": _text(section.get("rule_text"), "pretrained_models.rule_text"),
    }

    section = data.get("external_data", {})
    _check_keys(section, TEMPLATE["external_data"], "external_data")
    applies = section.get("applies_to_pretrained_weights")
    if applies is not None and not isinstance(applies, bool):
        raise PolicyError("external_data.applies_to_pretrained_weights must be true, false, or null")
    policy["external_data"] = {
        "status": _status(section.get("status", POLICY_UNKNOWN), "external_data.status"),
        "applies_to_pretrained_weights": applies,
        "conditions": _strings(section.get("conditions"), "external_data.conditions"),
        "rule_text": _text(section.get("rule_text"), "external_data.rule_text"),
        "allowed_datasets": _strings(section.get("allowed_datasets"), "external_data.allowed_datasets"),
        "prohibited_datasets": _strings(section.get("prohibited_datasets"), "external_data.prohibited_datasets"),
    }

    section = data.get("licenses", {})
    _check_keys(section, TEMPLATE["licenses"], "licenses")
    by_category = section.get("by_category") or {}
    by_id = section.get("by_id") or {}
    if not isinstance(by_category, dict) or not isinstance(by_id, dict):
        raise PolicyError("licenses.by_category and licenses.by_id must be objects")
    unknown_categories = sorted(set(by_category) - set(LICENSE_CATEGORY_NAMES))
    if unknown_categories:
        raise PolicyError(f"unknown license categories: {unknown_categories}; use {LICENSE_CATEGORY_NAMES}")
    policy["licenses"] = {
        "default": _status(section.get("default", POLICY_UNKNOWN), "licenses.default"),
        "by_category": {k: _status(v, f"licenses.by_category.{k}") for k, v in by_category.items()},
        "by_id": {str(k).strip().lower(): _status(v, f"licenses.by_id.{k}") for k, v in by_id.items()},
        "rule_text": _text(section.get("rule_text"), "licenses.rule_text"),
    }

    section = data.get("models", {})
    _check_keys(section, TEMPLATE["models"], "models")
    only_listed = section.get("only_listed", False)
    if not isinstance(only_listed, bool):
        raise PolicyError("models.only_listed must be true or false")
    restricted = []
    for index, item in enumerate(section.get("restricted") or []):
        if not isinstance(item, dict):
            raise PolicyError(f"models.restricted[{index}] must be an object with pattern and conditions")
        _check_keys(item, ("pattern", "conditions"), f"models.restricted[{index}]")
        pattern = item.get("pattern")
        if not isinstance(pattern, str) or not pattern.strip():
            raise PolicyError(f"models.restricted[{index}].pattern is empty")
        restricted.append({"pattern": pattern.strip(),
                           "conditions": _strings(item.get("conditions"), f"models.restricted[{index}].conditions")})
    policy["models"] = {
        "only_listed": only_listed,
        "allowed": _strings(section.get("allowed"), "models.allowed"),
        "prohibited": _strings(section.get("prohibited"), "models.prohibited"),
        "restricted": restricted,
        "rule_text": _text(section.get("rule_text"), "models.rule_text"),
    }

    section = data.get("limits", {})
    _check_keys(section, TEMPLATE["limits"], "limits")
    pinned = section.get("require_pinned_revision", False)
    if not isinstance(pinned, bool):
        raise PolicyError("limits.require_pinned_revision must be true or false")
    policy["limits"] = {
        "max_parameters": _positive_number(section.get("max_parameters"), "limits.max_parameters", True),
        "max_memory_gb": _positive_number(section.get("max_memory_gb"), "limits.max_memory_gb"),
        "gated_models": _status(section.get("gated_models", POLICY_UNKNOWN), "limits.gated_models"),
        "require_pinned_revision": pinned,
        "rule_text": _text(section.get("rule_text"), "limits.rule_text"),
    }
    return policy


@dataclass(frozen=True)
class ModelPolicy:
    data: dict
    path: str | None = None
    sha256: str = ""

    @property
    def verified(self):
        return self.data["verified_by_user"]

    def to_summary(self):
        return {"path": self.path, "sha256": self.sha256, "schema": SCHEMA,
                "competition": self.data["competition"], "rules_source": self.data["rules_source"],
                "verified_by_user": self.verified}


def policy_from_dict(data, path=None):
    if isinstance(data, dict) and "schema" not in data and isinstance(data.get("metadata"), dict) \
            and "model_policy" in data["metadata"]:
        data = data["metadata"]["model_policy"]
    if not isinstance(data, dict):
        raise PolicyError("policy must be a JSON object")
    normalised = validate_policy(data)
    digest = hashlib.sha256(json.dumps(normalised, sort_keys=True).encode("utf-8")).hexdigest()
    return ModelPolicy(data=normalised, path=str(path) if path else None, sha256=digest)


def load_model_policy(path):
    """Load a standalone policy file or a competition spec with metadata.model_policy."""
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except OSError as error:
        raise PolicyError(f"cannot read policy file {path}: {error}") from error
    except ValueError as error:
        raise PolicyError(f"policy file {path} is not valid JSON: {error}") from error
    if isinstance(data, dict) and "schema" not in data and "model_policy" not in (data.get("metadata") or {}):
        raise PolicyError(f"{path} has no model policy (no 'schema' and no metadata.model_policy)")
    return policy_from_dict(data, path)


def find_rule_hints(competition_spec):
    """Sentences in a competition spec that MAY contain model / data rules.

    Only shown to the user as a reminder; they are never parsed into a policy.
    """
    if not isinstance(competition_spec, dict):
        return []
    texts = []
    for key in ("description",):
        if isinstance(competition_spec.get(key), str):
            texts.append((key, competition_spec[key]))
    for index, item in enumerate(competition_spec.get("constraints") or []):
        if isinstance(item, str):
            texts.append((f"constraints[{index}]", item))
    hints = []
    for where, text in texts:
        lowered = text.lower()
        words = [w for w in RULE_HINT_WORDS if w in lowered]
        if words:
            hints.append({"field": where, "text": text, "matched_words": words})
    return hints


def policy_template(competition_spec=None):
    """A new policy dict with every status UNKNOWN (for the user to fill in)."""
    template = copy.deepcopy(TEMPLATE)
    if isinstance(competition_spec, dict) and isinstance(competition_spec.get("name"), str):
        template["competition"] = competition_spec["name"]
    return template


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PolicyCheck:
    check: str
    status: str
    reason: str
    rule: str = ""
    rule_text: str = ""
    conditions: tuple = ()

    def to_dict(self):
        return {"check": self.check, "status": self.status, "reason": self.reason, "rule": self.rule,
                "rule_text": self.rule_text, "conditions": list(self.conditions)}


@dataclass
class ComplianceDecision:
    repo_id: str
    revision: str | None
    status: str
    checks: list = field(default_factory=list)
    conditions: list = field(default_factory=list)
    summary: str = ""
    policy: dict = field(default_factory=dict)
    evaluated_at: str = field(default_factory=utc_now_iso)

    @property
    def is_permitted(self):
        return self.status == POLICY_ALLOWED

    def to_dict(self):
        return {"repo_id": self.repo_id, "revision": self.revision, "status": self.status,
                "summary": self.summary, "conditions": list(self.conditions),
                "checks": [c.to_dict() for c in self.checks], "policy": dict(self.policy),
                "evaluated_at": self.evaluated_at}


def _match(repo_id, patterns):
    lowered = repo_id.lower()
    return [p for p in patterns if fnmatch.fnmatchcase(lowered, p.lower())]


def _check_pretrained(policy, record):
    section = policy["pretrained_models"]
    status = section["status"]
    reason = {
        POLICY_ALLOWED: "policy allows pretrained models",
        POLICY_PROHIBITED: "policy prohibits pretrained models",
        POLICY_RESTRICTED: "policy allows pretrained models only under conditions",
        POLICY_UNKNOWN: "policy does not say whether pretrained models are allowed",
    }[status]
    return PolicyCheck("pretrained_models", status, reason, "pretrained_models.status",
                       section["rule_text"], tuple(section["conditions"]) if status == POLICY_RESTRICTED else ())


def _check_model_lists(policy, record):
    section = policy["models"]
    hits = _match(record.repo_id, section["prohibited"])
    if hits:
        return PolicyCheck("model_list", POLICY_PROHIBITED, f"repo id matches prohibited pattern {hits[0]!r}",
                           "models.prohibited", section["rule_text"])
    for item in section["restricted"]:
        if _match(record.repo_id, [item["pattern"]]):
            return PolicyCheck("model_list", POLICY_RESTRICTED,
                               f"repo id matches restricted pattern {item['pattern']!r}",
                               "models.restricted", section["rule_text"], tuple(item["conditions"]))
    hits = _match(record.repo_id, section["allowed"])
    if hits:
        return PolicyCheck("model_list", POLICY_ALLOWED, f"repo id matches allowed pattern {hits[0]!r}",
                           "models.allowed", section["rule_text"])
    if section["only_listed"]:
        return PolicyCheck("model_list", POLICY_PROHIBITED,
                           "policy allows only listed models and this repo id is not listed",
                           "models.only_listed", section["rule_text"])
    return PolicyCheck("model_list", NOT_APPLICABLE, "repo id is not in any model list", "models")


def _check_license(policy, review):
    section = policy["licenses"]
    assessment = review.license
    statuses = []
    for identifier in assessment.license_ids or ():
        if identifier in section["by_id"]:
            statuses.append((section["by_id"][identifier], f"licenses.by_id.{identifier}",
                             f"license {identifier} is {section['by_id'][identifier]} by the policy"))
    if not statuses:
        category = assessment.category
        if category in section["by_category"]:
            status = section["by_category"][category]
            statuses.append((status, f"licenses.by_category.{category}",
                             f"license category {category} (Phase 10.3 heuristic) is {status} by the policy"))
        else:
            status = section["default"]
            statuses.append((status, "licenses.default",
                             f"no policy entry for license {assessment.license_text or 'none'} "
                             f"(category {category}); policy default is {status}"))
    status, rule, reason = max(statuses, key=lambda item: SEVERITY[item[0]])
    if len(assessment.license_ids) > 1:
        reason += " (several licenses listed; most severe policy status used)"
    return PolicyCheck("license", status, reason, rule, section["rule_text"])


def _check_external_data(policy, record):
    section = policy["external_data"]
    applies = section["applies_to_pretrained_weights"]
    if applies is False:
        return PolicyCheck("external_data", NOT_APPLICABLE,
                           "policy says pretrained weights do not count as external data",
                           "external_data.applies_to_pretrained_weights", section["rule_text"])
    if applies is None:
        return PolicyCheck("external_data", POLICY_UNKNOWN,
                           "policy does not say whether the data behind pretrained weights counts as external data",
                           "external_data.applies_to_pretrained_weights", section["rule_text"])
    datasets = [d.lower() for d in record.datasets]
    prohibited = [d for d in datasets if _match(d, section["prohibited_datasets"])]
    if prohibited:
        return PolicyCheck("external_data", POLICY_PROHIBITED,
                           f"model card lists prohibited dataset {prohibited[0]!r}",
                           "external_data.prohibited_datasets", section["rule_text"])
    if datasets and section["allowed_datasets"] and all(_match(d, section["allowed_datasets"]) for d in datasets):
        return PolicyCheck("external_data", POLICY_ALLOWED,
                           "every dataset on the model card is in the allowed list",
                           "external_data.allowed_datasets", section["rule_text"])
    status = section["status"]
    detail = f"datasets on the card: {', '.join(record.datasets)}" if record.datasets else \
        "the card lists no training datasets (unknown training data)"
    if status == POLICY_ALLOWED and not record.datasets:
        status = POLICY_UNKNOWN
        detail += "; cannot confirm the data is allowed"
    return PolicyCheck("external_data", status, f"external data is {section['status']} by the policy; {detail}",
                       "external_data.status", section["rule_text"],
                       tuple(section["conditions"]) if status == POLICY_RESTRICTED else ())


def _check_limits(policy, record):
    section = policy["limits"]
    checks = []
    hardware = record.hardware
    if section["max_parameters"] is not None:
        count = hardware.parameter_count
        if count is None:
            checks.append(PolicyCheck("max_parameters", POLICY_UNKNOWN,
                                      f"limit is {section['max_parameters']:,} parameters; model size unknown",
                                      "limits.max_parameters", section["rule_text"]))
        elif count > section["max_parameters"]:
            checks.append(PolicyCheck("max_parameters", POLICY_PROHIBITED,
                                      f"{count:,} parameters is above the limit {section['max_parameters']:,}",
                                      "limits.max_parameters", section["rule_text"]))
        else:
            checks.append(PolicyCheck("max_parameters", POLICY_ALLOWED,
                                      f"{count:,} parameters is within the limit",
                                      "limits.max_parameters", section["rule_text"]))
    if section["max_memory_gb"] is not None:
        memory = hardware.estimated_memory_gb
        if memory is None:
            checks.append(PolicyCheck("max_memory_gb", POLICY_UNKNOWN,
                                      f"limit is {section['max_memory_gb']:g} GB; model size unknown",
                                      "limits.max_memory_gb", section["rule_text"]))
        else:
            status = POLICY_PROHIBITED if memory > section["max_memory_gb"] else POLICY_ALLOWED
            checks.append(PolicyCheck("max_memory_gb", status,
                                      f"estimated {memory:g} GB vs limit {section['max_memory_gb']:g} GB "
                                      "(Phase 10.1 estimate, low confidence)",
                                      "limits.max_memory_gb", section["rule_text"]))
    if record.gated in ("auto", "manual"):
        checks.append(PolicyCheck("gated_model", section["gated_models"],
                                  f"model is gated ({record.gated}); policy for gated models is {section['gated_models']}",
                                  "limits.gated_models", section["rule_text"]))
    elif record.gated == "unknown" and section["gated_models"] != POLICY_ALLOWED and record.source == "huggingface":
        checks.append(PolicyCheck("gated_model", POLICY_UNKNOWN, "gated status of the model is unknown",
                                  "limits.gated_models", section["rule_text"]))
    if section["require_pinned_revision"] and not record.revision:
        checks.append(PolicyCheck("pinned_revision", POLICY_UNKNOWN,
                                  "policy requires a pinned revision and the model has no commit sha",
                                  "limits.require_pinned_revision", section["rule_text"]))
    return checks


def _combine(checks, policy):
    applicable = [c for c in checks if c.status != NOT_APPLICABLE]
    if not applicable:
        return POLICY_UNKNOWN, "no rule in the policy applies to this model"
    worst = max(applicable, key=lambda c: SEVERITY[c.status])
    status = worst.status
    if status == POLICY_ALLOWED and not policy.verified:
        return POLICY_UNKNOWN, "all checks pass, but the policy file is not marked verified_by_user"
    if status == POLICY_PROHIBITED:
        return status, f"prohibited by {worst.check}: {worst.reason}"
    if status == POLICY_UNKNOWN:
        unknown = [c.check for c in applicable if c.status == POLICY_UNKNOWN]
        return status, "not cleared: unknown for " + ", ".join(unknown)
    if status == POLICY_RESTRICTED:
        return status, "allowed only under the listed conditions"
    return status, "every applicable check is ALLOWED by a verified policy"


def evaluate_model(record, policy, review=None):
    """Evaluate one ``ModelCardRecord``. ``review`` is the Phase 10.3
    ``MetadataReview`` (computed when not given). Returns ``ComplianceDecision``."""
    from src.model_discovery.license_review import review_record

    if not isinstance(record, ModelCardRecord):
        raise ModelCardError("record must be a ModelCardRecord")
    if policy is None:
        check = PolicyCheck("policy", POLICY_UNKNOWN, "no competition policy file was given", "")
        return ComplianceDecision(record.repo_id, record.revision, POLICY_UNKNOWN, [check], [],
                                  "not cleared: no policy file", {})
    if not isinstance(policy, ModelPolicy):
        raise PolicyError("policy must be a ModelPolicy (use load_model_policy)")
    review = review or review_record(record)
    data = policy.data
    checks = [_check_pretrained(data, record), _check_model_lists(data, record),
              _check_license(data, review), _check_external_data(data, record)]
    checks.extend(_check_limits(data, record))
    # An allow-list entry never overrides a PROHIBITED or UNKNOWN check in
    # another area (for example pretrained models UNKNOWN).
    status, summary = _combine(checks, policy)
    conditions = []
    for check in checks:
        if check.status == POLICY_RESTRICTED:
            conditions.extend(f"{check.check}: {c}" for c in check.conditions)
            if not check.conditions:
                conditions.append(f"{check.check}: restricted, but the policy lists no conditions")
    return ComplianceDecision(record.repo_id, record.revision, status, checks, conditions, summary,
                              policy.to_summary())


def apply_decision(record, decision):
    """Return a copy of the record with ``competition_status`` from the decision."""
    note = f"Phase 10.4 policy check: {decision.status}. {decision.summary}."
    if decision.status != POLICY_ALLOWED:
        note += " Not permission to use this model."
    return replace(record, competition_status=decision.status, competition_note=note)


def evaluate_dataset(dataset_id, policy):
    """Policy status for using an external dataset directly (not via weights)."""
    if policy is None:
        return PolicyCheck("external_dataset", POLICY_UNKNOWN, "no competition policy file was given")
    section = policy.data["external_data"]
    name = str(dataset_id).strip().lower()
    if _match(name, section["prohibited_datasets"]):
        return PolicyCheck("external_dataset", POLICY_PROHIBITED, f"{dataset_id} is in the prohibited list",
                           "external_data.prohibited_datasets", section["rule_text"])
    if _match(name, section["allowed_datasets"]):
        status = POLICY_ALLOWED if policy.verified else POLICY_UNKNOWN
        reason = f"{dataset_id} is in the allowed list"
        if not policy.verified:
            reason += ", but the policy file is not marked verified_by_user"
        return PolicyCheck("external_dataset", status, reason, "external_data.allowed_datasets", section["rule_text"])
    status = section["status"]
    if status == POLICY_ALLOWED and not policy.verified:
        status = POLICY_UNKNOWN
    return PolicyCheck("external_dataset", status, f"external data is {section['status']} by the policy",
                       "external_data.status", section["rule_text"],
                       tuple(section["conditions"]) if status == POLICY_RESTRICTED else ())


def evaluate_models(records, policy, reviews=None):
    records = list(records)
    reviews = list(reviews) if reviews is not None else [None] * len(records)
    return [evaluate_model(r, policy, v) for r, v in zip(records, reviews)]


def build_policy_report(decisions, policy=None, warnings=()):
    counts = {s: 0 for s in POLICY_STATUSES}
    for decision in decisions:
        counts[decision.status] += 1
    return {"phase": PHASE_10_4, "created_at": utc_now_iso(), "disclaimer": DISCLAIMER,
            "policy": policy.to_summary() if policy else None, "summary": counts,
            "warnings": list(warnings), "decisions": [d.to_dict() for d in decisions]}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser():
    from src.model_discovery.hub_client import DEFAULT_CACHE_DIR

    parser = argparse.ArgumentParser(
        prog="python -m src.model_discovery policy",
        description="Phase 10.4 competition policy: write a template or check models against a "
                    "user-filled policy file. Offline by default.")
    sub = parser.add_subparsers(dest="command", required=True)
    template = sub.add_parser("template", help="write a new policy file with every status UNKNOWN")
    template.add_argument("--competition-spec", help="competition JSON (name and rule hints are read)")
    template.add_argument("--output", required=True, help="NEW file to write")
    check = sub.add_parser("check", help="check models against a policy file")
    check.add_argument("repo_ids", nargs="*")
    check.add_argument("--policy", help="policy JSON (without it every model is UNKNOWN)")
    check.add_argument("--report", help="JSON from search / info / discover")
    check.add_argument("--revision")
    check.add_argument("--online", action="store_true")
    check.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    check.add_argument("--output", help="write JSON to this NEW file instead of stdout")
    return parser


def main(argv=None, transport=None):
    args = build_parser().parse_args(argv)
    from src.model_discovery.hub_client import (
        DiscoveryConfig,
        DiscoveryError,
        HubDiscoveryClient,
        _write_output,
    )
    from src.model_discovery.license_review import records_from_report, review_records

    try:
        if args.command == "template":
            spec = None
            if args.competition_spec:
                spec = json.loads(Path(args.competition_spec).read_text(encoding="utf-8-sig"))
            output = Path(args.output)
            if output.exists():
                raise PolicyError(f"output exists, not overwritten: {output}")
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(policy_template(spec), indent=2) + "\n", encoding="utf-8")
            print(f"written: {output}")
            print("Fill it in from the official rules, then set verified_by_user to true.")
            for hint in find_rule_hints(spec):
                print(f"Possible rule text in {hint['field']} (not parsed): {hint['text']}")
            return 0
        if not args.repo_ids and not args.report:
            raise PolicyError("give repo ids or --report")
        policy = load_model_policy(args.policy) if args.policy else None
        client = HubDiscoveryClient(DiscoveryConfig(allow_network=args.online, cache_dir=args.cache_dir),
                                    transport=transport)
        records = []
        if args.report:
            records.extend(records_from_report(json.loads(Path(args.report).read_text(encoding="utf-8"))))
        for repo_id in args.repo_ids:
            records.append(client.get_model(repo_id, args.revision))
        reviews, warnings = review_records(records, client)
        if policy is None:
            warnings.append("no --policy given: every model is UNKNOWN")
        decisions = evaluate_models(records, policy, reviews)
        _write_output(build_policy_report(decisions, policy, warnings), args.output)
    except (DiscoveryError, ModelCardError, PolicyError, OSError, ValueError) as error:
        print(f"Policy error: {error}", file=sys.stderr)
        return 2
    return 0
