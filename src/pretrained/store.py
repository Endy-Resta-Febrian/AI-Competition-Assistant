"""Fetched models: one fixed version on disk, checked before use, with the competition rules.

``fetch`` downloads a model at one commit into the models folder and lists it in
the registry of ``src.model_installation``, so ``list``, ``check``, ``verify``
and ``remove`` of that package work on it. Training finds it there by its Hub
name and then needs no internet. ``require_permission`` applies the policy file
of the competition (``src.model_discovery.competition_policy``).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from src.model_installation.preflight import DEFAULT_MODELS_DIR as MODELS_DIR
from src.model_installation.preflight import InstallationError
from src.model_installation.registry import check_entry, load_registry

GB = 1024 ** 3


def find(name, models_dir=MODELS_DIR):
    """Registry entry of ``owner/name`` or ``owner/name@commit``, or None."""
    entries = [e for e in load_registry(models_dir)["models"] if name in (e.get("key"), e.get("repo_id"))]
    if len(entries) > 1:
        raise InstallationError(f"several versions of {name} are fetched; name one: "
                                + ", ".join(e["key"] for e in entries))
    return entries[0] if entries else None


def locate(name, models_dir=None):
    """(path or Hub name, commit) to load ``name`` from. A fetched model is hashed first."""
    if Path(name).is_dir():
        return name, ""
    entry = find(name, models_dir or MODELS_DIR)
    if entry is None:
        if "@" in name:
            raise InstallationError(f"{name} is not fetched; use fetch --model and --revision first")
        return name, ""
    problems = check_entry(entry)
    if problems:
        raise InstallationError(f"the files of {entry['key']} changed since they were fetched: {problems[0]}. "
                                "Remove the model and fetch it again.")
    return entry["path"], entry.get("revision") or ""


def _hub_card(repo_id, revision):
    from src.model_discovery.hub_client import DiscoveryConfig, HubDiscoveryClient
    return HubDiscoveryClient(DiscoveryConfig(allow_network=True, use_cache=False)).get_model(repo_id, revision)


def fetch(repo_id, models_dir=MODELS_DIR, revision=None, execute=False, max_gb=None,
          card=_hub_card, api=None, downloader=None, environ=None, log=print):
    """Show, or with ``execute`` perform, the download of one version. Returns the entry or None."""
    from src.model_discovery.license_review import review_record
    from src.model_installation.download import (
        _scrub,
        _token,
        default_api,
        place_files,
        select_files,
    )
    from src.model_installation.preflight import (
        DEFAULT_DISK_MARGIN,
        _free_bytes,
        safe_destination,
    )
    from src.model_installation.registry import build_entry
    from src.model_recommendation.decision import WEIGHT_PATTERNS

    known = find(f"{repo_id}@{revision}" if revision else repo_id, models_dir)
    if known:
        log(f"Already fetched: {known['key']}\n  {known['path']}")
        return known
    record = card(repo_id, revision)
    destination = safe_destination(models_dir, record.repo_id, record.revision)
    if revision and record.revision != revision:
        raise InstallationError(f"the Hub answered with version {record.revision}, not {revision}")
    if record.repo_id != repo_id:
        raise InstallationError(f"{repo_id} is now called {record.repo_id}; use that name")
    if destination.exists() and any(destination.iterdir()):
        raise InstallationError(f"{destination} is not empty but not in the registry; remove it first")
    token = _token(os.environ if environ is None else environ)
    try:
        info = (api or default_api()).model_info(repo_id, revision=record.revision, files_metadata=True, token=token)
    except InstallationError:
        raise
    except Exception as error:  # network and access errors of huggingface_hub
        raise InstallationError(f"cannot list the files of {repo_id}: {_scrub(error, token)}") from error
    if info.sha != record.revision:
        raise InstallationError(f"the Hub answered with version {info.sha}, not {record.revision}")
    selected, warnings = select_files(list(info.siblings or []), WEIGHT_PATTERNS,
                                      ["pytorch_model.bin"], allow_pickle=True)
    size = sum(s.size or 0 for s in selected)
    license_ = review_record(record).license
    log(f"{repo_id}, version {record.revision}\n  license: {license_.license_text or 'not stated'} "
        f"({license_.category}); access: {record.gated}\n  {len(selected)} files, {size / GB:.2f} GB\n"
        f"  to {destination}")
    # IndoBERT exists only as .bin. transformers reads such a file with weights_only,
    # which refuses anything but numbers, so it cannot run code.
    for warning in warnings:
        log(f"  note: {warning}")
    if max_gb is not None and size > max_gb * GB:
        raise InstallationError(f"the download is {size / GB:.2f} GB, over --max-gb {max_gb:g}")
    if size * DEFAULT_DISK_MARGIN > _free_bytes(models_dir):
        raise InstallationError(f"not enough disk space for {size / GB:.2f} GB in {models_dir}")
    if not execute:
        log("Nothing was downloaded. Add --execute to download.")
        return None

    def entry(path, files):
        manifest = {"repo_id": repo_id, "revision": record.revision,
                    "license": {"text": license_.license_text, "category": license_.category}}
        # The card is kept, so the rules can be checked later without internet.
        return {**build_entry({}, manifest, path, files, allow_pickle=True, source="hub",
                              note="src.pretrained fetch"),
                "card": record.to_dict()}
    done = place_files(repo_id, record.revision, selected, destination, models_dir, entry, downloader, token)
    log(f"Fetched and checked: {done['key']}")
    return done


# ---------------------------------------------------------------- permission

def add_permission_arguments(parser):
    parser.add_argument("--pretrained-policy", default="unknown", choices=("allowed", "forbidden", "unknown"),
                        help="'allowed' only if the competition rules permit pretrained models")
    parser.add_argument("--policy", help="policy file of the competition; checked instead of --pretrained-policy")
    parser.add_argument("--accept-conditions", action="store_true",
                        help="you meet the conditions that the policy file lists for this model")


def require_permission(repo_id, pretrained_policy="unknown", policy=None, accept_conditions=False,
                       models_dir=MODELS_DIR):
    """What allows ``repo_id`` in this competition; ``ValueError`` when nothing does."""
    if pretrained_policy == "forbidden":
        raise ValueError("Pretrained models are marked as forbidden; train from scratch instead.")
    if policy is None:
        if pretrained_policy != "allowed":
            raise ValueError("This uses a pretrained model. Check the competition rules, then add "
                             "--pretrained-policy allowed, or --policy with the policy file.")
        return {"model": repo_id, "status": "ALLOWED", "summary": "stated with --pretrained-policy allowed",
                "policy": None}
    from src.model_discovery.competition_policy import evaluate_model, load_model_policy
    from src.model_discovery.model_card import ModelCardRecord

    rules = load_model_policy(policy)
    entry = find(repo_id, models_dir)
    if entry is None or not entry.get("card"):
        raise ValueError(f"--policy needs the license and version of the model. Fetch it first: "
                         f"python -m src.pretrained fetch --model {repo_id} --execute")
    decision = evaluate_model(ModelCardRecord.from_dict(entry["card"]), rules)
    if decision.status == "RESTRICTED" and not accept_conditions:
        raise ValueError(f"{repo_id} is allowed only under conditions: {'; '.join(decision.conditions)}. "
                         "If you meet them, add --accept-conditions.")
    if decision.status not in ("ALLOWED", "RESTRICTED"):
        open_points = [c.reason for c in decision.checks if c.status == decision.status]
        raise ValueError(f"{repo_id} is {decision.status} by {policy}: "
                         + ("; ".join(open_points) or decision.summary))
    return {"model": repo_id, "conditions_accepted": decision.status == "RESTRICTED", **decision.to_dict()}


def save_permission(output, permission):
    """Keep the evidence next to the results."""
    (Path(output) / "permission.json").write_text(
        json.dumps(permission, indent=2, ensure_ascii=False), encoding="utf-8")
