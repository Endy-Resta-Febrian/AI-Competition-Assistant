"""Decision record and Stage 12 hand-off (Stage 11, Phase 11.5).

A recommendation is advice; the decision is yours. ``decide`` records
which model you chose and writes what Stage 12 needs to install it, but
only after re-checking, at decision time:

1. ``recommendation``  the chosen model is the primary or an
   alternative of a Stage 11 recommendation (never a PROVISIONAL or
   rejected model; a non-pretrained baseline can be chosen with
   ``baseline_id``);
2. ``report_unchanged``  the Stage 10 report still has the SHA-256 the
   recommendation was computed from;
3. ``competition``  the model's status, re-derived from the report's
   own checks, is still ALLOWED or RESTRICTED under a policy marked
   ``verified_by_user``;
4. ``policy_unchanged``  the policy file still has the SHA-256 recorded
   in the report (it is re-read with the Stage 10 loader);
5. ``pinned_revision``  a Hub model has a 40-character commit sha (a
   branch name such as ``main`` can change after the decision); a local
   model needs its local path;
6. ``conditions``  RESTRICTED: every condition must be accepted
   (``accept_conditions``);
7. ``license``  a license that needs review must be acknowledged
   (``acknowledge_license``);
8. ``gated``  gated Hub access terms must be acknowledged
   (``acknowledge_gated``).

If any check fails, nothing is written (``DecisionError`` lists every
failed check). Otherwise a new or empty folder receives:

* ``model_decision.json``  the decision record (who, when, which model
  and revision, every check, the SHA-256 of the report, the policy, the
  recommendation and the manifest, conditions accepted, training plan);
* ``install_manifest.json``  the Stage 12 hand-off (``aica-install-manifest/1``):
  source, repo id, pinned revision, local path, suggested file patterns
  (safetensors first), estimated download size, gated terms. Its status
  is ``PENDING_STAGE_12``: nothing is downloaded here;
* ``model_decision.md``  a readable summary.

``verify_decision`` re-checks the folder's hashes before Stage 12 uses
it. An optional JSON-lines audit log can get one line per decision.
Standard library plus the Stage 10 policy loader; no network.
"""

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

from src.model_recommendation.recommender import (
    OVERALL_CANDIDATE,
    OVERALL_CONDITIONS,
    READABLE_PHASES,
    derive_overall,
    load_discovery_report,
)

PHASE_11_5 = "11.5"
DECISION_FILE = "model_decision.json"
MANIFEST_FILE = "install_manifest.json"
SUMMARY_FILE = "model_decision.md"
MANIFEST_SCHEMA = "aica-install-manifest/1"
DECISION_SCHEMA = "aica-model-decision/1"
PASS, FAIL, SKIP = "PASS", "FAIL", "NOT_APPLICABLE"
SHA_RE = re.compile(r"^[0-9a-f]{40}$")
WEIGHT_PATTERNS = ["*.safetensors", "*.json", "*.txt", "*.model", "tokenizer*", "*.md"]
FALLBACK_PATTERNS = ["*.bin", "*.pt", "*.pth"]


class DecisionError(ValueError):
    """The decision cannot be recorded; ``failed`` lists the failed checks."""

    def __init__(self, message, failed=()):
        super().__init__(message)
        self.failed = list(failed)


def _now():
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def _sha_file(path):
    return _sha_bytes(Path(path).read_bytes())


def _write_lf(path, text):
    """Write UTF-8 bytes with LF line endings on every OS.

    ``Path.write_text`` turns "\n" into "\r\n" on Windows, which would make
    the bytes differ from the text the SHA-256 was computed from
    (Phase 11.5.1 fix). Hashes are always taken from these exact bytes.
    """
    data = text.encode("utf-8")
    Path(path).write_bytes(data)
    return _sha_bytes(data)


def load_recommendation_with_hash(path):
    path = Path(path)
    if path.is_dir():
        path = path / "model_recommendation.json"
    if not path.is_file():
        raise DecisionError(f"no model_recommendation.json at {path}")
    raw = path.read_bytes()
    try:
        data = json.loads(raw.decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise DecisionError(f"recommendation is not valid JSON: {error}") from error
    if not isinstance(data, dict) or data.get("phase") not in READABLE_PHASES:
        raise DecisionError("not a Stage 11 model recommendation")
    return data, {"path": str(path), "sha256": _sha_bytes(raw)}


def _check(name, ok, detail):
    status = ok if ok in (PASS, FAIL, SKIP) else (PASS if ok else FAIL)
    return {"check": name, "status": status, "detail": detail}


def _find_choice(recommendation, repo_id, baseline_id):
    if baseline_id is not None:
        for baseline in recommendation.get("baselines") or []:
            if baseline.get("baseline_id") == baseline_id:
                return "baseline", baseline
        return None, None
    listed = ([recommendation["primary"]] if recommendation.get("primary") else []) \
        + list(recommendation.get("alternatives") or [])
    for item in listed:
        if item.get("repo_id", "").lower() == str(repo_id).lower():
            return "model", item
    for item in recommendation.get("provisional") or []:
        if item.get("repo_id", "").lower() == str(repo_id).lower():
            return "provisional", item
    return None, None


def check_decision(recommendation, rec_source, repo_id=None, baseline_id=None, report_path=None,
                   accept_conditions=False, acknowledge_license=False, acknowledge_gated=False,
                   policy_loader=None):
    """Run every decision-time check. Returns (checks, context) and writes nothing."""
    if (repo_id is None) == (baseline_id is None):
        raise DecisionError("choose exactly one: a model repo id or a baseline id")
    checks = []
    kind, item = _find_choice(recommendation, repo_id, baseline_id)
    if kind == "model":
        checks.append(_check("recommendation", PASS, f"{item['repo_id']} is the {item.get('role')} "
                                                     f"(score {item.get('score')})"))
    elif kind == "baseline":
        checks.append(_check("recommendation", PASS, f"non-pretrained baseline {baseline_id}"))
    elif kind == "provisional":
        checks.append(_check("recommendation", FAIL, f"{repo_id} is only PROVISIONAL (not cleared by the "
                                                     "competition policy; UNKNOWN is never permission)"))
    else:
        what = baseline_id if baseline_id is not None else repo_id
        checks.append(_check("recommendation", FAIL, f"{what} is not a recommended model or baseline in this "
                                                     "recommendation"))
    context = {"kind": kind, "item": item, "model": None, "report": None, "report_source": None}
    if kind == "baseline":
        for name in ("report_unchanged", "competition", "policy_unchanged", "pinned_revision", "conditions",
                     "license", "gated"):
            checks.append(_check(name, SKIP, "baseline: no pretrained weights to install"))
        return checks, context

    source = recommendation.get("source") or {}
    path = report_path or source.get("path")
    report = None
    if not path:
        checks.append(_check("report_unchanged", FAIL, "the recommendation does not name its Stage 10 report; "
                                                       "give --report"))
    else:
        try:
            report, report_source = load_discovery_report(path)
            context["report"], context["report_source"] = report, report_source
            same = report_source["sha256"] == source.get("sha256")
            checks.append(_check("report_unchanged", same,
                                 "Stage 10 report unchanged since the recommendation" if same else
                                 "the Stage 10 report changed after the recommendation; run recommend again"))
        except (ValueError, OSError) as error:
            checks.append(_check("report_unchanged", FAIL, f"cannot read the Stage 10 report: {error}"))

    model = None
    if report is not None and item is not None:
        model = next((m for m in report["models"] if m["repo_id"].lower() == item["repo_id"].lower()), None)
    context["model"] = model
    if model is None:
        checks.append(_check("competition", FAIL, "model not found in the Stage 10 report"))
    else:
        policy = report.get("policy") if isinstance(report.get("policy"), dict) else None
        verified = bool(policy and policy.get("verified_by_user") is True)
        overall, _ = derive_overall(model, verified)
        ok = overall in (OVERALL_CANDIDATE, OVERALL_CONDITIONS)
        checks.append(_check("competition", ok, f"policy {model['competition'].get('status')}, overall {overall}"
                             + ("" if ok else "; only ALLOWED / RESTRICTED under a verified policy can be chosen")))

    policy = (report or {}).get("policy") if isinstance((report or {}).get("policy"), dict) else None
    if policy is None:
        checks.append(_check("policy_unchanged", FAIL, "the Stage 10 report has no policy"))
    elif not policy.get("path"):
        checks.append(_check("policy_unchanged", FAIL, "the report's policy has no file path to re-check"))
    else:
        try:
            if policy_loader is None:
                from src.model_discovery.competition_policy import load_model_policy as policy_loader
            current = policy_loader(policy["path"])
            same = current.sha256 == policy.get("sha256")
            checks.append(_check("policy_unchanged", same, "policy file unchanged" if same else
                                 "the policy file changed after the Stage 10 report; run the report again"))
        except (ValueError, OSError) as error:
            checks.append(_check("policy_unchanged", FAIL, f"cannot re-read the policy file: {error}"))

    if model is None:
        for name in ("pinned_revision", "conditions", "license", "gated"):
            checks.append(_check(name, FAIL, "model not found in the Stage 10 report"))
        return checks, context

    revision = model.get("revision")
    if model.get("source") == "local":
        ok = bool(model.get("local_path"))
        checks.append(_check("pinned_revision", ok, f"local model at {model.get('local_path')}" if ok else
                             "local model without a local path"))
    else:
        ok = isinstance(revision, str) and SHA_RE.match(revision) is not None
        checks.append(_check("pinned_revision", ok, f"commit {revision}" if ok else
                             f"revision {revision!r} is not a 40-character commit sha; get it with "
                             "'python -m src.model_discovery info REPO --online' and run Stage 10 again"))

    conditions = list(model["competition"].get("conditions") or [])
    if conditions:
        checks.append(_check("conditions", bool(accept_conditions),
                             f"{len(conditions)} condition(s) accepted" if accept_conditions else
                             f"{len(conditions)} condition(s) must be accepted (--accept-conditions): "
                             + "; ".join(conditions)))
    else:
        checks.append(_check("conditions", SKIP, "no conditions"))
    license_info = model.get("license") or {}
    if license_info.get("review_required"):
        checks.append(_check("license", bool(acknowledge_license),
                             f"license {license_info.get('category')} ({license_info.get('text')}) "
                             + ("acknowledged" if acknowledge_license else
                                "needs review: read it, then add --acknowledge-license")))
    else:
        checks.append(_check("license", SKIP, f"license {license_info.get('category')} needs no extra review"))
    gated = (model.get("metadata") or {}).get("gated") if isinstance(model.get("metadata"), dict) else None
    if gated in ("auto", "manual"):
        checks.append(_check("gated", bool(acknowledge_gated),
                             f"gated ({gated}) " + ("terms acknowledged" if acknowledge_gated else
                                                    "access terms must be accepted on the Hub; add "
                                                    "--acknowledge-gated")))
    else:
        checks.append(_check("gated", SKIP, "not gated"))
    return checks, context


def _install_manifest(context):
    model = context["model"]
    hardware = model.get("hardware") if isinstance(model.get("hardware"), dict) else {}
    disk = None
    for entry in hardware.values():
        if isinstance(entry, dict) and isinstance(entry.get("required"), dict):
            value = entry["required"].get("disk_gb")
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                disk = value
                break
    local = bool(model.get("weights_available_locally"))
    return {
        "schema": MANIFEST_SCHEMA,
        "phase": PHASE_11_5,
        "status": "PENDING_STAGE_12",
        "created_at": _now(),
        "source": model.get("source"),
        "repo_id": model["repo_id"],
        "revision": model.get("revision"),
        "url": model.get("url"),
        "local_path": model.get("local_path"),
        "weights_available_locally": local,
        "download_needed": not local,
        "allow_patterns": list(WEIGHT_PATTERNS),
        "fallback_patterns": list(FALLBACK_PATTERNS),
        "prefer_safetensors": True,
        "estimated_download_gb": None if local else disk,
        "gated": (model.get("metadata") or {}).get("gated") if isinstance(model.get("metadata"), dict) else None,
        "license": dict(model.get("license") or {}),
        "notes": ["Stage 11 does not download anything; Stage 12 must download only this repo id at this revision",
                  "prefer .safetensors; .bin / .pt files can run code when loaded with pickle"],
    }


def _baseline_manifest(baseline):
    return {"schema": MANIFEST_SCHEMA, "phase": PHASE_11_5, "status": "NOTHING_TO_DOWNLOAD", "created_at": _now(),
            "source": "baseline", "baseline_id": baseline["baseline_id"], "repo_id": None, "revision": None,
            "download_needed": False, "dependencies": list(baseline.get("dependencies") or []),
            "project_module": baseline.get("project_module"),
            "notes": ["non-pretrained baseline: no weights to install; check the Python dependencies"]}


def render_decision(decision):
    lines = ["# Model Decision", "", f"Phase {decision['phase']}, decided {decision['decided_at']}"
             + (f" by {decision['decided_by']}" if decision.get("decided_by") else "") + ".", ""]
    choice = decision["choice"]
    if choice["kind"] == "baseline":
        lines.append(f"**Chosen: non-pretrained baseline {choice['baseline_id']}** ({choice.get('name')})")
    else:
        lines.append(f"**Chosen: {choice['repo_id']}** at revision {choice.get('revision')} "
                     f"({choice.get('role')}, score {choice.get('score')})")
    lines += ["", "| Check | Status | Detail |", "|---|---|---|"]
    for check in decision["checks"]:
        lines.append(f"| {check['check']} | {check['status']} | {str(check['detail']).replace('|', '/')} |")
    if decision.get("conditions_accepted"):
        lines += ["", "Conditions accepted:"] + [f"- {c}" for c in decision["conditions_accepted"]]
    if decision.get("note"):
        lines += ["", f"Note: {decision['note']}"]
    hashes = decision["hashes"]
    lines += ["", "Hashes (SHA-256):", f"- recommendation: {hashes.get('recommendation')}",
              f"- Stage 10 report: {hashes.get('report')}", f"- policy: {hashes.get('policy')}",
              f"- install manifest: {hashes.get('install_manifest')}", "",
              "Next: Stage 12 installs from install_manifest.json after verify_decision passes. "
              "Nothing was downloaded."]
    return "\n".join(lines) + "\n"


def decide(recommendation_path, output_dir, repo_id=None, baseline_id=None, report_path=None,
           accept_conditions=False, acknowledge_license=False, acknowledge_gated=False, decided_by=None,
           note=None, audit_log=None, policy_loader=None, dry_run=False):
    """Check and record a decision. Returns the decision dict (and writes files unless dry_run)."""
    recommendation, rec_source = load_recommendation_with_hash(recommendation_path)
    for name, value in (("decided_by", decided_by), ("note", note)):
        if value is not None and (not isinstance(value, str) or len(value) > 500):
            raise DecisionError(f"{name} must be text up to 500 characters")
    folder = Path(output_dir)
    if not dry_run and folder.exists() and (not folder.is_dir() or any(folder.iterdir())):
        raise DecisionError(f"output folder must be new or empty: {folder}")
    checks, context = check_decision(recommendation, rec_source, repo_id, baseline_id, report_path,
                                     accept_conditions, acknowledge_license, acknowledge_gated, policy_loader)
    failed = [c for c in checks if c["status"] == FAIL]
    if failed:
        raise DecisionError("decision refused, nothing was written: "
                            + "; ".join(f"{c['check']}: {c['detail']}" for c in failed), failed)
    if context["kind"] == "baseline":
        item = context["item"]
        manifest = _baseline_manifest(item)
        choice = {"kind": "baseline", "baseline_id": item["baseline_id"], "name": item.get("name")}
        report_sha = policy_sha = None
        training = {"hint": item.get("training_hint")}
        conditions = []
    else:
        item, model = context["item"], context["model"]
        manifest = _install_manifest(context)
        choice = {"kind": "model", "repo_id": model["repo_id"], "revision": model.get("revision"),
                  "source": model.get("source"), "role": item.get("role"), "score": item.get("score"),
                  "competition_status": model["competition"].get("status"),
                  "suggested_mode": item.get("suggested_mode"), "family": item.get("family")}
        report_sha = context["report_source"]["sha256"]
        policy_sha = (context["report"].get("policy") or {}).get("sha256")
        training = item.get("training_plan")
        conditions = list(model["competition"].get("conditions") or [])
    manifest_text = json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    decision = {
        "schema": DECISION_SCHEMA,
        "phase": PHASE_11_5,
        "decided_at": _now(),
        "decided_by": decided_by,
        "note": note,
        "choice": choice,
        "checks": checks,
        "conditions_accepted": conditions if accept_conditions else [],
        "acknowledged": {"license": bool(acknowledge_license), "gated": bool(acknowledge_gated)},
        "training_plan": training,
        "hashes": {"recommendation": rec_source["sha256"], "report": report_sha, "policy": policy_sha,
                   "install_manifest": _sha_bytes(manifest_text.encode("utf-8"))},
        "sources": {"recommendation": rec_source["path"],
                    "report": (context.get("report_source") or {}).get("path")},
    }
    if dry_run:
        return decision
    folder.mkdir(parents=True, exist_ok=True)
    written = _write_lf(folder / MANIFEST_FILE, manifest_text)
    if written != decision["hashes"]["install_manifest"]:
        raise DecisionError("install manifest hash mismatch after writing")
    _write_lf(folder / DECISION_FILE, json.dumps(decision, indent=2, ensure_ascii=False) + "\n")
    _write_lf(folder / SUMMARY_FILE, render_decision(decision))
    if audit_log:
        log = Path(audit_log)
        log.parent.mkdir(parents=True, exist_ok=True)
        entry = {"decided_at": decision["decided_at"], "decided_by": decided_by, "choice": choice,
                 "folder": str(folder), "decision_sha256": _sha_file(folder / DECISION_FILE)}
        with log.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return decision


def load_decision(path):
    path = Path(path)
    if path.is_dir():
        path = path / DECISION_FILE
    if not path.is_file():
        raise DecisionError(f"no {DECISION_FILE} at {path}")
    data = json.loads(path.read_bytes().decode("utf-8-sig"))
    if not isinstance(data, dict) or data.get("schema") != DECISION_SCHEMA:
        raise DecisionError("not a Stage 11 model decision")
    return data


def verify_decision(folder, check_sources=True):
    """Re-check a decision folder before Stage 12 uses it. Returns a list of problems (empty = OK)."""
    folder = Path(folder)
    problems = []
    try:
        decision = load_decision(folder)
    except (DecisionError, ValueError, OSError) as error:
        return [str(error)]
    manifest_path = folder / MANIFEST_FILE
    if not manifest_path.is_file():
        return [f"{MANIFEST_FILE} missing"]
    if _sha_file(manifest_path) != decision["hashes"].get("install_manifest"):
        problems.append("install_manifest.json was changed after the decision")
    try:
        manifest = json.loads(manifest_path.read_bytes().decode("utf-8-sig"))
    except (ValueError, OSError):
        manifest = {}
        problems.append("install_manifest.json is not valid JSON")
    choice = decision.get("choice") or {}
    if choice.get("kind") == "model" and (manifest.get("repo_id") != choice.get("repo_id")
                                          or manifest.get("revision") != choice.get("revision")):
        problems.append("manifest repo id / revision differ from the decision")
    if any(c.get("status") == FAIL for c in decision.get("checks") or []):
        problems.append("the decision record contains a failed check")
    if check_sources:
        for name, key in (("recommendation", "recommendation"), ("report", "report")):
            path = (decision.get("sources") or {}).get(key)
            expected = decision["hashes"].get(key)
            if path and expected:
                if not Path(path).is_file():
                    problems.append(f"{name} file not found: {path}")
                elif _sha_file(path) != expected:
                    problems.append(f"the {name} file changed after the decision: {path}")
    return problems
