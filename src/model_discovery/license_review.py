"""License and metadata review of discovered models (Stage 10, Phase 10.3).

This is a transparent heuristic, NOT legal advice. It maps the license
identifier published on a model card to a category from a fixed table
(``LICENSE_TABLE``) and reports what the table says about commercial
use, attribution, share-alike, and use restrictions. Anything outside
the table is ``custom`` or ``unknown``. A person must read the actual
license text (and the competition rules) before a model is used.

Categories (``LICENSE_CATEGORIES``):

* ``permissive``       MIT, Apache-2.0, BSD, CC-BY, CC0, ...
* ``weak_copyleft``    LGPL, MPL, EPL, CDLA-Sharing, ...
* ``copyleft``         GPL, AGPL, CC-BY-SA, ODbL, ...
* ``non_commercial``   CC-BY-NC*, research-only licenses
* ``use_restricted``   OpenRAIL family, Llama / Gemma community
                       licenses and similar: usage restrictions or
                       extra terms, commercial use conditional
* ``custom``           "other" or an unknown identifier
* ``unknown``          no license published

Several identifiers on one card are reviewed together and the most
restrictive category is reported (a conservative reading; the card may
mean a choice between them).

The metadata review adds: gated-access terms (not reviewed), base-model
lineage (the base model's license, when its record is known, and a
flag when the derived model looks less restrictive than its base),
training / fine-tuning datasets (external-data rules are Phase 10.4),
and model-card completeness.

Competition policy is NOT evaluated here: ``competition_status`` stays
UNKNOWN, and UNKNOWN is never permission.
"""

import argparse
import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

from src.model_discovery.model_card import (
    POLICY_UNKNOWN,
    ModelCardError,
    ModelCardRecord,
    utc_now_iso,
)

PHASE_10_3 = "10.3"
DISCLAIMER = (
    "Heuristic license and metadata review, not legal advice. Categories come "
    "from a fixed table of license identifiers; read the license text and the "
    "competition rules before using a model. Competition status stays UNKNOWN "
    "(Phase 10.4), and UNKNOWN is never permission."
)

PERMISSIVE = "permissive"
WEAK_COPYLEFT = "weak_copyleft"
COPYLEFT = "copyleft"
NON_COMMERCIAL = "non_commercial"
USE_RESTRICTED = "use_restricted"
CUSTOM = "custom"
UNKNOWN = "unknown"
LICENSE_CATEGORIES = (PERMISSIVE, WEAK_COPYLEFT, COPYLEFT, NON_COMMERCIAL, USE_RESTRICTED, CUSTOM, UNKNOWN)
# Higher = more restrictive / less certain. Used to combine several licenses.
RESTRICTIVENESS = {PERMISSIVE: 0, WEAK_COPYLEFT: 1, COPYLEFT: 2, USE_RESTRICTED: 3,
                   NON_COMMERCIAL: 4, CUSTOM: 5, UNKNOWN: 6}

ALLOWED = "allowed"
CONDITIONAL = "conditional"
NOT_ALLOWED = "not_allowed"
COMMERCIAL_UNKNOWN = "unknown"


@dataclass(frozen=True)
class LicenseInfo:
    category: str
    commercial_use: str
    attribution: bool | None
    share_alike: bool | None
    use_restrictions: bool | None
    note: str = ""


def _p(note=""):
    return LicenseInfo(PERMISSIVE, ALLOWED, True, False, False, note)


def _weak(note=""):
    return LicenseInfo(WEAK_COPYLEFT, ALLOWED, True, True, False, note or "file/library-level share-alike")


def _copyleft(note=""):
    return LicenseInfo(COPYLEFT, ALLOWED, True, True, False, note or "derivatives must use the same license")


def _nc(note="", share_alike=False):
    return LicenseInfo(NON_COMMERCIAL, NOT_ALLOWED, True, share_alike, True, note or "non-commercial use only")


def _rail(note=""):
    return LicenseInfo(USE_RESTRICTED, CONDITIONAL, True, None, True,
                       note or "use-based restrictions must be passed on to users")


def _community(note):
    return LicenseInfo(USE_RESTRICTED, CONDITIONAL, True, None, True, note)


# Hugging Face license identifiers (model card ``license:`` values) known
# at delivery time. Unlisted identifiers are reported as ``custom``.
LICENSE_TABLE = {
    "apache-2.0": _p(), "mit": _p(), "bsd": _p(), "bsd-2-clause": _p(), "bsd-3-clause": _p(),
    "bsd-3-clause-clear": _p(), "isc": _p(), "zlib": _p(), "bsl-1.0": _p(), "afl-3.0": _p(),
    "artistic-2.0": _p(), "ecl-2.0": _p(), "postgresql": _p(), "ncsa": _p(), "ms-pl": _p(),
    "unlicense": LicenseInfo(PERMISSIVE, ALLOWED, False, False, False, "public-domain dedication"),
    "wtfpl": LicenseInfo(PERMISSIVE, ALLOWED, False, False, False, ""),
    "cc0-1.0": LicenseInfo(PERMISSIVE, ALLOWED, False, False, False, "public-domain dedication"),
    "pddl": LicenseInfo(PERMISSIVE, ALLOWED, False, False, False, "public-domain dedication (data)"),
    "cc-by-2.0": _p(), "cc-by-2.5": _p(), "cc-by-3.0": _p(), "cc-by-4.0": _p(),
    "cdla-permissive-1.0": _p("data license"), "cdla-permissive-2.0": _p("data license"),
    "odc-by": _p("data license"), "etalab-2.0": _p(), "openmdw-1.0": _p(),
    "lgpl": _weak(), "lgpl-2.1": _weak(), "lgpl-3.0": _weak(), "lgpl-lr": _weak(),
    "mpl-2.0": _weak(), "epl-1.0": _weak(), "epl-2.0": _weak(), "eupl-1.1": _weak(),
    "eupl-1.2": _weak(), "osl-3.0": _weak(), "cdla-sharing-1.0": _weak("data license"),
    "lppl-1.3c": _weak(), "ofl-1.1": _weak("font license"),
    "gpl": _copyleft(), "gpl-2.0": _copyleft(), "gpl-3.0": _copyleft(),
    "agpl-3.0": _copyleft("network use also triggers share-alike"), "gfdl": _copyleft(),
    "cc-by-sa-3.0": _copyleft(), "cc-by-sa-4.0": _copyleft(), "odbl": _copyleft("data license"),
    "cc-by-nd-4.0": LicenseInfo(USE_RESTRICTED, ALLOWED, True, False, True,
                                "no derivatives: fine-tuning or sharing changed weights may not be allowed"),
    "cc-by-nc-2.0": _nc(), "cc-by-nc-3.0": _nc(), "cc-by-nc-4.0": _nc(),
    "cc-by-nc-sa-2.0": _nc(share_alike=True), "cc-by-nc-sa-3.0": _nc(share_alike=True),
    "cc-by-nc-sa-4.0": _nc(share_alike=True),
    "cc-by-nc-nd-3.0": _nc("non-commercial, no derivatives"),
    "cc-by-nc-nd-4.0": _nc("non-commercial, no derivatives"),
    "fair-noncommercial-research-license": _nc("non-commercial research only"),
    "h-research": _nc("research only"), "intel-research": _nc("research only"),
    "apple-ascl": LicenseInfo(CUSTOM, COMMERCIAL_UNKNOWN, None, None, None, "Apple sample code license: read the text"),
    "apple-amlr": _nc("Apple research license"),
    "c-uda": _nc("computational use of data only"),
    "deepfloyd-if-license": _nc("research license with restrictions"),
    "openrail": _rail(), "openrail++": _rail(), "bigscience-openrail-m": _rail(),
    "creativeml-openrail-m": _rail(), "bigcode-openrail-m": _rail(),
    "bigscience-bloom-rail-1.0": _rail(),
    "llama2": _community("Llama 2 community license: acceptable-use policy, user-count threshold"),
    "llama3": _community("Llama 3 community license: acceptable-use policy, naming and user-count terms"),
    "llama3.1": _community("Llama 3.1 community license: acceptable-use policy, naming and user-count terms"),
    "llama3.2": _community("Llama 3.2 community license: acceptable-use policy, regional terms"),
    "llama3.3": _community("Llama 3.3 community license: acceptable-use policy"),
    "llama4": _community("Llama 4 community license: acceptable-use policy, regional terms"),
    "gemma": _community("Gemma terms of use: prohibited-use policy"),
    "cc": LicenseInfo(CUSTOM, COMMERCIAL_UNKNOWN, None, None, None, "Creative Commons variant not specified"),
    "other": LicenseInfo(CUSTOM, COMMERCIAL_UNKNOWN, None, None, None, "custom license: read the text"),
    "unknown": LicenseInfo(UNKNOWN, COMMERCIAL_UNKNOWN, None, None, None, "license declared unknown"),
}
# Words in custom license names that hint at a category (heuristic).
NAME_HINTS = (
    (("noncommercial", "non-commercial", "-nc-", "research-only", "research only"), NON_COMMERCIAL),
    (("llama", "gemma", "rail", "qwen", "acceptable-use"), USE_RESTRICTED),
)


@dataclass(frozen=True)
class LicenseAssessment:
    license_text: str | None
    license_ids: tuple
    category: str
    commercial_use: str
    attribution_required: bool | None
    share_alike: bool | None
    use_restrictions: bool | None
    source: str  # table | name_hint | none
    per_license: tuple = ()
    notes: tuple = ()
    review_required: bool = True

    def to_dict(self):
        data = asdict(self)
        data["license_ids"] = list(self.license_ids)
        data["per_license"] = [dict(item) for item in self.per_license]
        data["notes"] = list(self.notes)
        return data


def split_license_text(license_text):
    """'apache-2.0 OR mit' / 'other:custom-1' -> ['apache-2.0', 'mit'] / ['other:custom-1']."""
    if not license_text:
        return []
    parts = []
    for chunk in str(license_text).replace(",", " OR ").split(" OR "):
        text = chunk.strip().lower()
        if text and text not in parts:
            parts.append(text)
    return parts


def _classify_one(identifier):
    """Return (LicenseInfo, source, note) for one identifier."""
    base = identifier
    custom_name = None
    if identifier.startswith("other:"):
        base = "other"
        custom_name = identifier.split(":", 1)[1]
    info = LICENSE_TABLE.get(base)
    if info is not None and custom_name is None:
        return info, "table", info.note
    name = custom_name or identifier
    for words, category in NAME_HINTS:
        if any(word in name for word in words):
            commercial = NOT_ALLOWED if category == NON_COMMERCIAL else CONDITIONAL
            return (LicenseInfo(category, commercial, None, None, True,
                                f"custom license '{name}' looks {category.replace('_', '-')} from its name"),
                    "name_hint", f"custom license '{name}': category guessed from the name")
    return (LicenseInfo(CUSTOM, COMMERCIAL_UNKNOWN, None, None, None, f"custom license '{name}': read the text"),
            "custom", f"license '{name}' is not in the table")


def _merge_bool(values):
    if any(v is True for v in values):
        return True
    if values and all(v is False for v in values):
        return False
    return None


def classify_license(license_text):
    """Classify a license string as published on a card. Returns ``LicenseAssessment``."""
    identifiers = split_license_text(license_text)
    if not identifiers:
        return LicenseAssessment(
            license_text=None, license_ids=(), category=UNKNOWN, commercial_use=COMMERCIAL_UNKNOWN,
            attribution_required=None, share_alike=None, use_restrictions=None, source="none",
            notes=("no license published: treat as all rights reserved until clarified",),
        )
    infos, notes, sources, per_license = [], [], [], []
    for identifier in identifiers:
        info, source, note = _classify_one(identifier)
        infos.append(info)
        sources.append(source)
        per_license.append({"id": identifier, "category": info.category,
                            "commercial_use": info.commercial_use, "source": source})
        if note:
            notes.append(f"{identifier}: {note}")
    worst = max(infos, key=lambda i: RESTRICTIVENESS[i.category])
    commercial_order = {ALLOWED: 0, CONDITIONAL: 1, COMMERCIAL_UNKNOWN: 2, NOT_ALLOWED: 3}
    commercial = max((i.commercial_use for i in infos), key=lambda c: commercial_order[c])
    if len(identifiers) > 1:
        notes.append("several licenses listed: the most restrictive one is reported "
                     "(the card may offer a choice; check it)")
    source = "table" if all(s == "table" for s in sources) else (
        "name_hint" if "name_hint" in sources else "custom")
    review = not (worst.category == PERMISSIVE and source == "table")
    return LicenseAssessment(
        license_text=license_text, license_ids=tuple(identifiers), category=worst.category,
        commercial_use=commercial,
        attribution_required=_merge_bool([i.attribution for i in infos]),
        share_alike=_merge_bool([i.share_alike for i in infos]),
        use_restrictions=_merge_bool([i.use_restrictions for i in infos]),
        source=source, per_license=tuple(per_license), notes=tuple(notes), review_required=review,
    )


# ---------------------------------------------------------------------------
# Metadata review
# ---------------------------------------------------------------------------

CARD_FIELDS = ("license", "pipeline_tag", "architecture", "library", "datasets", "revision",
               "safetensors", "model_card_file")


def card_completeness(record):
    """Return (score 0..1, missing field names) for a record."""
    present = {
        "license": record.license is not None,
        "pipeline_tag": record.pipeline_tag is not None,
        "architecture": bool(record.architectures or record.model_type),
        "library": record.library_name is not None,
        "datasets": bool(record.datasets),
        "revision": record.revision is not None,
        "safetensors": record.has_safetensors,
        "model_card_file": any(f.path.lower() == "readme.md" for f in record.files),
    }
    fields = list(CARD_FIELDS)
    if record.modality in ("text", "multimodal") or (record.pipeline_tag or "").startswith(
            ("text", "token", "fill-mask", "summarization", "translation", "automatic-speech")):
        fields.append("languages")
        present["languages"] = bool(record.languages)
    missing = tuple(name for name in fields if not present[name])
    return round(1 - len(missing) / len(fields), 4), missing


@dataclass
class MetadataReview:
    repo_id: str
    source: str
    revision: str | None
    license: LicenseAssessment
    gated: str
    lineage: list = field(default_factory=list)
    datasets: tuple = ()
    card_completeness: float = 0.0
    missing_fields: tuple = ()
    flags: list = field(default_factory=list)
    competition_status: str = POLICY_UNKNOWN

    def to_dict(self):
        return {"repo_id": self.repo_id, "source": self.source, "revision": self.revision,
                "license": self.license.to_dict(), "gated": self.gated,
                "lineage": [dict(item) for item in self.lineage], "datasets": list(self.datasets),
                "card_completeness": self.card_completeness,
                "missing_fields": list(self.missing_fields), "flags": list(self.flags),
                "competition_status": self.competition_status}


def review_record(record, known_records=None):
    """Review one ``ModelCardRecord``. ``known_records`` maps repo id -> record
    (for example the other discovery results) and is used for base-model lineage."""
    if not isinstance(record, ModelCardRecord):
        raise ModelCardError("record must be a ModelCardRecord")
    known = {k.lower(): v for k, v in (known_records or {}).items()}
    assessment = classify_license(record.license)
    flags = []
    if assessment.category == UNKNOWN:
        flags.append("no license")
    elif assessment.category == NON_COMMERCIAL:
        flags.append("non-commercial license")
    elif assessment.category == USE_RESTRICTED:
        flags.append("license with use restrictions")
    elif assessment.category == CUSTOM:
        flags.append("custom license: read the text")
    elif assessment.category == COPYLEFT:
        flags.append("copyleft license")
    if record.gated in ("auto", "manual"):
        flags.append(f"gated ({record.gated}): access terms must be accepted on the Hub; terms not reviewed")

    lineage = []
    for base_id in record.base_models:
        base = known.get(str(base_id).lower())
        if base is None:
            lineage.append({"base_model": base_id, "known": False, "license": None, "category": None})
            flags.append(f"base model {base_id}: license not checked (record not available)")
            continue
        base_assessment = classify_license(base.license)
        lineage.append({"base_model": base_id, "known": True, "license": base.license,
                        "category": base_assessment.category})
        if RESTRICTIVENESS[base_assessment.category] > RESTRICTIVENESS[assessment.category]:
            flags.append(f"base model {base_id} has a more restrictive license "
                         f"({base_assessment.category}) than this model ({assessment.category})")
    if record.datasets:
        flags.append("lists training / fine-tuning datasets: external-data rules may apply (Phase 10.4)")
    completeness, missing = card_completeness(record)
    if completeness < 0.5:
        flags.append("sparse model card")
    return MetadataReview(
        repo_id=record.repo_id, source=record.source, revision=record.revision, license=assessment,
        gated=record.gated, lineage=lineage, datasets=tuple(record.datasets),
        card_completeness=completeness, missing_fields=missing, flags=flags,
        competition_status=record.competition_status,
    )


def review_records(records, client=None, max_base_lookups=10):
    """Review many records. Base models not in ``records`` are looked up with
    ``client.get_model`` (cache, or network if the client allows it), at
    most ``max_base_lookups`` times. Returns (reviews, warnings)."""
    records = list(records)
    known = {r.repo_id: r for r in records}
    warnings = []
    if client is not None:
        lookups = 0
        for record in records:
            for base_id in record.base_models:
                if base_id in known or str(base_id).lower() in {k.lower() for k in known}:
                    continue
                if lookups >= max_base_lookups:
                    warnings.append(f"base model lookups stopped after {max_base_lookups}")
                    break
                lookups += 1
                try:
                    known[base_id] = client.get_model(base_id, files_metadata=False)
                except Exception as error:  # offline, not found, invalid id, network
                    warnings.append(f"base model {base_id}: {error}")
    return [review_record(r, known) for r in records], warnings


def summarize_reviews(reviews):
    counts = {c: 0 for c in LICENSE_CATEGORIES}
    for review in reviews:
        counts[review.license.category] += 1
    return {"models": len(reviews), "by_category": counts,
            "review_required": sum(1 for r in reviews if r.license.review_required),
            "gated": sum(1 for r in reviews if r.gated in ("auto", "manual"))}


def build_review_report(reviews, warnings=()):
    return {"phase": PHASE_10_3, "created_at": utc_now_iso(), "disclaimer": DISCLAIMER,
            "summary": summarize_reviews(reviews), "warnings": list(warnings),
            "reviews": [r.to_dict() for r in reviews]}


def records_from_report(data):
    """Read records from a Phase 10.1 search / info or Phase 10.2 discover JSON."""
    if not isinstance(data, dict):
        raise ModelCardError("report must be a JSON object")
    raw = []
    if isinstance(data.get("record"), dict):
        raw.append(data["record"])
    for item in data.get("records") or []:
        raw.append(item)
    for item in data.get("ranked") or []:
        if isinstance(item, dict) and isinstance(item.get("record"), dict):
            raw.append(item["record"])
    if not raw:
        raise ModelCardError("no records found in the report")
    return [ModelCardRecord.from_dict(item) for item in raw]


# ---------------------------------------------------------------------------
# CLI: python -m src.model_discovery assess ...
# ---------------------------------------------------------------------------

def build_parser():
    from src.model_discovery.hub_client import DEFAULT_CACHE_DIR

    parser = argparse.ArgumentParser(
        prog="python -m src.model_discovery assess",
        description="Phase 10.3 heuristic license and metadata review (not legal advice). "
                    "Offline by default; add --online to fetch model info from the Hub.")
    parser.add_argument("repo_ids", nargs="*", help="Hub repo ids to review")
    parser.add_argument("--report", help="JSON from 'search', 'info' or 'discover' (reviewed offline)")
    parser.add_argument("--revision")
    parser.add_argument("--online", action="store_true")
    parser.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    parser.add_argument("--max-base-lookups", type=int, default=10)
    parser.add_argument("--output", help="write JSON to this NEW file instead of stdout")
    return parser


def main(argv=None, transport=None):
    args = build_parser().parse_args(argv)
    from src.model_discovery.hub_client import (
        DiscoveryConfig,
        DiscoveryError,
        HubDiscoveryClient,
        _write_output,
    )

    try:
        if not args.repo_ids and not args.report:
            raise ValueError("give repo ids or --report")
        client = HubDiscoveryClient(DiscoveryConfig(allow_network=args.online, cache_dir=args.cache_dir),
                                    transport=transport)
        records = []
        if args.report:
            records.extend(records_from_report(json.loads(Path(args.report).read_text(encoding="utf-8"))))
        for repo_id in args.repo_ids:
            records.append(client.get_model(repo_id, args.revision))
        reviews, warnings = review_records(records, client, args.max_base_lookups)
        _write_output(build_review_report(reviews, warnings), args.output)
    except (DiscoveryError, ModelCardError, OSError, ValueError) as error:
        print(f"Discovery error: {error}", file=sys.stderr)
        return 2
    return 0
