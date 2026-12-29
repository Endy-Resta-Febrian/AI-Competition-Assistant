"""The feature analyses of this package in one bounded summary for ``/eda``.

Strength is 0 to 1 for every kind of feature: the correlation of a number, the
root of eta squared for categories against a number, Cramer's V for categories
against classes. Large tables are sampled and only the strongest features are
paired, so the time stays short; every limit that was used is in ``notes``.
"""

import math

from src.dataset.schema_profiler import UniversalSchemaProfiler
from src.features.interaction import FeatureInteractionAnalyzer
from src.features.redundancy import FeatureRedundancyAnalyzer
from src.features.relationship import FeatureTargetRelationshipAnalyzer

MAX_ROWS = 20_000
MAX_INTERACTION_ROWS = 5_000
MAX_PAIRED_FEATURES = 40
MAX_INTERACTION_FEATURES = 8
MIN_INTERACTION_EFFECT = 0.01       # significant but smaller than this helps no model
SQUARED_EFFECTS = {"eta_squared", "epsilon_squared"}


def _strength(methods):
    """The strongest effect size on a 0 to 1 scale; mutual information has no such scale."""
    found = []
    for name, result in methods.items():
        effect, kind = result.get("effect_size"), result.get("effect_size_name")
        if effect is None or kind == "mutual_information":
            continue
        effect = math.sqrt(max(0.0, effect)) if kind in SQUARED_EFFECTS else abs(effect)
        if math.isfinite(effect):
            found.append((min(1.0, float(effect)), name))
    return max(found, default=(None, None))


def _sample(frame, rows, seed):
    return frame if len(frame) <= rows else frame.sample(rows, random_state=seed)


def summarize_features(dataframe, target=None, task_type=None, seed=42):
    """Relationship with the target, repeated information, and interactions."""
    notes = []
    frame = _sample(dataframe, MAX_ROWS, seed).rename(columns=str)     # the analyses name columns as text
    if len(frame) < len(dataframe):
        notes.append(f"Memakai sampel {len(frame)} dari {len(dataframe)} baris.")
    result = {"rows_used": len(frame), "relationships": [], "repeated_information": [],
              "high_vif": [], "interactions": [], "notes": notes}

    def attempt(label, analyze):
        """One analysis that cannot handle this table must not stop the others."""
        try:
            return analyze()
        except (ValueError, TypeError, ArithmeticError) as error:
            notes.append(f"{label} dilewati: {error}")
            return None

    roles = attempt("Analisis fitur", lambda: UniversalSchemaProfiler(frame).profile(target_column=target))
    if roles is None:
        return result
    columns = [item["column"] for item in roles["columns"]
               if item["semantic_role"] in {"numerical", "categorical", "ordinal", "datetime"}]

    if target is not None and task_type is not None:
        related = attempt("Hubungan dengan target", lambda: FeatureTargetRelationshipAnalyzer(
            frame, target, task_type, schema_profile=roles).analyze())
        for item in (related or {}).get("features", []):
            strength, method = _strength(item.get("methods") or {})
            if strength is not None:
                result["relationships"].append({
                    "feature": item["column"], "strength": strength, "method": method,
                    "significant": bool(item["methods"][method].get("significant_after_fdr"))})
        result["relationships"].sort(key=lambda item: -item["strength"])

    ranked = [item["feature"] for item in result["relationships"]]
    ranked += [column for column in columns if column not in ranked]
    paired = ranked[:MAX_PAIRED_FEATURES]
    if len(ranked) > len(paired):
        notes.append(f"Informasi berulang hanya diperiksa untuk {len(paired)} dari {len(ranked)} fitur.")

    def profile_of(names):
        return {**roles, "columns": [item for item in roles["columns"] if item["column"] in names]}

    twins = set()
    if len(paired) > 1:
        redundancy = attempt("Informasi berulang", lambda: FeatureRedundancyAnalyzer(
            frame[paired], schema_profile=profile_of(paired)).analyze())
        if redundancy:
            for item in redundancy["high_association_pairs"]:
                names = (item["feature_1"], item["feature_2"])
                twins.add(frozenset(names))
                result["repeated_information"].append({
                    "features": list(names), "strength": _strength(item["methods"])[0]})
            result["repeated_information"].sort(key=lambda item: -(item["strength"] or 0))
            result["high_vif"] = [
                {"feature": item["feature"], "vif": item["vif"]}
                for item in redundancy["vif"]["results"] if item["high_vif"]]

    strongest = paired[:MAX_INTERACTION_FEATURES]
    if target is not None and task_type is not None and len(strongest) > 1:
        if len(ranked) > len(strongest):
            notes.append(f"Interaksi hanya diperiksa di antara {len(strongest)} fitur terkuat.")
        names = [*strongest, target]
        small = _sample(frame[names], MAX_INTERACTION_ROWS, seed)
        found = attempt("Interaksi", lambda: FeatureInteractionAnalyzer(
            small, target, task_type, schema_profile=profile_of(names)).analyze())
        for item in (found or {}).get("significant_interactions", []):
            pair = (item["feature_1"], item["feature_2"])
            if frozenset(pair) in twins or (item["effect_size"] or 0) < MIN_INTERACTION_EFFECT:
                continue
            result["interactions"].append({
                "features": list(pair), "effect_size": item["effect_size"],
                "p_value_adjusted": item["p_value_adjusted"]})
        result["interactions"].sort(key=lambda item: -item["effect_size"])
    return result
