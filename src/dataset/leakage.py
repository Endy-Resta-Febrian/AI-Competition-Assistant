"""Find columns that hold the answer by looking at their values, not their names."""

import numpy as np
import pandas as pd

MIN_ROWS = 20
MIN_ROWS_FOR_PROOF = 100    # a smaller table can have the same order by chance
MIN_DISTINCT = 20
SAME_ORDER = 0.999999
NEARLY_SAME_ORDER = 0.99
ROUNDING = range(-12, 7)    # from trillions to six decimals


def _is_rounding(feature, target):
    if feature.nunique() < 10:
        return False
    scale = max(1.0, float(target.abs().max()))
    return any(
        np.allclose(feature, target.round(digits), rtol=0, atol=1e-9 * scale)
        for digits in ROUNDING
    )


def _is_renaming(feature, target):
    """Every value belongs to one class and every class to one value."""
    if feature.nunique() != target.nunique():
        return False
    pairs = pd.DataFrame({"feature": feature, "target": target})
    return len(pairs.drop_duplicates()) == target.nunique()


def _check_number(feature, target):
    enough = len(feature) > MIN_ROWS_FOR_PROOF
    if np.array_equal(feature, target):
        return "proven", "Isinya sama persis dengan target."
    if _is_rounding(feature, target):
        return (
            "proven" if enough else "suspected",
            "Isinya adalah nilai target yang dibulatkan.",
        )
    if feature.nunique() < MIN_DISTINCT:
        return None
    correlation = abs(feature.rank().corr(target.rank()))
    if correlation > SAME_ORDER:
        return "proven" if enough else "suspected", "Urutannya sama persis dengan target."
    if correlation > NEARLY_SAME_ORDER:
        return "suspected", (
            f"Urutannya hampir sama dengan target (korelasi {correlation:.4f})."
        )
    return None


def find_target_copies(dataframe, target, task_type=None):
    """[{"column", "level", "reason"}]; level is "proven" or "suspected".

    A number target is compared by order, so a log or another scale of it is
    found too. A class target is compared by its values, so a copy with other
    names, such as yes/no next to 1/0, is found too.
    """
    answers = dataframe[target]
    by_order = (
        task_type != "classification"
        and pd.api.types.is_numeric_dtype(answers)
        and not pd.api.types.is_bool_dtype(answers)
        and answers.nunique() >= MIN_DISTINCT
    )
    found = []

    for column in dataframe.columns:
        if column == target:
            continue
        values = dataframe[column]
        is_number = (
            pd.api.types.is_numeric_dtype(values)
            and not pd.api.types.is_bool_dtype(values)
        )
        if by_order and not is_number:
            continue

        known = values.notna() & answers.notna()
        if by_order:
            known &= np.isfinite(values.astype(float))
            known &= np.isfinite(answers.astype(float))
        if known.sum() < MIN_ROWS:
            continue

        feature, wanted = values[known], answers[known]
        if by_order:
            result = _check_number(feature.astype(float), wanted.astype(float))
        elif wanted.nunique() > 1 and _is_renaming(feature, wanted):
            level = "proven" if known.sum() > MIN_ROWS_FOR_PROOF else "suspected"
            result = level, "Setiap nilainya berpasangan tepat dengan satu nilai target."
        else:
            result = None

        if result is not None:
            found.append(
                {"column": column, "level": result[0], "reason": result[1]}
            )

    return found
