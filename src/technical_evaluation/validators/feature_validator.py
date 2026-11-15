from dataclasses import dataclass, asdict

import pandas as pd
from pandas.api.types import is_numeric_dtype


@dataclass
class FeatureValidationResult:
    status: str
    checks: dict
    issues: list

    def to_dict(self):
        return asdict(self)


class FeatureValidator:
    """
    Read-only validation of feature declarations and feature roles.
    Supported roles: numerical, categorical, ordinal.
    """

    VALID_ROLES = {"numerical", "categorical", "ordinal"}

    def validate(
        self,
        df: pd.DataFrame,
        feature_columns: list,
        id_column=None,
        target_column=None,
        numerical_columns=None,
        categorical_columns=None,
        ordinal_columns=None,
        excluded_columns=None,
        unresolved_columns=None,
    ) -> FeatureValidationResult:

        numerical_columns = numerical_columns or []
        categorical_columns = categorical_columns or []
        ordinal_columns = ordinal_columns or []
        excluded_columns = excluded_columns or []
        unresolved_columns = unresolved_columns or []

        checks = {}
        issues = []
        status = "PASS"

        def add_issue(level, message):
            nonlocal status
            issues.append({"level": level, "message": message})

            if level == "FAIL":
                status = "FAIL"
            elif level == "WARNING" and status == "PASS":
                status = "WARNING"

        if not isinstance(df, pd.DataFrame):
            return FeatureValidationResult(
                status="FAIL",
                checks={"dataframe_valid": False},
                issues=[{
                    "level": "FAIL",
                    "message": "Input data must be a pandas DataFrame.",
                }],
            )

        checks["dataframe_valid"] = True

        if df.columns.duplicated().any():
            duplicates = df.columns[df.columns.duplicated()].tolist()
            checks["duplicate_dataframe_columns"] = duplicates
            add_issue("FAIL", f"Duplicate DataFrame columns: {duplicates}")
        else:
            checks["duplicate_dataframe_columns"] = []

        declarations = {
            "features": feature_columns,
            "numerical": numerical_columns,
            "categorical": categorical_columns,
            "ordinal": ordinal_columns,
            "excluded": excluded_columns,
            "unresolved": unresolved_columns,
        }

        # Check duplicate declarations.
        for name, columns in declarations.items():
            duplicates = sorted({
                col for col in columns if columns.count(col) > 1
            })
            checks[f"duplicate_{name}_declarations"] = duplicates

            if duplicates:
                add_issue(
                    "FAIL",
                    f"Duplicate {name} declarations: {duplicates}",
                )

        # Check declared columns exist.
        declared_columns = set(feature_columns)
        for role_columns in (
            numerical_columns,
            categorical_columns,
            ordinal_columns,
            excluded_columns,
            unresolved_columns,
        ):
            declared_columns.update(role_columns)

        if id_column:
            declared_columns.add(id_column)

        if target_column:
            declared_columns.add(target_column)

        missing_columns = sorted(declared_columns - set(df.columns))
        checks["missing_declared_columns"] = missing_columns

        if missing_columns:
            add_issue(
                "FAIL",
                f"Declared columns are missing from DataFrame: {missing_columns}",
            )

        # Check role coverage.
        role_groups = {
            "numerical": set(numerical_columns),
            "categorical": set(categorical_columns),
            "ordinal": set(ordinal_columns),
        }

        role_counts = {}
        for role, columns in role_groups.items():
            for column in columns:
                role_counts[column] = role_counts.get(column, 0) + 1

        conflicting_roles = sorted(
            col for col, count in role_counts.items() if count > 1
        )
        checks["conflicting_feature_roles"] = conflicting_roles

        if conflicting_roles:
            add_issue(
                "FAIL",
                f"Features have multiple roles: {conflicting_roles}",
            )

        feature_set = set(feature_columns)
        role_set = set().union(*role_groups.values())
        unresolved_set = set(unresolved_columns)

        unresolved_features = sorted(feature_set & unresolved_set)
        unresolved_not_features = sorted(unresolved_set - feature_set)
        unresolved_with_roles = sorted(unresolved_set & role_set)

        missing_roles = sorted(
            feature_set - role_set - unresolved_set
        )
        undeclared_features = sorted(role_set - feature_set)

        checks["features_without_roles"] = missing_roles
        checks["roles_not_declared_as_features"] = undeclared_features
        checks["unresolved_features"] = unresolved_features
        checks["unresolved_columns_not_features"] = unresolved_not_features
        checks["unresolved_features_with_roles"] = unresolved_with_roles

        if missing_roles:
            add_issue(
                "FAIL",
                f"Features have no declared role or unresolved status: {missing_roles}",
            )

        if undeclared_features:
            add_issue(
                "FAIL",
                f"Role columns are not declared as features: {undeclared_features}",
            )

        if unresolved_not_features:
            add_issue(
                "FAIL",
                f"Unresolved columns are not declared as features: {unresolved_not_features}",
            )

        if unresolved_with_roles:
            add_issue(
                "FAIL",
                f"Features cannot be both unresolved and role-declared: {unresolved_with_roles}",
            )

        if unresolved_features and not unresolved_with_roles:
            add_issue(
                "WARNING",
                "Semantic roles require explicit review for features: "
                f"{unresolved_features}",
            )

        # ID and target must not be model features.
        forbidden_features = {
            col for col in (id_column, target_column) if col is not None
        }
        forbidden_overlap = sorted(feature_set & forbidden_features)

        checks["id_target_in_features"] = forbidden_overlap

        if forbidden_overlap:
            add_issue(
                "FAIL",
                f"ID or target columns are included as features: {forbidden_overlap}",
            )

        # Excluded columns must not be model features.
        excluded_overlap = sorted(feature_set & set(excluded_columns))
        checks["excluded_columns_in_features"] = excluded_overlap

        if excluded_overlap:
            add_issue(
                "FAIL",
                f"Excluded columns are included as features: {excluded_overlap}",
            )

        # Numerical features must have numeric dtypes.
        non_numeric = []

        for column in numerical_columns:
            if column in df.columns and not is_numeric_dtype(df[column]):
                non_numeric.append(column)

        checks["non_numeric_numerical_features"] = non_numeric

        if non_numeric:
            add_issue(
                "FAIL",
                f"Numerical features have non-numeric dtypes: {non_numeric}",
            )

        # Constant feature detection.
        constant_features = []

        for column in feature_columns:
            if column in df.columns and df[column].nunique(dropna=False) <= 1:
                constant_features.append(column)

        checks["constant_features"] = constant_features

        if constant_features:
            add_issue(
                "WARNING",
                f"Constant features detected: {constant_features}",
            )

        return FeatureValidationResult(
            status=status,
            checks=checks,
            issues=issues,
        )
