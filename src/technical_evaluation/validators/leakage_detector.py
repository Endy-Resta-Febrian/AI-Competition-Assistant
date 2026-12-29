from dataclasses import dataclass, asdict

import pandas as pd

from src.dataset.leakage import find_target_copies


@dataclass
class LeakageDetectionResult:
    status: str
    checks: dict
    issues: list

    def to_dict(self):
        return asdict(self)


class LeakageDetector:
    """
    Read-only detector for potential target and train/test leakage.

    FAIL:
        Direct target leakage, ID leakage, or overlapping IDs.

    WARNING:
        Suspicious feature names or overlapping feature rows.
    """

    SUSPICIOUS_NAME_TOKENS = {
        "target",
        "label",
        "fraud_result",
        "audit_result",
        "prediction",
        "outcome",
        "post_decision",
        "final_status",
    }

    def detect(
        self,
        train_df,
        test_df=None,
        feature_columns=None,
        id_column=None,
        target_column=None,
    ):
        feature_columns = feature_columns or []

        checks = {}
        issues = []
        status = "PASS"

        def add_issue(level, message):
            nonlocal status
            issues.append({
                "level": level,
                "message": message,
            })

            if level == "FAIL":
                status = "FAIL"
            elif level == "WARNING" and status == "PASS":
                status = "WARNING"

        # Validate input.
        if not isinstance(train_df, pd.DataFrame):
            return LeakageDetectionResult(
                status="FAIL",
                checks={"train_dataframe_valid": False},
                issues=[{
                    "level": "FAIL",
                    "message": "Training data must be a pandas DataFrame.",
                }],
            )

        checks["train_dataframe_valid"] = True

        if test_df is not None and not isinstance(test_df, pd.DataFrame):
            return LeakageDetectionResult(
                status="FAIL",
                checks={"test_dataframe_valid": False},
                issues=[{
                    "level": "FAIL",
                    "message": "Test data must be a pandas DataFrame.",
                }],
            )

        # Direct target leakage.
        target_in_features = (
            target_column is not None
            and target_column in feature_columns
        )

        checks["target_in_features"] = target_in_features

        if target_in_features:
            add_issue(
                "FAIL",
                f"Target column '{target_column}' is included in feature columns.",
            )

        # ID leakage.
        id_in_features = (
            id_column is not None
            and id_column in feature_columns
        )

        checks["id_in_features"] = id_in_features

        if id_in_features:
            add_issue(
                "FAIL",
                f"ID column '{id_column}' is included in feature columns.",
            )

        # Target-derived features: exact value equality with target.
        target_derived = []

        if target_column and target_column in train_df.columns:
            target = train_df[target_column]

            for column in feature_columns:
                if column == target_column or column not in train_df.columns:
                    continue

                feature = train_df[column]

                if len(feature) == len(target) and feature.equals(target):
                    target_derived.append(column)

            compared = [
                column for column in dict.fromkeys(feature_columns)
                if column != target_column
                and column in train_df.columns
                and column not in target_derived
            ]
            target_derived += [
                item["column"]
                for item in find_target_copies(
                    train_df[compared + [target_column]], target_column
                )
                if item["level"] == "proven"
            ]

        checks["target_identical_features"] = target_derived

        if target_derived:
            add_issue(
                "FAIL",
                "Features identical to the target were detected: "
                f"{target_derived}",
            )

        # Suspicious feature names.
        suspicious_features = []

        for column in feature_columns:
            normalized = str(column).lower()

            if any(token in normalized for token in self.SUSPICIOUS_NAME_TOKENS):
                suspicious_features.append(column)

        checks["suspicious_feature_names"] = suspicious_features

        if suspicious_features:
            add_issue(
                "WARNING",
                "Feature names suggest possible target or post-decision "
                f"information: {suspicious_features}",
            )

        # Train-test ID overlap.
        if test_df is not None and id_column:
            if id_column not in train_df.columns:
                add_issue(
                    "FAIL",
                    f"ID column '{id_column}' is missing from training data.",
                )
                checks["train_test_id_overlap"] = None

            elif id_column not in test_df.columns:
                add_issue(
                    "FAIL",
                    f"ID column '{id_column}' is missing from test data.",
                )
                checks["train_test_id_overlap"] = None

            else:
                train_ids = set(train_df[id_column].dropna().tolist())
                test_ids = set(test_df[id_column].dropna().tolist())

                overlap = train_ids.intersection(test_ids)

                checks["train_test_id_overlap_count"] = len(overlap)
                checks["train_test_id_overlap"] = len(overlap) > 0

                if overlap:
                    add_issue(
                        "FAIL",
                        f"Train and test contain {len(overlap)} overlapping IDs.",
                    )

        # Train-test feature-row overlap.
        if test_df is not None:
            comparable_features = [
                column for column in feature_columns
                if column in train_df.columns and column in test_df.columns
            ]

            if comparable_features:
                train_rows = train_df[comparable_features].drop_duplicates()
                test_rows = test_df[comparable_features].drop_duplicates()

                overlap_rows = train_rows.merge(
                    test_rows,
                    on=comparable_features,
                    how="inner",
                )

                overlap_count = len(overlap_rows)

            else:
                overlap_count = 0

            checks["train_test_feature_row_overlap_count"] = overlap_count

            if overlap_count:
                add_issue(
                    "WARNING",
                    f"{overlap_count} feature rows appear in both train and test. "
                    "Review whether this overlap is expected.",
                )

        return LeakageDetectionResult(
            status=status,
            checks=checks,
            issues=issues,
        )
