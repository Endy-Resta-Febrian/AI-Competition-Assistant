from dataclasses import dataclass, asdict
from typing import Optional

import pandas as pd


@dataclass
class DatasetIntegrityResult:
    status: str
    checks: dict
    issues: list

    def to_dict(self):
        return asdict(self)


class DatasetIntegrityValidator:
    """
    Read-only integrity checks for competition train/test datasets.
    No source data is modified or deleted.
    """

    def validate(
        self,
        train_df: pd.DataFrame,
        test_df: Optional[pd.DataFrame] = None,
        id_column: Optional[str] = None,
        target_column: Optional[str] = None,
        task_type: Optional[str] = None,
    ) -> DatasetIntegrityResult:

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

        # Validate input types.
        if not isinstance(train_df, pd.DataFrame):
            return DatasetIntegrityResult(
                status="FAIL",
                checks={"train_dataframe": False},
                issues=[{
                    "level": "FAIL",
                    "message": "Training data must be a pandas DataFrame.",
                }],
            )

        checks["train_dataframe"] = True
        checks["train_not_empty"] = not train_df.empty

        if train_df.empty:
            add_issue("FAIL", "Training dataset is empty.")

        # Duplicate column names.
        train_duplicate_columns = train_df.columns[
            train_df.columns.duplicated()
        ].tolist()

        checks["train_duplicate_columns"] = train_duplicate_columns

        if train_duplicate_columns:
            add_issue(
                "FAIL",
                f"Training dataset has duplicate columns: {train_duplicate_columns}",
            )

        # Target validation.
        if target_column:
            target_exists = target_column in train_df.columns
            checks["target_exists_in_train"] = target_exists

            if not target_exists:
                add_issue(
                    "FAIL",
                    f"Target column '{target_column}' is missing from training data.",
                )
            else:
                target_missing = int(train_df[target_column].isna().sum())
                checks["target_missing_count"] = target_missing

                if target_missing:
                    add_issue(
                        "FAIL",
                        f"Target column contains {target_missing} missing values.",
                    )

                target_classes = int(train_df[target_column].nunique(dropna=True))
                checks["target_unique_values"] = target_classes

                if task_type == "classification" and target_classes < 2:
                    add_issue(
                        "FAIL",
                        "Classification target has fewer than two distinct classes.",
                    )
                elif target_classes < 2:
                    add_issue(
                        "WARNING",
                        "Target has fewer than two distinct values.",
                    )
        else:
            checks["target_exists_in_train"] = None
            add_issue("WARNING", "Target column was not specified.")

        # Full-row duplicates.
        duplicate_rows = int(train_df.duplicated().sum())
        checks["train_duplicate_rows"] = duplicate_rows

        if duplicate_rows:
            add_issue(
                "WARNING",
                f"Training dataset contains {duplicate_rows} duplicate rows.",
            )

        # Missing values in features.
        feature_columns = [
            col for col in train_df.columns
            if col != target_column
        ]

        missing_by_column = {
            str(col): int(count)
            for col, count in train_df[feature_columns].isna().sum().items()
            if count > 0
        }

        checks["train_missing_values"] = missing_by_column

        if missing_by_column:
            add_issue(
                "WARNING",
                "Training features contain missing values; preprocessing is required.",
            )

        # ID validation.
        if id_column:
            id_exists = id_column in train_df.columns
            checks["id_exists_in_train"] = id_exists

            if not id_exists:
                add_issue(
                    "FAIL",
                    f"ID column '{id_column}' is missing from training data.",
                )
            else:
                null_ids = int(train_df[id_column].isna().sum())
                duplicate_ids = int(train_df[id_column].duplicated().sum())

                checks["train_null_ids"] = null_ids
                checks["train_duplicate_ids"] = duplicate_ids

                if null_ids:
                    add_issue(
                        "FAIL",
                        f"Training ID column contains {null_ids} missing values.",
                    )

                if duplicate_ids:
                    add_issue(
                        "FAIL",
                        f"Training ID column contains {duplicate_ids} duplicate IDs.",
                    )

        # Test dataset validation.
        if test_df is not None:
            if not isinstance(test_df, pd.DataFrame):
                add_issue("FAIL", "Test data must be a pandas DataFrame.")
                checks["test_dataframe"] = False
            else:
                checks["test_dataframe"] = True
                checks["test_not_empty"] = not test_df.empty

                if test_df.empty:
                    add_issue("FAIL", "Test dataset is empty.")

                test_duplicate_columns = test_df.columns[
                    test_df.columns.duplicated()
                ].tolist()

                checks["test_duplicate_columns"] = test_duplicate_columns

                if test_duplicate_columns:
                    add_issue(
                        "FAIL",
                        f"Test dataset has duplicate columns: {test_duplicate_columns}",
                    )

                # Target leakage into test.
                target_in_test = (
                    target_column is not None
                    and target_column in test_df.columns
                )
                checks["target_exists_in_test"] = target_in_test

                if target_in_test:
                    add_issue(
                        "FAIL",
                        "Target column is present in test data.",
                    )

                # Compare feature columns, excluding ID and target.
                excluded = {id_column, target_column}
                train_features = [
                    col for col in train_df.columns if col not in excluded
                ]
                test_features = [
                    col for col in test_df.columns if col != id_column
                ]

                missing_from_test = sorted(
                    set(train_features) - set(test_features)
                )
                extra_in_test = sorted(
                    set(test_features) - set(train_features)
                )

                checks["features_missing_from_test"] = missing_from_test
                checks["extra_features_in_test"] = extra_in_test

                if missing_from_test or extra_in_test:
                    add_issue(
                        "FAIL",
                        "Train/test feature columns do not match.",
                    )

                if not missing_from_test and not extra_in_test:
                    if train_features != test_features:
                        add_issue(
                            "WARNING",
                            "Train/test feature columns have different ordering.",
                        )

                # Test ID validation.
                if id_column:
                    test_id_exists = id_column in test_df.columns
                    checks["id_exists_in_test"] = test_id_exists

                    if not test_id_exists:
                        add_issue(
                            "FAIL",
                            f"ID column '{id_column}' is missing from test data.",
                        )
                    else:
                        test_null_ids = int(test_df[id_column].isna().sum())
                        test_duplicate_ids = int(
                            test_df[id_column].duplicated().sum()
                        )

                        checks["test_null_ids"] = test_null_ids
                        checks["test_duplicate_ids"] = test_duplicate_ids

                        if test_null_ids:
                            add_issue(
                                "FAIL",
                                f"Test ID column contains {test_null_ids} missing values.",
                            )

                        if test_duplicate_ids:
                            add_issue(
                                "FAIL",
                                f"Test ID column contains {test_duplicate_ids} duplicate IDs.",
                            )

        return DatasetIntegrityResult(
            status=status,
            checks=checks,
            issues=issues,
        )
