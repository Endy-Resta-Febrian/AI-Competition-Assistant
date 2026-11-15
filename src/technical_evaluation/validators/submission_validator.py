from dataclasses import dataclass, asdict
import numpy as np
import pandas as pd


@dataclass
class SubmissionValidationResult:
    status: str
    checks: dict
    issues: list

    def to_dict(self):
        return asdict(self)


class SubmissionValidator:
    """
    Read-only validation of competition submission files.

    Checks schema, row count, IDs, ID ordering, prediction values,
    and optional prediction bounds.
    """

    def validate(
        self,
        submission: pd.DataFrame,
        sample_submission: pd.DataFrame,
        test_df: pd.DataFrame = None,
        id_column: str = None,
        prediction_columns: list = None,
        prediction_bounds: dict = None,
    ) -> SubmissionValidationResult:

        prediction_columns = prediction_columns or []
        prediction_bounds = prediction_bounds or {}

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
        if not isinstance(submission, pd.DataFrame):
            return SubmissionValidationResult(
                status="FAIL",
                checks={"submission_dataframe_valid": False},
                issues=[{
                    "level": "FAIL",
                    "message": "Submission must be a pandas DataFrame.",
                }],
            )

        if not isinstance(sample_submission, pd.DataFrame):
            return SubmissionValidationResult(
                status="FAIL",
                checks={"sample_submission_dataframe_valid": False},
                issues=[{
                    "level": "FAIL",
                    "message": "Sample submission must be a pandas DataFrame.",
                }],
            )

        checks["submission_dataframe_valid"] = True
        checks["sample_submission_dataframe_valid"] = True

        # Duplicate column names.
        submission_duplicates = submission.columns[
            submission.columns.duplicated()
        ].tolist()

        sample_duplicates = sample_submission.columns[
            sample_submission.columns.duplicated()
        ].tolist()

        checks["submission_duplicate_columns"] = submission_duplicates
        checks["sample_duplicate_columns"] = sample_duplicates

        if submission_duplicates or sample_duplicates:
            add_issue(
                "FAIL",
                "Submission or sample submission contains duplicate column names.",
            )

        # Empty submission.
        checks["submission_not_empty"] = not submission.empty

        if submission.empty:
            add_issue("FAIL", "Submission is empty.")

        # Exact schema comparison.
        expected_columns = list(sample_submission.columns)
        actual_columns = list(submission.columns)

        missing_columns = [
            col for col in expected_columns if col not in actual_columns
        ]
        extra_columns = [
            col for col in actual_columns if col not in expected_columns
        ]

        checks["missing_columns"] = missing_columns
        checks["extra_columns"] = extra_columns
        checks["column_order_matches"] = actual_columns == expected_columns

        if missing_columns or extra_columns:
            add_issue(
                "FAIL",
                f"Submission schema mismatch. Missing: {missing_columns}; "
                f"extra: {extra_columns}.",
            )
        elif actual_columns != expected_columns:
            add_issue(
                "FAIL",
                "Submission column order differs from sample submission.",
            )

        # Row count.
        checks["submission_row_count"] = len(submission)
        checks["sample_row_count"] = len(sample_submission)
        checks["row_count_matches_sample"] = (
            len(submission) == len(sample_submission)
        )

        if len(submission) != len(sample_submission):
            add_issue(
                "FAIL",
                "Submission row count does not match sample submission.",
            )

        if test_df is not None:
            if not isinstance(test_df, pd.DataFrame):
                add_issue("FAIL", "Test data must be a pandas DataFrame.")
                checks["test_row_count_matches"] = False
            else:
                checks["test_row_count"] = len(test_df)
                checks["test_row_count_matches"] = (
                    len(submission) == len(test_df)
                )

                if len(submission) != len(test_df):
                    add_issue(
                        "FAIL",
                        "Submission row count does not match test dataset.",
                    )

        # ID validation.
        if id_column:
            id_columns_available = (
                id_column in submission.columns
                and id_column in sample_submission.columns
            )

            checks["id_column_available"] = id_columns_available

            if not id_columns_available:
                add_issue(
                    "FAIL",
                    f"ID column '{id_column}' is missing from submission "
                    "or sample submission.",
                )
            else:
                submission_ids = submission[id_column]
                sample_ids = sample_submission[id_column]

                null_ids = int(submission_ids.isna().sum())
                duplicate_ids = int(submission_ids.duplicated().sum())

                checks["submission_null_ids"] = null_ids
                checks["submission_duplicate_ids"] = duplicate_ids

                if null_ids:
                    add_issue(
                        "FAIL",
                        f"Submission contains {null_ids} missing IDs.",
                    )

                if duplicate_ids:
                    add_issue(
                        "FAIL",
                        f"Submission contains {duplicate_ids} duplicate IDs.",
                    )

                if len(submission_ids) == len(sample_ids):
                    order_matches = submission_ids.reset_index(
                        drop=True
                    ).equals(
                        sample_ids.reset_index(drop=True)
                    )
                else:
                    order_matches = False

                checks["id_order_matches_sample"] = order_matches

                if not order_matches:
                    add_issue(
                        "FAIL",
                        "Submission ID values or ordering differ from sample submission.",
                    )

                if test_df is not None and isinstance(test_df, pd.DataFrame):
                    if id_column not in test_df.columns:
                        add_issue(
                            "FAIL",
                            f"ID column '{id_column}' is missing from test data.",
                        )
                    else:
                        test_ids = test_df[id_column]

                        test_order_matches = (
                            len(submission_ids) == len(test_ids)
                            and submission_ids.reset_index(
                                drop=True
                            ).equals(
                                test_ids.reset_index(drop=True)
                            )
                        )

                        checks["id_order_matches_test"] = test_order_matches

                        if not test_order_matches:
                            add_issue(
                                "FAIL",
                                "Submission IDs or ordering differ from test dataset.",
                            )

        # Prediction columns and values.
        for column in prediction_columns:
            if column not in submission.columns:
                checks[f"{column}_exists"] = False
                add_issue(
                    "FAIL",
                    f"Prediction column '{column}' is missing.",
                )
                continue

            checks[f"{column}_exists"] = True

            numeric_values = pd.to_numeric(
                submission[column], errors="coerce"
            )

            non_numeric_count = int(
                (numeric_values.isna() & submission[column].notna()).sum()
            )
            missing_count = int(submission[column].isna().sum())
            finite_mask = np.isfinite(
                numeric_values.to_numpy(dtype=float, na_value=np.nan)
            )
            non_finite_count = int((~finite_mask).sum())

            checks[f"{column}_non_numeric_count"] = non_numeric_count
            checks[f"{column}_missing_count"] = missing_count
            checks[f"{column}_non_finite_count"] = non_finite_count

            if non_numeric_count:
                add_issue(
                    "FAIL",
                    f"Prediction column '{column}' contains non-numeric values.",
                )

            if missing_count:
                add_issue(
                    "FAIL",
                    f"Prediction column '{column}' contains missing values.",
                )

            if non_finite_count:
                add_issue(
                    "FAIL",
                    f"Prediction column '{column}' contains infinity or invalid values.",
                )

            if column in prediction_bounds:
                lower, upper = prediction_bounds[column]

                if lower > upper:
                    add_issue(
                        "FAIL",
                        f"Invalid prediction bounds for '{column}': "
                        f"lower bound exceeds upper bound.",
                    )
                    continue

                valid_values = numeric_values[finite_mask]
                out_of_bounds = int(
                    (
                        (valid_values < lower)
                        | (valid_values > upper)
                    ).sum()
                )

                checks[f"{column}_out_of_bounds_count"] = out_of_bounds
                checks[f"{column}_bounds"] = [lower, upper]

                if out_of_bounds:
                    add_issue(
                        "FAIL",
                        f"Prediction column '{column}' contains "
                        f"{out_of_bounds} values outside [{lower}, {upper}].",
                    )

        return SubmissionValidationResult(
            status=status,
            checks=checks,
            issues=issues,
        )
