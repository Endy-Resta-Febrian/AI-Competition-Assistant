"""Readiness checks for NLP text-classification datasets."""

from __future__ import annotations

import math
from numbers import Real
from typing import Any

import pandas as pd

from .text_loader import TextDataset


class TextTaskReadinessEngine:
    """Evaluate whether a TextDataset is ready for text classification."""

    SCHEMA_VERSION = "1.0"
    SPLIT_ALIASES = {
        "train": "train",
        "training": "train",
        "val": "validation",
        "valid": "validation",
        "validation": "validation",
        "test": "test",
        "testing": "test",
    }

    def __init__(
        self,
        minimum_samples_per_class: int = 2,
        severe_imbalance_ratio: float = 10.0,
    ) -> None:
        if (
            isinstance(minimum_samples_per_class, bool)
            or not isinstance(minimum_samples_per_class, int)
            or minimum_samples_per_class <= 0
        ):
            raise ValueError(
                "minimum_samples_per_class must be a positive integer."
            )

        if (
            isinstance(severe_imbalance_ratio, bool)
            or not isinstance(severe_imbalance_ratio, Real)
            or not math.isfinite(float(severe_imbalance_ratio))
            or float(severe_imbalance_ratio) <= 1
        ):
            raise ValueError(
                "severe_imbalance_ratio must be a finite number greater than 1."
            )

        self.minimum_samples_per_class = minimum_samples_per_class
        self.severe_imbalance_ratio = float(severe_imbalance_ratio)

    @staticmethod
    def _normalize_text(value: Any) -> str:
        if not isinstance(value, str):
            return ""
        return " ".join(value.split()).casefold()

    @staticmethod
    def _is_text_column(series: pd.Series) -> bool:
        non_missing = series.dropna()

        if non_missing.empty:
            return (
                pd.api.types.is_string_dtype(series.dtype)
                or series.dtype == object
            )

        return bool(non_missing.map(lambda value: isinstance(value, str)).all())

    @staticmethod
    def _class_key(value: Any) -> str:
        value_type = type(value)
        return (
            f"{value_type.__module__}."
            f"{value_type.__qualname__}:{value!r}"
        )

    def _check(
        self,
        checks: list[dict],
        name: str,
        status: str,
        message: str,
        details: dict | None = None,
    ) -> None:
        checks.append(
            {
                "name": name,
                "status": status,
                "message": message,
                "details": details or {},
            }
        )

    @staticmethod
    def _result_status(checks: list[dict]) -> str:
        statuses = {check["status"] for check in checks}

        if "FAIL" in statuses:
            return "BLOCKED"
        if "WARNING" in statuses:
            return "NEEDS_REVIEW"
        return "READY"

    def evaluate(
        self,
        text_dataset: TextDataset,
        split_column: str | None = None,
    ) -> dict:
        if not isinstance(text_dataset, TextDataset):
            raise TypeError("text_dataset must be a TextDataset instance.")

        if split_column is not None:
            if not isinstance(split_column, str) or not split_column.strip():
                raise ValueError("split_column must be None or a non-empty string.")
            split_column = split_column.strip()

        if not isinstance(text_dataset.dataframe, pd.DataFrame):
            raise TypeError("TextDataset.dataframe must be a pandas DataFrame.")

        if not isinstance(text_dataset.text_columns, list):
            raise TypeError("TextDataset.text_columns must be a list.")

        if not all(isinstance(col, str) and col.strip() for col in text_dataset.text_columns):
            raise ValueError("Every text column name must be a non-empty string.")

        df = text_dataset.dataframe
        checks: list[dict] = []
        recommendations: list[str] = []

        total_rows = int(len(df))
        columns = list(text_dataset.text_columns)
        target = text_dataset.target_column

        # ----------------------------------------------------
        # TEXT FEATURE VALIDATION
        # ----------------------------------------------------

        columns_available = len(columns) > 0

        self._check(
            checks,
            "text_columns_available",
            "PASS" if columns_available else "FAIL",
            "Text feature columns are available."
            if columns_available else "No text feature columns were declared.",
            {"text_columns": columns},
        )

        existing_columns = [col for col in columns if col in df.columns]
        missing_columns = [col for col in columns if col not in df.columns]

        self._check(
            checks,
            "text_columns_exist",
            "PASS" if not missing_columns and columns_available else "FAIL",
            "All declared text columns exist."
            if not missing_columns and columns_available
            else "One or more declared text columns are missing.",
            {
                "existing_columns": existing_columns,
                "missing_columns": missing_columns,
            },
        )

        valid_type_columns = [
            col for col in existing_columns if self._is_text_column(df[col])
        ]
        invalid_type_columns = [
            col for col in existing_columns if col not in valid_type_columns
        ]

        self._check(
            checks,
            "text_columns_are_text",
            "PASS" if not invalid_type_columns and existing_columns else "FAIL",
            "Declared feature columns contain text values."
            if not invalid_type_columns and existing_columns
            else "Some declared feature columns are not text columns.",
            {
                "valid_text_columns": valid_type_columns,
                "invalid_text_columns": invalid_type_columns,
            },
        )

        usable_columns = valid_type_columns

        missing_text_cells = 0
        missing_text_rows = 0
        empty_text_rows = 0
        valid_text_rows = 0
        normalized_rows: list[str] = []

        if usable_columns:
            subset = df[usable_columns]
            missing_text_cells = int(subset.isna().sum().sum())
            missing_text_rows = int(subset.isna().all(axis=1).sum())

            for row in subset.itertuples(index=False, name=None):
                values = [
                    self._normalize_text(value)
                    for value in row
                    if isinstance(value, str)
                ]
                combined = " ".join(value for value in values if value).strip()
                normalized_rows.append(combined)

                if combined:
                    valid_text_rows += 1
                elif any(isinstance(value, str) for value in row):
                    empty_text_rows += 1
        else:
            normalized_rows = [""] * total_rows

        self._check(
            checks,
            "text_missing_values",
            "WARNING" if missing_text_cells else "PASS",
            "Missing text values were detected."
            if missing_text_cells else "No missing text values were detected.",
            {
                "missing_text_cells": missing_text_cells,
                "missing_text_rows": missing_text_rows,
            },
        )

        self._check(
            checks,
            "text_empty_values",
            "WARNING" if empty_text_rows else "PASS",
            "Empty or whitespace-only text rows were detected."
            if empty_text_rows else "No empty text rows were detected.",
            {"empty_text_rows": empty_text_rows},
        )

        self._check(
            checks,
            "valid_text_rows",
            "PASS" if valid_text_rows > 0 else "FAIL",
            "At least one row contains valid text."
            if valid_text_rows > 0 else "No valid text rows are available.",
            {
                "valid_text_rows": valid_text_rows,
                "total_rows": total_rows,
            },
        )

        if valid_text_rows == 0:
            recommendations.append(
                "Provide at least one non-empty text value in the declared text columns."
            )

        # ----------------------------------------------------
        # SPLIT NORMALIZATION
        # ----------------------------------------------------

        split_counts = {
            "train": 0,
            "validation": 0,
            "test": 0,
        }
        normalized_splits: list[str | None] = [None] * total_rows
        unknown_split_values: dict[str, int] = {}
        split_assessment = "not_assessed"
        split_available = False

        if split_column is None:
            self._check(
                checks,
                "split_assessment",
                "WARNING",
                "Data split was not assessed because split_column was not provided.",
                {"split_assessment": "not_assessed"},
            )
            recommendations.append(
                "Provide split_column when explicit train/validation/test metadata is available."
            )
        elif split_column not in df.columns:
            split_assessment = "unavailable"
            self._check(
                checks,
                "split_column_exists",
                "FAIL",
                "The declared split column does not exist.",
                {"split_column": split_column},
            )
        else:
            split_available = True
            split_assessment = "assessed"

            self._check(
                checks,
                "split_column_exists",
                "PASS",
                "The declared split column exists.",
                {"split_column": split_column},
            )

            for position, value in enumerate(df[split_column].tolist()):
                if pd.isna(value):
                    key = "<missing>"
                    unknown_split_values[key] = unknown_split_values.get(key, 0) + 1
                    continue

                key = str(value).strip().casefold()
                normalized = self.SPLIT_ALIASES.get(key)

                if normalized is None:
                    unknown_split_values[str(value)] = (
                        unknown_split_values.get(str(value), 0) + 1
                    )
                else:
                    normalized_splits[position] = normalized
                    split_counts[normalized] += 1

            self._check(
                checks,
                "split_values",
                "WARNING" if unknown_split_values else "PASS",
                "Unknown split values were detected."
                if unknown_split_values else "All split values are recognized.",
                {
                    "unknown_split_values": unknown_split_values,
                    "split_counts": split_counts.copy(),
                    "aliases": self.SPLIT_ALIASES.copy(),
                },
            )

            if split_counts["train"] == 0:
                self._check(
                    checks,
                    "training_split",
                    "FAIL",
                    "No training rows were found.",
                    {"split_counts": split_counts.copy()},
                )
            else:
                self._check(
                    checks,
                    "training_split",
                    "PASS",
                    "Training rows are available.",
                    {"train_rows": split_counts["train"]},
                )

            if split_counts["validation"] == 0:
                self._check(
                    checks,
                    "validation_split",
                    "WARNING",
                    "No validation rows were found.",
                    {"split_counts": split_counts.copy()},
                )
                recommendations.append(
                    "Provide a validation split for model selection and evaluation."
                )
            else:
                self._check(
                    checks,
                    "validation_split",
                    "PASS",
                    "Validation rows are available.",
                    {"validation_rows": split_counts["validation"]},
                )

        # ----------------------------------------------------
        # TARGET VALIDATION
        # ----------------------------------------------------

        target_available = isinstance(target, str) and bool(target.strip())

        self._check(
            checks,
            "target_available",
            "PASS" if target_available else "FAIL",
            "A target column is declared."
            if target_available else "No target column is declared.",
            {"target_column": target},
        )

        target_exists = target_available and target in df.columns

        self._check(
            checks,
            "target_column_exists",
            "PASS" if target_exists else "FAIL",
            "The target column exists."
            if target_exists else "The target column is missing from the DataFrame.",
            {"target_column": target},
        )

        target_missing_rows = 0
        class_counts: dict[str, int] = {}
        class_count = 0
        target_values: list[Any] = [None] * total_rows

        if target_exists:
            target_series = df[target]
            target_values = target_series.tolist()

            if split_available:
                required_positions = [
                    i for i, split in enumerate(normalized_splits)
                    if split != "test"
                ]
            else:
                required_positions = list(range(total_rows))

            target_missing_rows = sum(
                1 for i in required_positions if pd.isna(target_values[i])
            )

            # Only labeled train/validation rows determine the
            # class distribution used for training readiness.
            if split_available:
                class_positions = [
                    i for i, split in enumerate(normalized_splits)
                    if split in {"train", "validation"}
                ]
            else:
                class_positions = list(range(total_rows))

            labeled_values = [
                target_values[i]
                for i in class_positions
                if not pd.isna(target_values[i])
            ]

            for value in labeled_values:
                key = self._class_key(value)
                class_counts[key] = class_counts.get(key, 0) + 1

            class_count = len(class_counts)

        self._check(
            checks,
            "target_missing_values",
            "FAIL" if target_missing_rows else "PASS",
            "Missing target values were found in rows requiring labels."
            if target_missing_rows else "No missing target values were found in rows requiring labels.",
            {
                "target_missing_rows": int(target_missing_rows),
                "test_rows_excluded_from_target_requirement": (
                    split_counts["test"] if split_available else 0
                ),
            },
        )

        self._check(
            checks,
            "target_class_count",
            "PASS" if class_count >= 2 else "FAIL",
            "At least two target classes are available."
            if class_count >= 2 else "Classification requires at least two target classes.",
            {
                "class_count": class_count,
                "class_counts": class_counts,
            },
        )

        if class_count >= 2:
            low_count_classes = {
                label: count
                for label, count in class_counts.items()
                if count < self.minimum_samples_per_class
            }

            self._check(
                checks,
                "minimum_samples_per_class",
                "WARNING" if low_count_classes else "PASS",
                "Some classes have fewer than the configured minimum samples."
                if low_count_classes else "All classes meet the minimum sample count.",
                {
                    "minimum_samples_per_class": self.minimum_samples_per_class,
                    "underrepresented_classes": low_count_classes,
                },
            )

            counts = list(class_counts.values())
            imbalance_ratio = max(counts) / min(counts)

            self._check(
                checks,
                "class_imbalance",
                "WARNING" if imbalance_ratio > self.severe_imbalance_ratio else "PASS",
                "Severe class imbalance exceeds the configured threshold."
                if imbalance_ratio > self.severe_imbalance_ratio
                else "Class imbalance is within the configured threshold.",
                {
                    "imbalance_ratio": float(imbalance_ratio),
                    "threshold": self.severe_imbalance_ratio,
                },
            )

            if imbalance_ratio > self.severe_imbalance_ratio:
                recommendations.append(
                    "Review class imbalance and consider suitable stratification or class-aware evaluation."
                )
        else:
            self._check(
                checks,
                "minimum_samples_per_class",
                "WARNING",
                "Minimum sample counts cannot be assessed with fewer than two classes.",
                {"class_counts": class_counts},
            )
            self._check(
                checks,
                "class_imbalance",
                "WARNING",
                "Class imbalance cannot be assessed with fewer than two classes.",
                {"class_counts": class_counts},
            )

        # ----------------------------------------------------
        # DUPLICATE TEXT
        # ----------------------------------------------------

        nonempty_texts = [value for value in normalized_rows if value]
        duplicate_text_rows = (
            len(nonempty_texts) - len(set(nonempty_texts))
        )
        duplicate_percentage = (
            duplicate_text_rows / len(nonempty_texts) * 100
            if nonempty_texts else 0.0
        )

        self._check(
            checks,
            "duplicate_text",
            "WARNING" if duplicate_text_rows else "PASS",
            "Duplicate text rows were detected."
            if duplicate_text_rows else "No duplicate text rows were detected.",
            {
                "duplicate_text_rows": int(duplicate_text_rows),
                "duplicate_text_percentage": float(duplicate_percentage),
                "valid_nonempty_text_rows": len(nonempty_texts),
            },
        )

        # ----------------------------------------------------
        # CONSERVATIVE TARGET LEAKAGE
        # ----------------------------------------------------

        leakage_rows: list[int] = []

        if target_exists:
            for position, (text, label) in enumerate(
                zip(normalized_rows, target_values)
            ):
                if not text or pd.isna(label):
                    continue

                normalized_label = self._normalize_text(str(label))

                if normalized_label and text == normalized_label:
                    leakage_rows.append(position)

        self._check(
            checks,
            "target_leakage",
            "WARNING" if leakage_rows else "PASS",
            "Potential direct-copy target leakage was detected."
            if leakage_rows else "No direct-copy target leakage was detected.",
            {
                "matching_row_positions": leakage_rows[:100],
                "matching_rows_count": len(leakage_rows),
                "method": "Exact normalized text-to-target equality only.",
            },
        )

        # ----------------------------------------------------
        # SPLIT CLASS COVERAGE
        # ----------------------------------------------------

        if split_available and target_exists:
            train_classes: set[str] = set()
            validation_classes: set[str] = set()

            for position, (split, label) in enumerate(
                zip(normalized_splits, target_values)
            ):
                if split not in {"train", "validation"} or pd.isna(label):
                    continue

                label_key = self._class_key(label)

                if split == "train":
                    train_classes.add(label_key)
                elif split == "validation":
                    validation_classes.add(label_key)

            all_classes = set(class_counts)
            missing_train_classes = sorted(all_classes - train_classes)
            missing_validation_classes = sorted(
                all_classes - validation_classes
            )

            self._check(
                checks,
                "training_class_coverage",
                "FAIL" if missing_train_classes else "PASS",
                "Some target classes are absent from training."
                if missing_train_classes else "All observed classes are represented in training.",
                {
                    "missing_classes": missing_train_classes,
                    "training_classes": sorted(train_classes),
                },
            )

            self._check(
                checks,
                "validation_class_coverage",
                "WARNING" if missing_validation_classes else "PASS",
                "Some target classes are absent from validation."
                if missing_validation_classes else "All observed classes are represented in validation.",
                {
                    "missing_classes": missing_validation_classes,
                    "validation_classes": sorted(validation_classes),
                },
            )

        # ----------------------------------------------------
        # FINAL RESULT
        # ----------------------------------------------------

        status = self._result_status(checks)

        blocking_reasons = [
            check["message"]
            for check in checks
            if check["status"] == "FAIL"
        ]

        review_reasons = [
            check["message"]
            for check in checks
            if check["status"] == "WARNING"
        ]

        if status == "BLOCKED":
            recommendations.append(
                "Resolve blocking issues before training a text-classification model."
            )
        elif status == "NEEDS_REVIEW":
            recommendations.append(
                "Review warnings before proceeding with model development."
            )

        summary = {
            "total_rows": total_rows,
            "text_columns": columns,
            "target_column": target,
            "valid_text_rows": int(valid_text_rows),
            "empty_text_rows": int(empty_text_rows),
            "missing_text_rows": int(missing_text_rows),
            "missing_text_cells": int(missing_text_cells),
            "target_missing_rows": int(target_missing_rows),
            "class_count": int(class_count),
            "class_counts": class_counts,
            "duplicate_text_rows": int(duplicate_text_rows),
            "duplicate_text_percentage": float(duplicate_percentage),
            "split_counts": split_counts,
            "split_assessment": split_assessment,
        }

        return {
            "schema_version": self.SCHEMA_VERSION,
            "task_type": "text_classification",
            "status": status,
            "checks": checks,
            "summary": summary,
            "blocking_reasons": blocking_reasons,
            "review_reasons": review_reasons,
            "recommendations": list(dict.fromkeys(recommendations)),
            "training_readiness": status == "READY",
        }
