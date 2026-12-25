"""Map competition datasets into validated, semantically typed features."""

from pathlib import Path

import pandas as pd

from src.competition.multiclass import (
    probability_columns,
    writes_probability_columns,
)


class DatasetMapper:
    """Inspect train, test, and sample-submission files without modifying them."""

    DEFAULT_CATEGORICAL = {
        "kdkc", "dati2", "typeppk", "jkpst", "jnspelsep",
        "cmg", "diagprimer",
    }
    DEFAULT_ORDINAL = {"severitylevel"}

    def __init__(self, spec):
        self.spec = spec

    @staticmethod
    def _read_csv(path, label):
        if not path:
            raise ValueError(f"{label} path is not configured.")

        source = Path(path)
        if not source.is_file():
            raise FileNotFoundError(f"{label} file not found: {source}")

        return pd.read_csv(source, low_memory=False)

    @staticmethod
    def _unique_non_null(series):
        return bool(series.notna().all() and series.is_unique)

    def _resolve_roles(self, train, feature_columns):
        metadata = (
            self.spec.metadata
            if isinstance(self.spec.metadata, dict)
            else {}
        )

        overrides = metadata.get("feature_roles", {})
        if not isinstance(overrides, dict):
            raise ValueError("metadata.feature_roles must be a dictionary.")

        mapping = self.spec.dataset

        explicit = {
            "categorical": overrides.get("categorical", []),
            "ordinal": overrides.get("ordinal", []),
            "numerical": overrides.get("numerical", []),
        }

        for role, columns in explicit.items():
            if (
                not isinstance(columns, list)
                or any(
                    not isinstance(column, str) or not column.strip()
                    for column in columns
                )
                or len(columns) != len(set(columns))
            ):
                raise ValueError(
                    f"feature_roles.{role} must be a list of unique, "
                    "non-empty column names."
                )

        feature_set = set(feature_columns)

        mapping_sets = {
            "categorical": set(mapping.categorical_columns),
            "numerical": set(mapping.numerical_columns),
        }

        unknown_mapping_roles = (
            set.union(*mapping_sets.values()) - feature_set
        )
        if unknown_mapping_roles:
            raise ValueError(
                "DatasetMapping feature roles reference unknown or "
                f"unselected features: {sorted(unknown_mapping_roles)}"
            )

        # Metadata may describe more columns than the active feature list.
        # Ignore metadata roles outside the selected feature set.
        explicit_sets = {
            "categorical": (
                mapping_sets["categorical"]
                | set(explicit["categorical"])
            ) & feature_set,
            "ordinal": set(explicit["ordinal"]) & feature_set,
            "numerical": (
                mapping_sets["numerical"]
                | set(explicit["numerical"])
            ) & feature_set,
        }

        explicit_overlap = (
            (explicit_sets["categorical"] & explicit_sets["ordinal"])
            | (explicit_sets["categorical"] & explicit_sets["numerical"])
            | (explicit_sets["ordinal"] & explicit_sets["numerical"])
        )
        if explicit_overlap:
            raise ValueError(
                "Explicit feature role definitions overlap: "
                f"{sorted(explicit_overlap)}"
            )

        categorical = set(self.DEFAULT_CATEGORICAL)
        ordinal = set(self.DEFAULT_ORDINAL)
        numerical = {"umur", "los"}

        hints = metadata.get("feature_group_hints", {})
        if isinstance(hints, dict):
            for key in (
                "geography_admin",
                "healthcare_facility",
                "demographics",
                "service_type",
                "case_group",
                "primary_diagnosis",
            ):
                values = hints.get(key, [])
                if isinstance(values, list):
                    categorical.update(
                        value for value in values
                        if isinstance(value, str)
                    )

            severity = hints.get("severity", [])
            if isinstance(severity, list):
                ordinal.update(
                    value for value in severity
                    if isinstance(value, str)
                )

        categorical -= numerical

        for role, columns in explicit_sets.items():
            categorical.discard if False else None
            for column in columns:
                categorical.discard(column)
                ordinal.discard(column)
                numerical.discard(column)

            if role == "categorical":
                categorical.update(columns)
            elif role == "ordinal":
                ordinal.update(columns)
            else:
                numerical.update(columns)

        categorical &= set(feature_columns)
        ordinal &= set(feature_columns)
        numerical &= set(feature_columns)

        overlap = (
            (categorical & ordinal)
            | (categorical & numerical)
            | (ordinal & numerical)
        )
        if overlap:
            raise ValueError(
                f"Feature role definitions overlap: {sorted(overlap)}"
            )

        roles = {
            "categorical": [],
            "ordinal": [],
            "numerical": [],
        }

        for column in feature_columns:
            if column in categorical:
                roles["categorical"].append(column)
            elif column in ordinal:
                roles["ordinal"].append(column)
            elif column in numerical:
                roles["numerical"].append(column)
            elif pd.api.types.is_numeric_dtype(train[column].dtype):
                roles["numerical"].append(column)
            else:
                roles["categorical"].append(column)

        return roles

    def map(self):
        spec_errors = self.spec.validate()
        if spec_errors:
            raise ValueError(
                "Invalid CompetitionSpec: " + "; ".join(spec_errors)
            )

        mapping = self.spec.dataset

        train = self._read_csv(mapping.train_path, "Train")
        test = self._read_csv(mapping.test_path, "Test")
        submission = self._read_csv(
            mapping.sample_submission_path,
            "Sample submission",
        )

        id_column = self.spec.id_column or mapping.id_column
        target_column = self.spec.target_column or mapping.target_column
        prediction_column = self.spec.prediction_column

        errors = []
        warnings = []

        for label, frame in (
            ("train", train),
            ("test", test),
            ("sample_submission", submission),
        ):
            if frame.empty:
                errors.append(f"{label} dataset is empty.")

            if frame.columns.duplicated().any():
                errors.append(
                    f"{label} dataset contains duplicate column names."
                )

        required_columns = (
            (train, id_column, "ID", "train"),
            (test, id_column, "ID", "test"),
            (submission, id_column, "ID", "sample submission"),
            (train, target_column, "target", "train"),
        )

        for frame, column, role, label in required_columns:
            if column not in frame.columns:
                errors.append(
                    f"Required {role} column '{column}' "
                    f"is missing from {label}."
                )

        if (
            prediction_column
            and prediction_column not in submission.columns
        ):
            errors.append(
                f"Prediction column '{prediction_column}' "
                "is missing from sample submission."
            )

        # Checked before training: a wrong column name must not cost a full run.
        if (
            writes_probability_columns(self.spec)
            and target_column in train.columns
            and id_column in submission.columns
            and train[target_column].nunique() > 2
        ):
            try:
                probability_columns(
                    self.spec,
                    train[target_column].dropna().unique(),
                    submission.columns,
                    id_column,
                )
            except ValueError as exc:
                errors.append(str(exc))

        excluded = set(mapping.excluded_columns)
        declared = list(mapping.feature_columns)

        train_candidates = [
            column
            for column in train.columns
            if column not in {id_column, target_column}
            and column not in excluded
        ]

        feature_columns = declared if declared else train_candidates

        forbidden_features = excluded | {id_column, target_column}
        forbidden_declared = set(declared) & forbidden_features
        if forbidden_declared:
            errors.append(
                "ID, target, and excluded columns cannot be model features: "
                f"{sorted(forbidden_declared)}."
            )

        if declared:
            unknown = sorted(set(declared) - set(train.columns))
            if unknown:
                errors.append(
                    f"Declared feature columns missing from train: {unknown}."
                )

        test_candidates = [
            column for column in test.columns
            if column != id_column
            and column not in excluded
        ]

        missing_test = sorted(
            set(feature_columns) - set(test_candidates)
        )
        extra_test = sorted(
            set(test_candidates) - set(feature_columns)
        )

        if missing_test:
            errors.append(
                f"Features missing from test: {missing_test}."
            )

        if extra_test:
            errors.append(
                f"Unexpected test columns: {extra_test}."
            )

        available_features = [
            column for column in feature_columns
            if column in train.columns
            and column not in forbidden_features
        ]

        roles = self._resolve_roles(train, available_features)

        constant_features = [
            column
            for column in available_features
            if train[column].nunique(dropna=False) <= 1
        ]

        if constant_features:
            warnings.append(
                "Constant features detected; review them before modeling: "
                + ", ".join(constant_features)
            )

        train_id_unique = (
            id_column in train.columns
            and self._unique_non_null(train[id_column])
        )
        test_id_unique = (
            id_column in test.columns
            and self._unique_non_null(test[id_column])
        )
        submission_id_unique = (
            id_column in submission.columns
            and self._unique_non_null(submission[id_column])
        )

        if not train_id_unique:
            errors.append("Train IDs must be non-null and unique.")

        if not test_id_unique:
            errors.append("Test IDs must be non-null and unique.")

        if not submission_id_unique:
            errors.append(
                "Sample submission IDs must be non-null and unique."
            )

        order_matches = False
        id_set_matches = False

        if (
            id_column in test.columns
            and id_column in submission.columns
        ):
            test_ids = test[id_column].astype("string").tolist()
            submission_ids = (
                submission[id_column].astype("string").tolist()
            )

            order_matches = test_ids == submission_ids
            id_set_matches = (
                len(test_ids) == len(submission_ids)
                and set(test_ids) == set(submission_ids)
            )

            if not id_set_matches:
                errors.append(
                    "Sample submission IDs do not match test IDs."
                )
            elif not order_matches:
                errors.append(
                    "Sample submission ID order differs from test ID order."
                )

        checks = {
            "train_id_unique": train_id_unique,
            "test_id_unique": test_id_unique,
            "submission_id_unique": submission_id_unique,
            "train_target_present": target_column in train.columns,
            "target_absent_from_test": target_column not in test.columns,
            "test_features_match": not missing_test and not extra_test,
        }

        if not checks["target_absent_from_test"]:
            warnings.append(
                "Target column is present in test; "
                "verify the competition files."
            )

        return {
            "valid": not errors,
            "competition": self.spec.name,
            "train": {
                "path": str(Path(mapping.train_path)),
                "rows": int(len(train)),
                "columns": int(len(train.columns)),
            },
            "test": {
                "path": str(Path(mapping.test_path)),
                "rows": int(len(test)),
                "columns": int(len(test.columns)),
            },
            "sample_submission": {
                "path": str(Path(mapping.sample_submission_path)),
                "rows": int(len(submission)),
                "columns": int(len(submission.columns)),
            },
            "id_column": id_column,
            "target_column": target_column,
            "feature_columns": feature_columns,
            "feature_roles": roles,
            "excluded_columns": sorted(
                excluded | {id_column, target_column}
            ),
            "constant_features": constant_features,
            "checks": checks,
            "submission": {
                "id_order_matches": order_matches,
                "id_set_matches": id_set_matches,
                "prediction_column": prediction_column,
            },
            "errors": errors,
            "warnings": warnings,
        }
