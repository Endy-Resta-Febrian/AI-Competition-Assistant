from dataclasses import dataclass
from pathlib import Path
from collections.abc import Mapping
from uuid import uuid4
import os
import re
import tempfile

import numpy as np
import pandas as pd

from src.competition.multiclass import (
    probability_columns,
    uses_multiclass,
    writes_labels,
    writes_probability_columns,
)


@dataclass(frozen=True)
class SubmissionGenerationResult:
    path: str
    row_count: int
    columns: tuple
    id_column: str
    prediction_column: str
    submission: pd.DataFrame


class SubmissionEngine:
    """Build and save competition submissions using sample schema."""

    SUPPORTED_TASKS = {"regression", "classification"}

    def __init__(self, output_dir="artifacts/submissions"):
        self.output_dir = Path(output_dir)

    @staticmethod
    def _resolve_spec(spec):
        task_type = getattr(spec, "task_type", None)

        if task_type not in SubmissionEngine.SUPPORTED_TASKS:
            raise ValueError(
                f"Submission task not supported: {task_type}."
            )

        id_column = getattr(spec, "id_column", None)

        if not id_column:
            dataset = getattr(spec, "dataset", None)
            id_column = getattr(dataset, "id_column", None)

        prediction_column = getattr(
            spec, "prediction_column", None
        )

        required = [("id_column", id_column)]

        if not writes_probability_columns(spec):
            required.append(("prediction_column", prediction_column))

        for name, value in required:
            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"Competition {name} must be configured."
                )

        if id_column == prediction_column:
            raise ValueError(
                "ID and prediction columns cannot be identical."
            )

        return task_type, id_column, prediction_column

    @staticmethod
    def _validate_mapping(mapping):
        if not isinstance(mapping, Mapping):
            raise TypeError("mapping must be a mapping.")

        if mapping.get("valid") is not True:
            raise ValueError(
                "Dataset mapping is invalid. Submission is blocked."
            )

    @staticmethod
    def _validate_frame(frame, label):
        if not isinstance(frame, pd.DataFrame):
            raise TypeError(f"{label} must be a pandas DataFrame.")

        if frame.empty:
            raise ValueError(f"{label} must not be empty.")

        if frame.columns.duplicated().any():
            raise ValueError(
                f"{label} contains duplicate column names."
            )

    @staticmethod
    def _validate_ids(test_dataframe, sample_submission, id_column):
        for frame, label in (
            (test_dataframe, "test"),
            (sample_submission, "sample submission"),
        ):
            if id_column not in frame.columns:
                raise ValueError(
                    f"ID column '{id_column}' is missing from {label}."
                )

            ids = frame[id_column]

            if ids.isna().any():
                raise ValueError(
                    f"{label} IDs contain missing values."
                )

            if not ids.is_unique:
                raise ValueError(
                    f"{label} IDs must be unique."
                )

        test_ids = (
            test_dataframe[id_column]
            .astype("string")
            .reset_index(drop=True)
        )

        submission_ids = (
            sample_submission[id_column]
            .astype("string")
            .reset_index(drop=True)
        )

        if len(test_ids) != len(submission_ids):
            raise ValueError(
                "Test and sample submission row counts do not match."
            )

        if not test_ids.equals(submission_ids):
            raise ValueError(
                "Test IDs and sample submission IDs must match "
                "exactly and in the same order."
            )

    @staticmethod
    def _extract_prediction_values(
        predictions,
        test_dataframe,
        prediction_column,
    ):
        if isinstance(predictions, pd.DataFrame):
            if list(predictions.columns) != [prediction_column]:
                raise ValueError(
                    "Prediction DataFrame must contain exactly one column "
                    f"named '{prediction_column}'."
                )

            if not predictions.index.equals(test_dataframe.index):
                raise ValueError(
                    "Prediction index/order must match test dataframe."
                )

            values = predictions[prediction_column].to_numpy()

        elif isinstance(predictions, pd.Series):
            if not predictions.index.equals(test_dataframe.index):
                raise ValueError(
                    "Prediction index/order must match test dataframe."
                )

            values = predictions.to_numpy()

        else:
            values = np.asarray(predictions)

        if values.ndim != 1:
            raise ValueError(
                "Current submission engine requires one-dimensional "
                "predictions."
            )

        if len(values) != len(test_dataframe):
            raise ValueError(
                "Prediction count does not match test dataframe rows."
            )

        try:
            numeric = pd.to_numeric(
                pd.Series(values),
                errors="raise",
            ).to_numpy(dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "Submission predictions must be numeric."
            ) from exc

        if not np.isfinite(numeric).all():
            raise ValueError(
                "Submission predictions contain non-finite values."
            )

        return numeric

    @staticmethod
    def _extract_labels(predictions, test_dataframe):
        """Predicted classes; text labels are allowed."""
        if not isinstance(predictions, pd.Series):
            raise TypeError(
                "Label predictions must be a pandas Series."
            )

        if not predictions.index.equals(test_dataframe.index):
            raise ValueError(
                "Prediction index/order must match test dataframe."
            )

        if predictions.isna().any():
            raise ValueError(
                "Submission predictions contain missing values."
            )

        return predictions.to_numpy()

    @staticmethod
    def _extract_probabilities(predictions, test_dataframe):
        if not isinstance(predictions, pd.DataFrame):
            raise TypeError(
                "Multiclass probabilities must be a pandas DataFrame "
                "with one column per class."
            )

        if not predictions.index.equals(test_dataframe.index):
            raise ValueError(
                "Prediction index/order must match test dataframe."
            )

        values = predictions.to_numpy(dtype=float)

        if (
            not np.isfinite(values).all()
            or (values < 0).any()
            or (values > 1).any()
            or not np.allclose(values.sum(axis=1), 1.0, atol=1e-6)
        ):
            raise ValueError(
                "Multiclass probabilities must be between 0 and 1 "
                "and sum to 1 per row."
            )

        return values

    def build_submission(
        self,
        predictions,
        test_dataframe,
        sample_submission,
        spec,
        mapping,
    ):
        self._validate_mapping(mapping)
        self._validate_frame(test_dataframe, "test dataframe")
        self._validate_frame(sample_submission, "sample submission")

        task_type, id_column, prediction_column = (
            self._resolve_spec(spec)
        )

        self._validate_ids(
            test_dataframe,
            sample_submission,
            id_column,
        )

        if writes_probability_columns(spec):
            values = self._extract_probabilities(
                predictions,
                test_dataframe,
            )
            prediction_column = probability_columns(
                spec,
                predictions.columns,
                sample_submission.columns,
                id_column,
            )

        elif prediction_column not in sample_submission.columns:
            raise ValueError(
                f"Prediction column '{prediction_column}' is missing "
                "from sample submission schema."
            )

        elif writes_labels(spec):
            values = self._extract_labels(predictions, test_dataframe)

        else:
            values = self._extract_prediction_values(
                predictions,
                test_dataframe,
                prediction_column,
            )

        if (
            task_type == "classification"
            and not uses_multiclass(spec)
            and not writes_labels(spec)
        ):
            if (
                (values < 0).any()
                or (values > 1).any()
            ):
                raise ValueError(
                    "Binary classification probabilities must be "
                    "between 0 and 1."
                )

        submission = sample_submission.copy(deep=True)
        submission[prediction_column] = values

        if list(submission.columns) != list(sample_submission.columns):
            raise RuntimeError(
                "Submission schema changed unexpectedly."
            )

        if not submission[id_column].equals(
            sample_submission[id_column]
        ):
            raise RuntimeError(
                "Submission IDs changed unexpectedly."
            )

        if len(submission) != len(test_dataframe):
            raise RuntimeError(
                "Submission row count changed unexpectedly."
            )

        return submission

    @staticmethod
    def _slugify(value):
        slug = re.sub(
            r"[^a-zA-Z0-9_-]+",
            "_",
            str(value).strip(),
        ).strip("_")

        return slug or "competition"

    def _resolve_output_path(
        self,
        spec,
        run_id,
        output_path=None,
    ):
        if output_path is not None:
            path = Path(output_path)
        else:
            metadata = getattr(spec, "metadata", {})

            if not isinstance(metadata, dict):
                raise TypeError(
                    "Competition metadata must be a dictionary."
                )

            configured_path = metadata.get(
                "submission_output_path"
            )

            if configured_path:
                path = Path(configured_path)
            else:
                if not isinstance(run_id, str) or not run_id.strip():
                    raise ValueError(
                        "run_id must be provided when output_path "
                        "is not explicitly configured."
                    )

                competition_slug = self._slugify(
                    getattr(spec, "name", "competition")
                )

                run_slug = self._slugify(run_id)

                path = self.output_dir / (
                    f"{competition_slug}_{run_slug}.csv"
                )

        if path.suffix.lower() != ".csv":
            raise ValueError(
                "Submission output must use a .csv extension."
            )

        return path

    @staticmethod
    def save_submission(
        submission,
        output_path,
        overwrite=False,
    ):
        if not isinstance(submission, pd.DataFrame):
            raise TypeError("submission must be a pandas DataFrame.")

        if submission.empty:
            raise ValueError("Submission must not be empty.")

        if not isinstance(overwrite, bool):
            raise TypeError("overwrite must be a boolean.")

        output_path = Path(output_path)

        if output_path.suffix.lower() != ".csv":
            raise ValueError(
                "Submission output must use a .csv extension."
            )

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        if output_path.exists() and not overwrite:
            raise FileExistsError(
                f"Submission already exists: {output_path}. "
                "Set overwrite=True explicitly to replace it."
            )

        temporary_path = None

        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                newline="",
                suffix=".tmp",
                prefix=".submission_",
                dir=output_path.parent,
                delete=False,
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)

                submission.to_csv(
                    temporary_file,
                    index=False,
                )

                temporary_file.flush()
                os.fsync(temporary_file.fileno())

            if output_path.exists() and not overwrite:
                raise FileExistsError(
                    f"Submission already exists: {output_path}."
                )

            os.replace(temporary_path, output_path)

        finally:
            if (
                temporary_path is not None
                and temporary_path.exists()
            ):
                temporary_path.unlink()

        return output_path

    def generate(
        self,
        predictions,
        test_dataframe,
        sample_submission,
        spec,
        mapping,
        run_id,
        output_path=None,
        overwrite=False,
    ):
        submission = self.build_submission(
            predictions=predictions,
            test_dataframe=test_dataframe,
            sample_submission=sample_submission,
            spec=spec,
            mapping=mapping,
        )

        destination = self._resolve_output_path(
            spec=spec,
            run_id=run_id,
            output_path=output_path,
        )

        saved_path = self.save_submission(
            submission,
            destination,
            overwrite=overwrite,
        )

        return SubmissionGenerationResult(
            path=str(saved_path.resolve()),
            row_count=len(submission),
            columns=tuple(submission.columns),
            id_column=(
                getattr(spec, "id_column", None)
                or spec.dataset.id_column
            ),
            prediction_column=spec.prediction_column,
            submission=submission,
        )
