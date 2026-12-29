from collections.abc import Mapping
from pathlib import Path
from uuid import uuid4

import pandas as pd

from src.dataset.readiness_integration import readiness_warnings
from src.submission.engine import SubmissionEngine
from src.competition.dataset_mapper import DatasetMapper
from src.competition.loader import load_competition_spec
from src.competition.task_registry import TaskRegistry
from src.competition.workflow_contracts import (
    CompetitionRunResult,
    WorkflowStatus,
)


class _WorkflowBlocked(Exception):
    """Internal signal for a workflow that must not proceed."""


class UniversalCompetitionWorkflow:
    """Orchestrate supported competitions without task-specific logic."""

    def __init__(
        self,
        spec_path,
        task_registry=None,
        mapper_factory=None,
        spec_loader=None,
        csv_reader=None,
        run_id_factory=None,
        submission_engine=None,
    ):
        self.spec_path = Path(spec_path)
        self.task_registry = task_registry or TaskRegistry()
        self.mapper_factory = mapper_factory or DatasetMapper
        self.spec_loader = spec_loader or load_competition_spec
        self.csv_reader = csv_reader or pd.read_csv
        self.run_id_factory = run_id_factory or (
            lambda: uuid4().hex
        )
        self.submission_engine = (
            submission_engine or SubmissionEngine()
        )

    @staticmethod
    def _issue_value(issue, field, default=None):
        if isinstance(issue, Mapping):
            return issue.get(field, default)

        return getattr(issue, field, default)

    @classmethod
    def _collect_issue_messages(cls, spec):
        warnings = []
        blockers = []

        for issue in getattr(spec, "issues", []):
            message = cls._issue_value(
                issue, "message", str(issue)
            )
            severity = cls._issue_value(
                issue, "severity", "warning"
            )
            required = cls._issue_value(
                issue, "resolution_required", False
            )

            if required or severity == "error":
                blockers.append(str(message))
            else:
                warnings.append(str(message))

        return warnings, blockers

    @staticmethod
    def _read_dataset(csv_reader, path, label):
        if path is None or not str(path).strip():
            raise ValueError(
                f"{label} dataset path is not configured."
            )

        source = Path(path)

        if not source.is_file():
            raise FileNotFoundError(
                f"{label} dataset not found: {source}"
            )

        dataframe = csv_reader(
            source,
            encoding="utf-8-sig",
            low_memory=False,
        )

        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError(
                f"{label} dataset reader must return a DataFrame."
            )

        if dataframe.empty:
            raise ValueError(
                f"{label} dataset must not be empty."
            )

        return dataframe

    @staticmethod
    def _validate_mapping(mapping):
        if not isinstance(mapping, Mapping):
            raise TypeError(
                "Dataset mapper must return a mapping."
            )

        if mapping.get("valid") is not True:
            errors = mapping.get("errors", [])
            details = "; ".join(str(item) for item in errors)

            raise _WorkflowBlocked(
                "Dataset mapping is invalid. "
                + (details if details else "Readiness cannot proceed.")
            )

        feature_columns = mapping.get("feature_columns")

        if (
            not isinstance(feature_columns, list)
            or not feature_columns
        ):
            raise _WorkflowBlocked(
                "Mapping must provide non-empty feature_columns."
            )

        if (
            any(
                not isinstance(column, str) or not column.strip()
                for column in feature_columns
            )
            or len(feature_columns) != len(set(feature_columns))
        ):
            raise _WorkflowBlocked(
                "Mapped feature columns must be unique non-empty strings."
            )

        checks = mapping.get("checks")

        if not isinstance(checks, Mapping):
            raise _WorkflowBlocked(
                "Dataset mapping must provide integrity checks."
            )

        if checks.get("target_absent_from_test") is not True:
            raise _WorkflowBlocked(
                "Target absence from test dataset is not verified."
            )

        return feature_columns

    @staticmethod
    def _validate_prepared_data(prepared_data, spec, feature_columns):
        from src.competition.workflow_contracts import (
            PreparedCompetitionData,
        )

        if not isinstance(prepared_data, PreparedCompetitionData):
            raise TypeError(
                "Task adapter must return PreparedCompetitionData."
            )

        if prepared_data.task_type != spec.task_type:
            raise _WorkflowBlocked(
                "Prepared data task_type does not match competition spec."
            )

        if prepared_data.target_column != spec.target_column:
            raise _WorkflowBlocked(
                "Prepared data target does not match competition spec."
            )

        if prepared_data.feature_columns != feature_columns:
            raise _WorkflowBlocked(
                "Prepared feature columns do not match dataset mapping."
            )

        return prepared_data

    @staticmethod
    def _is_readiness_failure(error):
        message = str(error).lower()

        return (
            "readiness" in message
            and (
                "blocked" in message
                or "not ready" in message
                or "belum ready" in message
            )
        )

    def run(self):
        """Run preparation, training, selection, refit and inference.

        Returns a structured CompetitionRunResult. Submission file
        generation is handled by the separate SubmissionEngine.
        """

        result = CompetitionRunResult(
            run_id=str(self.run_id_factory()),
            competition_name="unknown",
            task_type="unknown",
        )

        try:
            # 1. Load and validate competition specification.
            spec = self.spec_loader(self.spec_path)

            result.competition_name = spec.name
            result.task_type = spec.task_type

            # 2. Resolve all explicitly unresolved competition issues.
            issue_warnings, blockers = self._collect_issue_messages(spec)
            result.warnings.extend(issue_warnings)

            if blockers:
                raise _WorkflowBlocked(
                    "Competition issues require resolution: "
                    + "; ".join(blockers)
                )

            # 3. Resolve a task adapter.
            try:
                adapter = self.task_registry.resolve(spec.task_type)
            except ValueError as exc:
                raise _WorkflowBlocked(
                    f"Task adapter unavailable: {exc}"
                ) from exc

            # 4. Map and validate all competition datasets.
            mapper = self.mapper_factory(spec)
            mapping = mapper.map()
            result.mapping = mapping

            feature_columns = self._validate_mapping(mapping)

            # 5. Read training and test datasets.
            train_dataframe = self._read_dataset(
                self.csv_reader,
                spec.dataset.train_path,
                "Training",
            )

            test_dataframe = self._read_dataset(
                self.csv_reader,
                spec.dataset.test_path,
                "Test",
            )

            sample_submission = self._read_dataset(
                self.csv_reader,
                spec.dataset.sample_submission_path,
                "Sample submission",
            )

            required_test_columns = [
                column
                for column in feature_columns
                if column not in test_dataframe.columns
            ]

            if required_test_columns:
                raise _WorkflowBlocked(
                    "Test dataset is missing mapped features: "
                    f"{required_test_columns}."
                )

            # 6. Task-specific preprocessing and mandatory readiness gate.
            prepared_data = adapter.prepare(
                train_dataframe,
                spec,
                mapping,
            )

            prepared_data = self._validate_prepared_data(
                prepared_data,
                spec,
                feature_columns,
            )

            result.prepared_data = prepared_data
            result.readiness_certificate = (
                prepared_data.readiness_certificate
            )
            result.warnings.extend(
                readiness_warnings(result.readiness_certificate)
            )

            # 7. Train candidate models.
            training_result = adapter.train(
                prepared_data,
                spec,
            )
            result.training_result = training_result

            # 8. Compare candidate models.
            comparison_result = adapter.compare(
                training_result,
                prepared_data,
                spec,
            )
            result.comparison_result = comparison_result

            # 9. Select according to the configured competition metric.
            selection_result = adapter.select_model(
                comparison_result,
                training_result,
                prepared_data,
                spec,
            )
            result.selection_result = selection_result

            # 10. Final evaluation and readiness-protected refit.
            final_result = adapter.final_evaluate(
                selection_result,
                training_result,
                prepared_data,
                spec,
            )
            result.final_evaluation_result = final_result

            result.final_model = getattr(
                final_result,
                "pipeline",
                None,
            )

            if result.final_model is None:
                result.final_model = getattr(
                    final_result,
                    "model",
                    None,
                )

            # 11. Generate predictions using mapped test features only.
            test_features = test_dataframe.loc[
                :, feature_columns
            ].copy()

            predictions = adapter.predict(
                final_result,
                test_features,
                spec,
                mapping,
            )

            if len(predictions) != len(test_features):
                raise ValueError(
                    "Prediction count does not match test dataset rows."
                )

            if isinstance(predictions, pd.Series):
                if not predictions.index.equals(test_features.index):
                    raise ValueError(
                        "Prediction index/order does not match test data."
                    )

            result.predictions = predictions

            metadata = getattr(spec, "metadata", {})

            if not isinstance(metadata, dict):
                raise TypeError(
                    "Competition metadata must be a dictionary."
                )

            overwrite = metadata.get("submission_overwrite", False)

            if not isinstance(overwrite, bool):
                raise ValueError(
                    "metadata.submission_overwrite must be a boolean."
                )

            submission_result = self.submission_engine.generate(
                predictions=predictions,
                test_dataframe=test_dataframe,
                sample_submission=sample_submission,
                spec=spec,
                mapping=mapping,
                run_id=result.run_id,
                overwrite=overwrite,
            )

            if not Path(submission_result.path).is_file():
                raise RuntimeError(
                    "SubmissionEngine returned a path that does not exist."
                )

            result.submission_path = submission_result.path

            result.artifacts.update({
                "feature_columns": list(feature_columns),
                "training_rows": int(len(train_dataframe)),
                "test_rows": int(len(test_dataframe)),
                "selected_model_name": (
                    selection_result.selected_model_name
                ),
                "selection_metric": (
                    selection_result.selection_metric
                ),
                "final_metrics": getattr(
                    final_result,
                    "metrics",
                    {},
                ),
                "prediction_count": int(len(predictions)),
                "submission_rows": submission_result.row_count,
                "submission_columns": list(
                    submission_result.columns
                ),
            })

            result.status = WorkflowStatus.COMPLETED
            return result

        except _WorkflowBlocked as exc:
            result.status = WorkflowStatus.BLOCKED
            result.errors.append(
                f"{type(exc).__name__}: {exc}"
            )
            return result

        except Exception as exc:
            result.errors.append(
                f"{type(exc).__name__}: {exc}"
            )

            if self._is_readiness_failure(exc):
                result.status = WorkflowStatus.BLOCKED
            else:
                result.status = WorkflowStatus.FAILED

            return result
