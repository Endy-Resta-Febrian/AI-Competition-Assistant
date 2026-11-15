from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class WorkflowStatus(str, Enum):
    INITIALIZED = "initialized"
    BLOCKED = "blocked"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class PreparedCompetitionData:
    """Validated output of task-specific dataset preparation."""

    preprocessing_result: Any
    readiness_certificate: Mapping[str, Any]
    feature_columns: Sequence[str]
    target_column: str
    task_type: str

    def __post_init__(self):
        if not isinstance(self.readiness_certificate, Mapping):
            raise TypeError(
                "readiness_certificate must be a mapping."
            )

        if self.readiness_certificate.get("status") != "READY":
            raise ValueError(
                "Prepared data requires a READY readiness certificate."
            )

        if self.readiness_certificate.get("ready") is not True:
            raise ValueError(
                "Readiness certificate must explicitly set ready=True."
            )

        if (
            not isinstance(self.feature_columns, Sequence)
            or isinstance(self.feature_columns, (str, bytes))
        ):
            raise TypeError("feature_columns must be a sequence of strings.")

        columns = list(self.feature_columns)

        if not columns:
            raise ValueError("At least one feature column is required.")

        if any(
            not isinstance(column, str) or not column.strip()
            for column in columns
        ):
            raise ValueError(
                "feature_columns must contain non-empty strings."
            )

        if len(columns) != len(set(columns)):
            raise ValueError("feature_columns must not contain duplicates.")

        if (
            not isinstance(self.target_column, str)
            or not self.target_column.strip()
        ):
            raise ValueError("target_column must be a non-empty string.")

        if not isinstance(self.task_type, str) or not self.task_type.strip():
            raise ValueError("task_type must be a non-empty string.")

        if self.target_column in columns:
            raise ValueError(
                "Target column must not be included in feature_columns."
            )

        if self.readiness_certificate.get("target_column") != self.target_column:
            raise ValueError(
                "Readiness certificate target_column does not match."
            )

        if self.readiness_certificate.get("task_type") != self.task_type:
            raise ValueError(
                "Readiness certificate task_type does not match."
            )

        certified_columns = self.readiness_certificate.get(
            "feature_columns"
        )

        if (
            not isinstance(certified_columns, Sequence)
            or isinstance(certified_columns, (str, bytes))
        ):
            raise ValueError(
                "Readiness certificate must contain feature_columns."
            )

        if list(certified_columns) != columns:
            raise ValueError(
                "Prepared feature_columns must exactly match the "
                "readiness certificate, including order."
            )

        result_certificate = getattr(
            self.preprocessing_result,
            "readiness_certificate",
            None,
        )

        if not isinstance(result_certificate, Mapping):
            raise ValueError(
                "preprocessing_result must expose its readiness_certificate."
            )

        if dict(result_certificate) != dict(self.readiness_certificate):
            raise ValueError(
                "Prepared certificate does not match the preprocessing "
                "result certificate."
            )

        self.feature_columns = columns


class CompetitionTaskAdapter(ABC):
    """Standard interface implemented by each supported task."""

    @property
    @abstractmethod
    def task_type(self) -> str:
        """Return the task identifier supported by this adapter."""
        raise NotImplementedError

    @abstractmethod
    def prepare(self, train_dataframe, spec, mapping):
        """Prepare data and produce a READY-certified result."""
        raise NotImplementedError

    @abstractmethod
    def train(self, prepared_data, spec):
        """Train task-specific candidate models."""
        raise NotImplementedError

    @abstractmethod
    def compare(self, training_result, prepared_data, spec):
        """Evaluate candidate models using competition requirements."""
        raise NotImplementedError

    @abstractmethod
    def select_model(
        self,
        comparison_result,
        training_result,
        prepared_data,
        spec,
    ):
        """Select a model using the configured competition metric."""
        raise NotImplementedError

    @abstractmethod
    def final_evaluate(
        self,
        selection_result,
        training_result,
        prepared_data,
        spec,
    ):
        """Run final evaluation with readiness validation."""
        raise NotImplementedError

    @abstractmethod
    def predict(self, final_evaluation_result, test_features, spec, mapping):
        """Generate predictions for the competition test dataset."""
        raise NotImplementedError


@dataclass
class CompetitionRunResult:
    """Standard result container for a complete competition run."""

    run_id: str
    competition_name: str
    task_type: str
    status: WorkflowStatus = WorkflowStatus.INITIALIZED

    mapping: dict = field(default_factory=dict)
    readiness_certificate: Mapping[str, Any] | None = None
    prepared_data: PreparedCompetitionData | None = None

    training_result: Any = None
    comparison_result: Any = None
    selection_result: Any = None
    final_evaluation_result: Any = None

    final_model: Any = None
    predictions: Any = None
    submission_path: str | None = None

    artifacts: dict = field(default_factory=dict)
    errors: list = field(default_factory=list)
    warnings: list = field(default_factory=list)

    def __post_init__(self):
        for field_name in ("run_id", "competition_name", "task_type"):
            value = getattr(self, field_name)

            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"{field_name} must be a non-empty string."
                )

        if isinstance(self.status, str):
            self.status = WorkflowStatus(self.status)

        if not isinstance(self.status, WorkflowStatus):
            raise TypeError("status must be a WorkflowStatus value.")

    @property
    def is_successful(self) -> bool:
        return self.status == WorkflowStatus.COMPLETED
