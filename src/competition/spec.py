from dataclasses import asdict, dataclass, field
from math import isfinite
from typing import Optional


def _validate_optional_string(value, field_name):
    if value is not None and (
        not isinstance(value, str) or not value.strip()
    ):
        return [f"{field_name} must be a non-empty string or None."]
    return []


@dataclass
class CompetitionIssue:
    """Records an ambiguity, conflict, or risk found during analysis."""

    category: str
    message: str
    severity: str = "warning"
    source: Optional[str] = None
    resolution_required: bool = False

    def validate(self):
        errors = []

        if not isinstance(self.category, str) or not self.category.strip():
            errors.append("Issue category must be a non-empty string.")

        if not isinstance(self.message, str) or not self.message.strip():
            errors.append("Issue message must be a non-empty string.")

        if self.severity not in {"info", "warning", "error"}:
            errors.append("Issue severity must be info, warning, or error.")

        errors.extend(_validate_optional_string(self.source, "source"))

        if not isinstance(self.resolution_required, bool):
            errors.append("resolution_required must be a boolean.")

        return errors


@dataclass
class DatasetMapping:
    """Stores dataset paths and the intended role of dataset columns."""

    train_path: Optional[str] = None
    test_path: Optional[str] = None
    sample_submission_path: Optional[str] = None

    id_column: Optional[str] = None
    target_column: Optional[str] = None

    feature_columns: list = field(default_factory=list)
    categorical_columns: list = field(default_factory=list)
    numerical_columns: list = field(default_factory=list)
    excluded_columns: list = field(default_factory=list)

    def validate(self):
        errors = []

        for field_name in (
            "train_path",
            "test_path",
            "sample_submission_path",
            "id_column",
            "target_column",
        ):
            value = getattr(self, field_name)
            errors.extend(
                _validate_optional_string(value, field_name)
            )

        list_fields = (
            "feature_columns",
            "categorical_columns",
            "numerical_columns",
            "excluded_columns",
        )

        for field_name in list_fields:
            values = getattr(self, field_name)

            if not isinstance(values, list):
                errors.append(f"{field_name} must be a list.")
                continue

            if any(
                not isinstance(value, str) or not value.strip()
                for value in values
            ):
                errors.append(
                    f"{field_name} must contain non-empty strings."
                )
                continue

            if len(values) != len(set(values)):
                errors.append(f"{field_name} contains duplicate values.")

        if (
            isinstance(self.id_column, str)
            and isinstance(self.target_column, str)
            and self.id_column == self.target_column
        ):
            errors.append(
                "ID column and target column cannot be identical."
            )

        features = self.feature_columns
        categorical = self.categorical_columns
        numerical = self.numerical_columns
        excluded = self.excluded_columns

        if all(isinstance(value, list) for value in (
            features, categorical, numerical, excluded
        )):
            feature_set = set(
                value for value in features if isinstance(value, str)
            )
            categorical_set = set(
                value for value in categorical if isinstance(value, str)
            )
            numerical_set = set(
                value for value in numerical if isinstance(value, str)
            )
            excluded_set = set(
                value for value in excluded if isinstance(value, str)
            )

            if features:
                unlisted = (categorical_set | numerical_set) - feature_set
                if unlisted:
                    errors.append(
                        "Categorical and numerical columns must belong "
                        f"to feature_columns: {sorted(unlisted)}."
                    )

            overlap = categorical_set & numerical_set
            if overlap:
                errors.append(
                    "Columns cannot be both categorical and numerical: "
                    f"{sorted(overlap)}."
                )

            excluded_overlap = excluded_set & feature_set
            if excluded_overlap:
                errors.append(
                    "Excluded columns cannot also be feature columns: "
                    f"{sorted(excluded_overlap)}."
                )

        return errors


@dataclass
class CompetitionSpec:
    """Structured, competition-independent specification."""

    name: str
    description: str = ""

    task_type: Optional[str] = None
    target_column: Optional[str] = None
    id_column: Optional[str] = None

    evaluation_metric: Optional[str] = None
    metric_direction: Optional[str] = None

    # Fraction of records eligible for review, e.g. 0.05 means 5%.
    audit_fraction: Optional[float] = None

    # Name of the probability/prediction column in the submission file.
    prediction_column: Optional[str] = None

    constraints: list = field(default_factory=list)
    dataset: DatasetMapping = field(default_factory=DatasetMapping)
    issues: list = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

    def validate(self):
        errors = []

        if not isinstance(self.name, str) or not self.name.strip():
            errors.append("Competition name cannot be empty.")

        for field_name in (
            "description",
            "task_type",
            "target_column",
            "id_column",
            "evaluation_metric",
            "prediction_column",
        ):
            value = getattr(self, field_name)
            if field_name == "description":
                if not isinstance(value, str):
                    errors.append("description must be a string.")
            else:
                errors.extend(
                    _validate_optional_string(value, field_name)
                )

        if self.metric_direction not in {None, "minimize", "maximize"}:
            errors.append(
                "Metric direction must be minimize, maximize, or None."
            )

        if self.audit_fraction is not None:
            if (
                isinstance(self.audit_fraction, bool)
                or not isinstance(self.audit_fraction, (int, float))
                or not isfinite(self.audit_fraction)
                or not 0 < self.audit_fraction <= 1
            ):
                errors.append(
                    "audit_fraction must be a finite number greater "
                    "than 0 and at most 1."
                )

        if not isinstance(self.dataset, DatasetMapping):
            errors.append("dataset must be a DatasetMapping instance.")
        else:
            errors.extend(self.dataset.validate())

            for field_name in ("id_column", "target_column"):
                spec_value = getattr(self, field_name)
                dataset_value = getattr(self.dataset, field_name)

                if (
                    spec_value is not None
                    and dataset_value is not None
                    and spec_value != dataset_value
                ):
                    errors.append(
                        f"{field_name} conflicts between CompetitionSpec "
                        "and DatasetMapping."
                    )

            if isinstance(self.dataset.feature_columns, list):
                effective_id = self.id_column or self.dataset.id_column
                effective_target = (
                    self.target_column or self.dataset.target_column
                )

                declared_features = {
                    column
                    for column in self.dataset.feature_columns
                    if isinstance(column, str)
                }

                protected_columns = {
                    column
                    for column in (effective_id, effective_target)
                    if isinstance(column, str)
                }

                protected_overlap = declared_features & protected_columns

                if protected_overlap:
                    errors.append(
                        "ID and target columns cannot be declared as "
                        f"features: {sorted(protected_overlap)}."
                    )

        if not isinstance(self.issues, list):
            errors.append("issues must be a list.")
        else:
            for index, issue in enumerate(self.issues):
                if not isinstance(issue, CompetitionIssue):
                    errors.append(
                        f"issues[{index}] must be a CompetitionIssue."
                    )
                else:
                    errors.extend(
                        f"issues[{index}]: {error}"
                        for error in issue.validate()
                    )

        if not isinstance(self.constraints, list):
            errors.append("constraints must be a list.")
        elif any(
            not isinstance(item, str) or not item.strip()
            for item in self.constraints
        ):
            errors.append(
                "constraints must contain non-empty strings."
            )

        if not isinstance(self.metadata, dict):
            errors.append("metadata must be a dictionary.")

        return errors

    def to_dict(self):
        """Convert the specification into JSON-compatible data."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        """Reconstruct a specification, including nested dataclasses."""
        if not isinstance(data, dict):
            raise TypeError(
                "Competition specification must be a dictionary."
            )

        values = dict(data)

        dataset_data = values.get("dataset", {})
        if isinstance(dataset_data, dict):
            values["dataset"] = DatasetMapping(**dataset_data)
        elif not isinstance(dataset_data, DatasetMapping):
            raise TypeError(
                "dataset must be a dictionary or DatasetMapping."
            )

        issue_data = values.get("issues", [])
        if not isinstance(issue_data, list):
            raise TypeError("issues must be a list.")

        reconstructed_issues = []
        for index, item in enumerate(issue_data):
            if isinstance(item, CompetitionIssue):
                reconstructed_issues.append(item)
            elif isinstance(item, dict):
                reconstructed_issues.append(CompetitionIssue(**item))
            else:
                raise TypeError(
                    f"issues[{index}] must be a dictionary or "
                    "CompetitionIssue."
                )

        values["issues"] = reconstructed_issues
        return cls(**values)
