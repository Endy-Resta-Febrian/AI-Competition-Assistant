from collections.abc import Mapping
from numbers import Real
from math import isfinite

import numpy as np
import pandas as pd

from src.competition.adapters.base import AdapterSelectionResult
from src.competition.workflow_contracts import (
    CompetitionTaskAdapter,
    PreparedCompetitionData,
)
from src.cleaning.classification_preprocessing import (
    ClassificationPreprocessor,
)
from src.training.classification_trainer import ClassificationTrainer
from src.evaluation.classification_model_comparison import (
    ClassificationModelComparison,
    ClassificationTrainerInput,
)
from src.evaluation.classification_final_evaluation import (
    ClassificationFinalEvaluator,
)
from src.evaluation.metric_registry import EvaluationMetricRegistry
from src.evaluation.metric_ranking import MetricRanker
from src.competition.multiclass import (
    LABEL_METRICS,
    MULTICLASS_METRICS,
    plain_labels,
    uses_multiclass,
)


class ClassificationTaskAdapter(CompetitionTaskAdapter):
    """Adapter for binary and multiclass classification competitions.

    ``uses_multiclass(spec)`` decides the kind before any data is read.
    """

    SUPPORTED_BINARY_METRICS = frozenset({
        "normalized_recall_at_k",
        "precision_at_k",
        "recall_at_k",
        "lift_at_k",
        "average_precision",
        "roc_auc",
        "brier_score",
        "log_loss",
        "f1",
    }) | LABEL_METRICS
    # Only these look at the top of the ranking, so only they need a budget.
    AUDIT_METRICS = frozenset({
        "normalized_recall_at_k",
        "precision_at_k",
        "recall_at_k",
        "lift_at_k",
    })
    DEFAULT_AUDIT_FRACTION = 0.05

    def __init__(
        self,
        random_state=42,
        preprocessor=None,
        trainer=None,
        comparator=None,
        final_evaluator=None,
        registry=None,
        ranker=None,
    ):
        self.random_state = random_state

        self.preprocessor = preprocessor or ClassificationPreprocessor(
            random_state=random_state
        )

        self.trainer = trainer
        self.comparator = comparator
        self.final_evaluator = final_evaluator

        self.registry = registry or EvaluationMetricRegistry()
        self.ranker = ranker or MetricRanker(self.registry)

    @property
    def task_type(self):
        return "classification"

    def _validate_spec(self, spec):
        if getattr(spec, "task_type", None) != self.task_type:
            raise ValueError(
                "ClassificationTaskAdapter only supports "
                "task_type='classification'."
            )

        definition = self.registry.validate(
            getattr(spec, "evaluation_metric", None),
            task_type=self.task_type,
        )

        if uses_multiclass(spec, self.registry):
            return self._validate_multiclass_spec(spec, definition)

        if definition.name not in self.SUPPORTED_BINARY_METRICS:
            raise ValueError(
                f"Metric '{definition.name}' is not supported by the "
                "current binary classification evaluation pipeline. For "
                "three or more classes, remove metadata.positive_label or "
                "set metadata.classification_type to 'multiclass'."
            )

        self._validate_direction(spec, definition)

        audit_fraction = getattr(spec, "audit_fraction", None)

        if (
            audit_fraction is not None
            or definition.name in self.AUDIT_METRICS
        ) and (
            isinstance(audit_fraction, bool)
            or not isinstance(audit_fraction, Real)
            or not isfinite(audit_fraction)
            or not 0 < audit_fraction <= 1
        ):
            raise ValueError(
                f"Metric '{definition.name}' requires a finite "
                "audit_fraction in the range (0, 1]."
            )

        metadata = getattr(spec, "metadata", None)

        if not isinstance(metadata, dict):
            raise TypeError("Competition metadata must be a dictionary.")

        if "positive_label" not in metadata:
            raise ValueError(
                "Binary classification requires an explicit "
                "metadata.positive_label."
            )

        positive_label = metadata["positive_label"]

        if positive_label is None:
            raise ValueError(
                "metadata.positive_label must not be None."
            )

        tie_breakers = metadata.get("metric_tie_breakers", [])

        if not isinstance(tie_breakers, list):
            raise TypeError(
                "metadata.metric_tie_breakers must be a list."
            )

        for tie_breaker in tie_breakers:
            tie_definition = self.registry.validate(
                tie_breaker,
                task_type=self.task_type,
            )

            if tie_definition.name not in self.SUPPORTED_BINARY_METRICS:
                raise ValueError(
                    f"Tie-breaker '{tie_definition.name}' is not supported "
                    "by binary classification evaluation."
                )

            if (
                audit_fraction is None
                and tie_definition.name in self.AUDIT_METRICS
            ):
                raise ValueError(
                    f"Tie-breaker '{tie_definition.name}' requires an "
                    "audit_fraction."
                )

        return {
            "definition": definition,
            "kind": "binary",
            "audit_fraction": (
                None if audit_fraction is None else float(audit_fraction)
            ),
            "positive_label": positive_label,
            "tie_breakers": tie_breakers,
            "metadata": metadata,
        }

    def _audit_fraction(self, configuration, preprocessing_result):
        """The configured budget, or one that is only reported.

        The default holds at least one row of the smallest partition.
        """
        if configuration["kind"] == "multiclass":
            return None
        if configuration["audit_fraction"] is not None:
            return configuration["audit_fraction"]
        rows = min(
            len(preprocessing_result.y_validation),
            len(preprocessing_result.y_test),
        )
        return min(1.0, max(self.DEFAULT_AUDIT_FRACTION, 1.5 / rows))

    @staticmethod
    def _validate_direction(spec, definition):
        configured_direction = getattr(
            spec, "metric_direction", None
        )

        if (
            configured_direction is not None
            and configured_direction != definition.direction
        ):
            raise ValueError(
                f"Configured metric direction '{configured_direction}' "
                f"conflicts with '{definition.direction}' for "
                f"'{definition.name}'."
            )

    def _validate_multiclass_spec(self, spec, definition):
        """audit_fraction and positive_label have no meaning here."""
        if definition.name not in MULTICLASS_METRICS:
            raise ValueError(
                f"Metric '{definition.name}' is not supported for "
                f"multiclass classification; use one of "
                f"{sorted(MULTICLASS_METRICS)}."
            )

        self._validate_direction(spec, definition)

        metadata = getattr(spec, "metadata", None)

        if not isinstance(metadata, dict):
            raise TypeError("Competition metadata must be a dictionary.")

        tie_breakers = metadata.get("metric_tie_breakers", [])

        if not isinstance(tie_breakers, list):
            raise TypeError(
                "metadata.metric_tie_breakers must be a list."
            )

        for tie_breaker in tie_breakers:
            name = self.registry.validate(
                tie_breaker,
                task_type=self.task_type,
            ).name

            if name not in MULTICLASS_METRICS:
                raise ValueError(
                    f"Tie-breaker '{name}' is not supported "
                    "by multiclass classification evaluation."
                )

        return {
            "definition": definition,
            "kind": "multiclass",
            "audit_fraction": None,
            "positive_label": None,
            "tie_breakers": tie_breakers,
            "metadata": metadata,
        }

    @staticmethod
    def _validate_prepared(prepared_data):
        if not isinstance(prepared_data, PreparedCompetitionData):
            raise TypeError(
                "prepared_data must be PreparedCompetitionData."
            )

        if prepared_data.task_type != "classification":
            raise ValueError(
                "Prepared data is not a classification dataset."
            )

        return prepared_data.preprocessing_result

    def prepare(self, train_dataframe, spec, mapping):
        configuration = self._validate_spec(spec)

        if not isinstance(train_dataframe, pd.DataFrame):
            raise TypeError(
                "train_dataframe must be a pandas DataFrame."
            )

        if not isinstance(mapping, Mapping):
            raise TypeError("mapping must be a mapping.")

        if mapping.get("valid") is not True:
            raise ValueError(
                "Dataset mapping is not valid. Preparation is blocked."
            )

        feature_columns = mapping.get("feature_columns")
        feature_roles = mapping.get("feature_roles")
        target_column = getattr(spec, "target_column", None)

        if (
            not isinstance(feature_columns, list)
            or not feature_columns
        ):
            raise ValueError(
                "Dataset mapping must declare non-empty feature_columns."
            )

        if not isinstance(feature_roles, Mapping):
            raise ValueError(
                "Dataset mapping must declare feature_roles."
            )

        if (
            not isinstance(target_column, str)
            or not target_column.strip()
        ):
            raise ValueError(
                "Competition target_column must be configured."
            )

        if target_column in feature_columns:
            raise ValueError(
                "Target column cannot be included in model features."
            )

        required_columns = feature_columns + [target_column]

        missing = [
            column
            for column in required_columns
            if column not in train_dataframe.columns
        ]

        if missing:
            raise ValueError(
                f"Training dataframe is missing required columns: {missing}."
            )

        model_dataframe = train_dataframe.loc[
            :, required_columns
        ].copy()

        metadata = configuration["metadata"]

        preprocessing_result = self.preprocessor.prepare(
            model_dataframe,
            target=target_column,
            feature_roles=dict(feature_roles),
            reviewed_findings=metadata.get("reviewed_findings"),
            class_imbalance_strategy=metadata.get(
                "class_imbalance_strategy"
            ),
            target_missing_policy=metadata.get(
                "target_missing_policy", "drop"
            ),
        )

        classes = getattr(preprocessing_result, "classes", None)

        multiclass = configuration["kind"] == "multiclass"

        if multiclass and (classes is None or len(classes) < 3):
            raise ValueError(
                "The competition is configured as multiclass, but the "
                "training target has fewer than three classes. For two "
                "classes, set metadata.positive_label and a binary metric."
            )

        if not multiclass and (classes is None or len(classes) != 2):
            raise ValueError(
                "The competition is configured as binary, which only "
                "supports binary targets. For three or more classes, "
                "remove metadata.positive_label and use one of the metrics "
                f"{sorted(MULTICLASS_METRICS)}."
            )

        positive_label = configuration["positive_label"]

        if not multiclass and not any(
            label == positive_label for label in classes
        ):
            raise ValueError(
                "Configured positive_label is not present in "
                "the training target classes."
            )

        certificate = getattr(
            preprocessing_result,
            "readiness_certificate",
            None,
        )

        if not isinstance(certificate, Mapping):
            raise ValueError(
                "Preprocessing did not return a readiness certificate."
            )

        return PreparedCompetitionData(
            preprocessing_result=preprocessing_result,
            readiness_certificate=certificate,
            feature_columns=certificate.get("feature_columns", []),
            target_column=target_column,
            task_type=self.task_type,
        )

    def train(self, prepared_data, spec):
        configuration = self._validate_spec(spec)
        preprocessing_result = self._validate_prepared(prepared_data)

        trainer = self.trainer or ClassificationTrainer(
            random_state=self.random_state,
            positive_label=configuration["positive_label"],
        )

        result = trainer.train(preprocessing_result)

        if not getattr(result, "models", None):
            raise RuntimeError(
                "Classification training produced no successful models."
            )

        trained_positive_label = getattr(
            result, "positive_label", None
        )

        if trained_positive_label != configuration["positive_label"]:
            raise ValueError(
                "Trainer positive_label does not match the competition "
                "configuration."
            )

        return result

    def compare(self, training_result, prepared_data, spec):
        configuration = self._validate_spec(spec)
        preprocessing_result = self._validate_prepared(prepared_data)

        if getattr(training_result, "positive_label", None) != (
            configuration["positive_label"]
        ):
            raise ValueError(
                "Training result positive_label does not match "
                "the competition configuration."
            )

        comparator = self.comparator or (
            ClassificationModelComparison()
            if configuration["kind"] == "multiclass"
            else ClassificationModelComparison(
                audit_fraction=self._audit_fraction(
                    configuration, preprocessing_result
                )
            )
        )

        return comparator.compare(
            training_result,
            preprocessing_result,
        )

    def select_model(
        self,
        comparison_result,
        training_result,
        prepared_data,
        spec,
    ):
        configuration = self._validate_spec(spec)
        preprocessing_result = self._validate_prepared(prepared_data)

        kind = configuration["kind"]

        if getattr(comparison_result, "task_type", None) != kind:
            raise ValueError(
                f"The competition specification requires {kind} "
                "comparison results."
            )

        if getattr(training_result, "positive_label", None) != (
            configuration["positive_label"]
        ):
            raise ValueError(
                "Training result positive_label does not match "
                "the competition configuration."
            )

        ranked = self.ranker.rank(
            comparison_table=comparison_result.comparison_table,
            metric_name=configuration["definition"].name,
            task_type=self.task_type,
            tie_breakers=configuration["tie_breakers"],
        )

        selected = ranked.iloc[0]
        selected_model_name = selected["model_name"]

        if selected_model_name not in training_result.models:
            raise ValueError(
                "Selected model is not present in training_result.models."
            )

        return AdapterSelectionResult(
            selected_model_name=selected_model_name,
            selected_model_metrics=(
                selected.drop("model_name").to_dict()
            ),
            ranking_table=ranked,
            selection_metric=configuration["definition"].name,
            task_type=kind,
            training_result=training_result,
            comparison_result=comparison_result,
            audit_fraction=self._audit_fraction(
                configuration, preprocessing_result
            ),
        )

    def final_evaluate(
        self,
        selection_result,
        training_result,
        prepared_data,
        spec,
    ):
        configuration = self._validate_spec(spec)
        preprocessing_result = self._validate_prepared(prepared_data)

        if selection_result.training_result is not training_result:
            raise ValueError(
                "Selection and final evaluation training results differ."
            )

        kind = configuration["kind"]

        if getattr(selection_result, "task_type", None) != kind:
            raise ValueError(
                f"Final evaluation requires a {kind} selection result."
            )

        if kind == "binary" and not np.isclose(
            float(selection_result.audit_fraction),
            self._audit_fraction(configuration, preprocessing_result),
        ):
            raise ValueError(
                "Selection audit_fraction does not match competition spec."
            )

        options = {"preprocessor": self.preprocessor}

        if kind == "binary":
            options["audit_fraction"] = self._audit_fraction(
                configuration, preprocessing_result
            )

        evaluator = self.final_evaluator or ClassificationFinalEvaluator(
            **options
        )

        return evaluator.evaluate(
            selection_result,
            training_result,
            preprocessing_result,
        )

    def predict(
        self,
        final_evaluation_result,
        test_features,
        spec,
        mapping,
    ):
        configuration = self._validate_spec(spec)

        if not isinstance(test_features, pd.DataFrame):
            raise TypeError(
                "test_features must be a pandas DataFrame."
            )

        if test_features.empty:
            raise ValueError("test_features must not be empty.")

        if not isinstance(mapping, Mapping) or mapping.get("valid") is not True:
            raise ValueError(
                "A valid dataset mapping is required for inference."
            )

        selected_columns = mapping.get("feature_columns")

        if not isinstance(selected_columns, list) or not selected_columns:
            raise ValueError(
                "Validated mapping must provide feature_columns."
            )

        if (
            any(
                not isinstance(column, str) or not column.strip()
                for column in selected_columns
            )
            or len(selected_columns) != len(set(selected_columns))
        ):
            raise ValueError(
                "Mapping feature_columns must be unique non-empty strings."
            )

        missing = [
            column for column in selected_columns
            if column not in test_features.columns
        ]

        if missing:
            raise ValueError(
                f"Test data is missing certified features: {missing}."
            )

        X_test = test_features.loc[:, selected_columns]

        model = getattr(final_evaluation_result, "model", None)

        if model is None:
            raise ValueError(
                "Final evaluation result does not contain a fitted model."
            )

        input_type = getattr(
            final_evaluation_result,
            "model_input_type",
            None,
        )

        if input_type == "raw":
            categorical_features = getattr(
                final_evaluation_result,
                "categorical_features",
                [],
            )

            model_input = ClassificationTrainerInput.prepare_raw(
                X_test,
                categorical_features,
            )

        elif input_type == "processed":
            model_input = X_test

        else:
            raise ValueError(
                f"Unsupported final model input type: {input_type}."
            )

        if not callable(getattr(model, "predict_proba", None)):
            raise TypeError(
                "Final classification model must support predict_proba()."
            )

        classes = np.asarray(
            getattr(final_evaluation_result, "classes", [])
        )

        multiclass = configuration["kind"] == "multiclass"

        if multiclass and (classes.ndim != 1 or len(classes) < 3):
            raise ValueError(
                "Final evaluation must contain at least three classes."
            )

        if not multiclass and (classes.ndim != 1 or len(classes) != 2):
            raise ValueError(
                "Final evaluation must contain exactly two classes."
            )

        positive_label = configuration["positive_label"]
        positive_indices = np.flatnonzero(classes == positive_label)

        if not multiclass and len(positive_indices) != 1:
            raise ValueError(
                "positive_label is not uniquely present in final model classes."
            )

        probabilities = np.asarray(
            model.predict_proba(model_input),
            dtype=float,
        )

        if probabilities.shape != (len(X_test), len(classes)):
            raise ValueError(
                "Probability matrix dimensions do not match test data "
                "and model classes."
            )

        if not np.isfinite(probabilities).all():
            raise ValueError(
                "Predicted probabilities contain non-finite values."
            )

        if (
            (probabilities < 0).any()
            or (probabilities > 1).any()
        ):
            raise ValueError(
                "Predicted probabilities must be between 0 and 1."
            )

        if not np.allclose(
            probabilities.sum(axis=1),
            1.0,
            atol=1e-6,
        ):
            raise ValueError(
                "Each probability row must sum to 1."
            )

        if multiclass:
            labels = plain_labels(classes)

            if configuration["definition"].name in LABEL_METRICS:
                return pd.Series(
                    np.asarray(labels, dtype=object)[
                        probabilities.argmax(axis=1)
                    ],
                    index=X_test.index,
                    name=getattr(spec, "prediction_column", None)
                    or "prediction",
                ).infer_objects()

            return pd.DataFrame(
                probabilities,
                index=X_test.index,
                columns=labels,
            )

        positive_probabilities = probabilities[
            :, int(positive_indices[0])
        ]

        if configuration["definition"].prediction_type == "class_label":
            negative_label = classes[1 - int(positive_indices[0])]
            labels = plain_labels([negative_label, classes[positive_indices[0]]])
            return pd.Series(
                np.asarray(labels, dtype=object)[
                    (positive_probabilities > 0.5).astype(int)
                ],
                index=X_test.index,
                name=getattr(spec, "prediction_column", None) or "prediction",
            ).infer_objects()

        prediction_column = (
            getattr(spec, "prediction_column", None)
            or "prediction_probability"
        )

        return pd.Series(
            positive_probabilities,
            index=X_test.index,
            name=prediction_column,
        )
