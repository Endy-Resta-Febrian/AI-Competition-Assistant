from collections.abc import Mapping

import numpy as np
import pandas as pd

from src.competition.adapters.base import AdapterSelectionResult
from src.competition.workflow_contracts import (
    CompetitionTaskAdapter,
    PreparedCompetitionData,
)
from src.cleaning.preprocessing import RegressionPreprocessor
from src.training.regression_trainer import RegressionTrainer
from src.evaluation.model_comparison import ModelComparison
from src.evaluation.final_evaluation import RegressionFinalEvaluator
from src.evaluation.metric_registry import EvaluationMetricRegistry
from src.evaluation.metric_ranking import MetricRanker


class RegressionTaskAdapter(CompetitionTaskAdapter):
    """Universal adapter for supported regression competitions."""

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

        self.preprocessor = preprocessor or RegressionPreprocessor(
            random_state=random_state
        )
        self.trainer = trainer
        self.comparator = comparator
        self.final_evaluator = final_evaluator

        self.registry = registry or EvaluationMetricRegistry()
        self.ranker = ranker or MetricRanker(self.registry)

    @property
    def task_type(self):
        return "regression"

    def _validate_spec(self, spec):
        if getattr(spec, "task_type", None) != self.task_type:
            raise ValueError(
                "RegressionTaskAdapter only supports task_type='regression'."
            )

        metric_name = getattr(spec, "evaluation_metric", None)
        definition = self.registry.validate(
            metric_name,
            task_type=self.task_type,
        )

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

        return definition

    @staticmethod
    def _validate_prepared(prepared_data):
        if not isinstance(prepared_data, PreparedCompetitionData):
            raise TypeError(
                "prepared_data must be PreparedCompetitionData."
            )

        if prepared_data.task_type != "regression":
            raise ValueError(
                "Prepared data is not a regression dataset."
            )

        return prepared_data.preprocessing_result

    def prepare(self, train_dataframe, spec, mapping):
        self._validate_spec(spec)

        if not isinstance(train_dataframe, pd.DataFrame):
            raise TypeError("train_dataframe must be a pandas DataFrame.")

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

        metadata = getattr(spec, "metadata", {})
        if not isinstance(metadata, dict):
            raise TypeError("Competition metadata must be a dictionary.")

        target_missing_policy = metadata.get(
            "target_missing_policy", "drop"
        )

        preprocessing_result = self.preprocessor.prepare(
            model_dataframe,
            target=target_column,
            feature_roles=dict(feature_roles),
            target_missing_policy=target_missing_policy,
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
        self._validate_spec(spec)
        preprocessing_result = self._validate_prepared(prepared_data)

        trainer = self.trainer or RegressionTrainer(
            random_state=self.random_state
        )

        result = trainer.train(preprocessing_result)

        if not getattr(result, "models", None):
            raise RuntimeError(
                "Regression training produced no successful models."
            )

        return result

    def compare(self, training_result, prepared_data, spec):
        self._validate_spec(spec)
        preprocessing_result = self._validate_prepared(prepared_data)

        comparator = self.comparator or ModelComparison()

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
        definition = self._validate_spec(spec)
        self._validate_prepared(prepared_data)

        comparison_table = getattr(
            comparison_result,
            "comparison_table",
            None,
        )

        metadata = getattr(spec, "metadata", {})
        tie_breakers = metadata.get("metric_tie_breakers", [])

        if not isinstance(tie_breakers, list):
            raise TypeError(
                "metadata.metric_tie_breakers must be a list."
            )

        ranked = self.ranker.rank(
            comparison_table=comparison_table,
            metric_name=definition.name,
            task_type=self.task_type,
            tie_breakers=tie_breakers,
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
            selection_metric=definition.name,
            task_type=self.task_type,
            training_result=training_result,
            comparison_result=comparison_result,
        )

    def final_evaluate(
        self,
        selection_result,
        training_result,
        prepared_data,
        spec,
    ):
        self._validate_spec(spec)
        preprocessing_result = self._validate_prepared(prepared_data)

        if selection_result.training_result is not training_result:
            raise ValueError(
                "Selection and final evaluation training results differ."
            )

        evaluator = self.final_evaluator or RegressionFinalEvaluator(
            preprocessor=self.preprocessor
        )

        return evaluator.evaluate(
            selection_result,
            preprocessing_result,
        )

    def predict(
        self,
        final_evaluation_result,
        test_features,
        spec,
        mapping,
    ):
        self._validate_spec(spec)

        if not isinstance(test_features, pd.DataFrame):
            raise TypeError("test_features must be a pandas DataFrame.")

        if test_features.empty:
            raise ValueError("test_features must not be empty.")

        pipeline = getattr(
            final_evaluation_result, "pipeline", None
        )

        if pipeline is None or not callable(
            getattr(pipeline, "predict", None)
        ):
            raise ValueError(
                "Final evaluation result does not contain a prediction pipeline."
            )

        if not isinstance(mapping, Mapping):
            raise TypeError("mapping must be a mapping.")

        if mapping.get("valid") is not True:
            raise ValueError(
                "Dataset mapping is not valid. Inference is blocked."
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

        pipeline_columns = getattr(
            pipeline,
            "feature_names_in_",
            None,
        )

        if (
            pipeline_columns is not None
            and list(pipeline_columns) != selected_columns
        ):
            raise ValueError(
                "Test feature order does not match the fitted pipeline."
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

        predictions = np.asarray(
            pipeline.predict(X_test),
            dtype=float,
        )

        if predictions.ndim != 1:
            raise ValueError(
                "Regression predictions must be one-dimensional."
            )

        if len(predictions) != len(X_test):
            raise ValueError(
                "Prediction count does not match test row count."
            )

        if not np.isfinite(predictions).all():
            raise ValueError(
                "Regression predictions contain non-finite values."
            )

        prediction_column = (
            getattr(spec, "prediction_column", None) or "prediction"
        )

        return pd.Series(
            predictions,
            index=X_test.index,
            name=prediction_column,
        )
