import unittest

import pandas as pd

from src.technical_evaluation.validators.feature_validator import (
    FeatureValidator,
)


class TestFeatureValidator(unittest.TestCase):

    def setUp(self):
        self.validator = FeatureValidator()

        self.df = pd.DataFrame({
            "claim_id": [1, 2, 3, 4],
            "age": [20, 30, 40, 50],
            "facility": ["A", "B", "A", "B"],
            "severity": [1, 2, 3, 2],
            "label": [0, 1, 0, 1],
        })

    def validate_default(self, **overrides):
        config = {
            "df": self.df,
            "feature_columns": ["age", "facility", "severity"],
            "id_column": "claim_id",
            "target_column": "label",
            "numerical_columns": ["age"],
            "categorical_columns": ["facility"],
            "ordinal_columns": ["severity"],
        }
        config.update(overrides)
        return self.validator.validate(**config)

    def test_valid_feature_declarations(self):
        result = self.validate_default()
        self.assertEqual(result.status, "PASS")

    def test_unresolved_feature_is_warning_not_failure(self):
        result = self.validate_default(
            numerical_columns=[],
            unresolved_columns=["age"],
        )

        self.assertEqual(result.status, "WARNING")
        self.assertEqual(result.checks["features_without_roles"], [])
        self.assertEqual(result.checks["unresolved_features"], ["age"])

    def test_unresolved_feature_cannot_also_have_declared_role(self):
        result = self.validate_default(
            unresolved_columns=["age"],
        )

        self.assertEqual(result.status, "FAIL")
        self.assertIn(
            "age",
            result.checks["unresolved_features_with_roles"],
        )

    def test_feature_without_role(self):
        result = self.validate_default(
            feature_columns=[
                "age", "facility", "severity", "unassigned"
            ]
        )
        self.assertEqual(result.status, "FAIL")
        self.assertIn(
            "unassigned",
            result.checks["features_without_roles"],
        )

    def test_missing_declared_feature(self):
        result = self.validate_default(
            feature_columns=["age", "facility", "missing"],
        )
        self.assertEqual(result.status, "FAIL")

    def test_id_in_feature_columns(self):
        result = self.validate_default(
            feature_columns=[
                "claim_id", "age", "facility", "severity"
            ],
            numerical_columns=["claim_id", "age"],
        )
        self.assertEqual(result.status, "FAIL")

    def test_target_in_feature_columns(self):
        result = self.validate_default(
            feature_columns=[
                "age", "facility", "severity", "label"
            ],
            numerical_columns=["age", "label"],
        )
        self.assertEqual(result.status, "FAIL")

    def test_conflicting_feature_roles(self):
        result = self.validate_default(
            numerical_columns=["age", "severity"],
            ordinal_columns=["severity"],
        )
        self.assertEqual(result.status, "FAIL")
        self.assertIn(
            "severity",
            result.checks["conflicting_feature_roles"],
        )

    def test_non_numeric_numerical_feature(self):
        df = self.df.copy()
        df["age"] = ["20", "30", "40", "50"]

        result = self.validate_default(df=df)
        self.assertEqual(result.status, "FAIL")

    def test_constant_feature_warning(self):
        df = self.df.copy()
        df["age"] = [20, 20, 20, 20]

        result = self.validate_default(df=df)
        self.assertEqual(result.status, "WARNING")
        self.assertIn("age", result.checks["constant_features"])


if __name__ == "__main__":
    unittest.main()
