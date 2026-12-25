import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.competition.spec import CompetitionSpec, DatasetMapping
from src.competition.dataset_mapper import DatasetMapper


class TestDatasetMapper(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.base = Path(self.temp_dir.name)

        self.train_path = self.base / "train.csv"
        self.test_path = self.base / "test.csv"
        self.submission_path = self.base / "sample_submission.csv"

        pd.DataFrame({
            "claim_id": ["A", "B", "C", "D"],
            "kdkc": [10, 10, 20, 20],
            "typeppk": ["A", "B", "A", "B"],
            "umur": [20, 30, 40, 50],
            "los": [0, 1, 2, 3],
            "severitylevel": [0, 1, 2, 3],
            "dx2_a00_b99": [0, 1, 0, 1],
            "constant_feature": [1, 1, 1, 1],
            "label": [0, 1, 0, 1],
        }).to_csv(self.train_path, index=False)

        pd.DataFrame({
            "claim_id": ["E", "F"],
            "kdkc": [10, 20],
            "typeppk": ["A", "B"],
            "umur": [25, 35],
            "los": [1, 2],
            "severitylevel": [1, 2],
            "dx2_a00_b99": [1, 0],
            "constant_feature": [1, 1],
        }).to_csv(self.test_path, index=False)

        pd.DataFrame({
            "claim_id": ["E", "F"],
            "fraud_probability": [0.5, 0.5],
        }).to_csv(self.submission_path, index=False)

        self.spec = CompetitionSpec(
            name="Test Competition",
            task_type="classification",
            target_column="label",
            id_column="claim_id",
            evaluation_metric="NormalizedRecall@5%",
            metric_direction="maximize",
            audit_fraction=0.05,
            prediction_column="fraud_probability",
            dataset=DatasetMapping(
                train_path=str(self.train_path),
                test_path=str(self.test_path),
                sample_submission_path=str(self.submission_path),
                id_column="claim_id",
                target_column="label",
            ),
            metadata={
                "feature_roles": {
                    "categorical": ["kdkc", "typeppk"],
                    "ordinal": ["severitylevel"],
                }
            },
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_valid_dataset_mapping(self):
        result = DatasetMapper(self.spec).map()
        self.assertTrue(result["valid"])

    def test_identifies_id_and_target(self):
        result = DatasetMapper(self.spec).map()
        self.assertEqual(result["id_column"], "claim_id")
        self.assertEqual(result["target_column"], "label")

    def test_uses_semantic_feature_roles(self):
        result = DatasetMapper(self.spec).map()
        roles = result["feature_roles"]

        self.assertIn("kdkc", roles["categorical"])
        self.assertIn("typeppk", roles["categorical"])
        self.assertIn("severitylevel", roles["ordinal"])
        self.assertIn("umur", roles["numerical"])

    def test_excludes_id_and_target_from_features(self):
        result = DatasetMapper(self.spec).map()
        features = result["feature_roles"]

        all_features = (
            features["categorical"]
            + features["ordinal"]
            + features["numerical"]
        )

        self.assertNotIn("claim_id", all_features)
        self.assertNotIn("label", all_features)

    def test_detects_constant_features(self):
        result = DatasetMapper(self.spec).map()
        self.assertIn(
            "constant_feature",
            result["constant_features"],
        )

    def test_detects_submission_id_order(self):
        result = DatasetMapper(self.spec).map()
        self.assertTrue(result["submission"]["id_order_matches"])

    def test_detects_submission_id_mismatch(self):
        pd.DataFrame({
            "claim_id": ["F", "E"],
            "fraud_probability": [0.5, 0.5],
        }).to_csv(self.submission_path, index=False)

        result = DatasetMapper(self.spec).map()
        self.assertFalse(result["submission"]["id_order_matches"])

    def test_detects_missing_test_feature(self):
        test = pd.read_csv(self.test_path)
        test.drop(columns=["umur"]).to_csv(
            self.test_path, index=False
        )

        result = DatasetMapper(self.spec).map()
        self.assertFalse(result["valid"])

    def test_excluded_columns_may_stay_in_test(self):
        self.spec.dataset.excluded_columns = ["constant_feature"]

        result = DatasetMapper(self.spec).map()

        self.assertTrue(result["valid"], result["errors"])
        self.assertNotIn("constant_feature", result["feature_columns"])

    def test_still_rejects_unexpected_test_columns(self):
        test = pd.read_csv(self.test_path)
        test["surprise"] = 1
        test.to_csv(self.test_path, index=False)

        result = DatasetMapper(self.spec).map()

        self.assertFalse(result["valid"])
        self.assertIn("surprise", " ".join(result["errors"]))

    def test_detects_duplicate_train_ids(self):
        train = pd.read_csv(self.train_path)
        train.loc[1, "claim_id"] = "A"
        train.to_csv(self.train_path, index=False)

        result = DatasetMapper(self.spec).map()
        self.assertFalse(result["checks"]["train_id_unique"])

    def test_does_not_modify_original_datasets(self):
        before = self.train_path.read_bytes()
        DatasetMapper(self.spec).map()
        after = self.train_path.read_bytes()

        self.assertEqual(before, after)


    def test_los_is_numerical(self):
        result = DatasetMapper(self.spec).map()
        self.assertIn("los", result["feature_roles"]["numerical"])
        self.assertNotIn("los", result["feature_roles"]["categorical"])

    def test_explicit_role_override_replaces_defaults(self):
        self.spec.metadata["feature_roles"] = {
            "categorical": ["typeppk", "severitylevel"],
            "ordinal": [],
            "numerical": ["kdkc"],
        }

        result = DatasetMapper(self.spec).map()
        roles = result["feature_roles"]

        self.assertIn("kdkc", roles["numerical"])
        self.assertNotIn("kdkc", roles["categorical"])
        self.assertIn("severitylevel", roles["categorical"])
        self.assertNotIn("severitylevel", roles["ordinal"])

    def test_rejects_conflicting_explicit_roles(self):
        self.spec.metadata["feature_roles"]["numerical"] = ["kdkc"]

        train = pd.read_csv(self.train_path)
        mapper = DatasetMapper(self.spec)

        with self.assertRaisesRegex(ValueError, "overlap"):
            mapper._resolve_roles(
                train,
                ["kdkc", "typeppk", "umur", "los", "severitylevel"],
            )



    def test_uses_dataset_mapping_feature_roles(self):
        self.spec.dataset.categorical_columns = ["dx2_a00_b99"]
        self.spec.dataset.numerical_columns = ["los"]

        result = DatasetMapper(self.spec).map()
        roles = result["feature_roles"]

        self.assertIn("dx2_a00_b99", roles["categorical"])
        self.assertNotIn("dx2_a00_b99", roles["numerical"])
        self.assertIn("los", roles["numerical"])
        self.assertNotIn("los", roles["categorical"])

    def test_rejects_id_and_target_in_declared_features(self):
        self.spec.dataset.feature_columns = [
            "claim_id",
            "kdkc",
            "label",
        ]

        with self.assertRaisesRegex(ValueError, "cannot be declared as features"):
            DatasetMapper(self.spec).map()

    def test_rejects_root_id_in_declared_features(self):
        self.spec.dataset.id_column = None
        self.spec.dataset.feature_columns = ["claim_id", "kdkc"]

        errors = self.spec.validate()

        self.assertTrue(
            any("claim_id" in error and "features" in error for error in errors),
            errors,
        )

    def test_rejects_root_target_in_declared_features(self):
        self.spec.dataset.target_column = None
        self.spec.dataset.feature_columns = ["kdkc", "label"]

        errors = self.spec.validate()

        self.assertTrue(
            any("label" in error and "features" in error for error in errors),
            errors,
        )

    def test_rejects_conflict_between_mapping_and_metadata_roles(self):
        self.spec.dataset.numerical_columns = ["kdkc"]

        train = pd.read_csv(self.train_path)
        mapper = DatasetMapper(self.spec)

        with self.assertRaisesRegex(ValueError, "overlap"):
            mapper._resolve_roles(
                train,
                [
                    "kdkc",
                    "typeppk",
                    "umur",
                    "los",
                    "severitylevel",
                    "dx2_a00_b99",
                    "constant_feature",
                ],
            )


if __name__ == "__main__":
    unittest.main()
