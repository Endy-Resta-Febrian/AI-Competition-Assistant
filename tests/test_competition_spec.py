import unittest

from src.competition.spec import (
    CompetitionIssue,
    CompetitionSpec,
    DatasetMapping,
)


class TestCompetitionSpec(unittest.TestCase):

    def test_default_spec_is_valid(self):
        self.assertEqual(
            CompetitionSpec(name="Example Competition").validate(), []
        )

    def test_empty_name_is_invalid(self):
        spec = CompetitionSpec(name=" ")
        self.assertIn("Competition name cannot be empty.", spec.validate())

    def test_invalid_metric_direction_is_rejected(self):
        spec = CompetitionSpec(name="Example", metric_direction="sideways")
        self.assertTrue(any("Metric direction" in e for e in spec.validate()))

    def test_dataset_defaults_are_independent(self):
        first = CompetitionSpec(name="First")
        second = CompetitionSpec(name="Second")
        first.dataset.feature_columns.append("age")
        self.assertEqual(second.dataset.feature_columns, [])

    def test_id_and_target_cannot_be_identical(self):
        dataset = DatasetMapping(
            id_column="claim_id", target_column="claim_id"
        )
        self.assertTrue(any("cannot be identical" in e
                            for e in dataset.validate()))

    def test_issue_validation(self):
        issue = CompetitionIssue(
            category="data_dictionary_conflict",
            message="Document and observed data disagree.",
            severity="warning",
            resolution_required=True,
        )
        self.assertEqual(issue.validate(), [])

    def test_invalid_issue_severity(self):
        issue = CompetitionIssue(
            category="metric", message="Unclear metric.", severity="critical"
        )
        self.assertTrue(any("severity" in e for e in issue.validate()))

    def test_to_dict_preserves_nested_data(self):
        spec = CompetitionSpec(
            name="Claim audit",
            evaluation_metric="NormalizedRecall@5%",
            metric_direction="maximize",
            audit_fraction=0.05,
            prediction_column="fraud_probability",
            dataset=DatasetMapping(
                train_path="train.csv", target_column="label"
            ),
            issues=[CompetitionIssue(
                category="data_dictionary_conflict",
                message="Label description differs from observed data.",
            )],
        )
        result = spec.to_dict()
        self.assertEqual(result["name"], "Claim audit")
        self.assertEqual(result["dataset"]["target_column"], "label")
        self.assertEqual(result["issues"][0]["category"],
                         "data_dictionary_conflict")
        self.assertEqual(result["audit_fraction"], 0.05)

    def test_from_dict_reconstructs_nested_objects(self):
        original = CompetitionSpec(
            name="Claim audit",
            dataset=DatasetMapping(
                train_path="train.csv", target_column="label"
            ),
            issues=[CompetitionIssue(
                category="metric", message="Official metric confirmed."
            )],
        )
        restored = CompetitionSpec.from_dict(original.to_dict())
        self.assertIsInstance(restored.dataset, DatasetMapping)
        self.assertIsInstance(restored.issues[0], CompetitionIssue)
        self.assertEqual(restored.to_dict(), original.to_dict())

    def test_from_dict_rejects_non_dictionary(self):
        with self.assertRaises(TypeError):
            CompetitionSpec.from_dict("invalid")

    def test_issue_rejects_non_string_fields(self):
        issue = CompetitionIssue(category=None, message=123)
        errors = issue.validate()
        self.assertTrue(any("category" in e for e in errors))
        self.assertTrue(any("message" in e for e in errors))

    def test_dataset_rejects_invalid_paths_and_columns(self):
        dataset = DatasetMapping(
            train_path=123,
            id_column=[],
            feature_columns=["age", ""],
        )
        errors = dataset.validate()
        self.assertTrue(any("train_path" in e for e in errors))
        self.assertTrue(any("id_column" in e for e in errors))
        self.assertTrue(any("feature_columns" in e for e in errors))

    def test_categorical_and_numerical_columns_must_be_features(self):
        dataset = DatasetMapping(
            feature_columns=["age"],
            categorical_columns=["region"],
            numerical_columns=["age"],
        )
        self.assertTrue(any("belong to feature_columns" in e
                            for e in dataset.validate()))

    def test_categorical_and_numerical_columns_cannot_overlap(self):
        dataset = DatasetMapping(
            feature_columns=["age"],
            categorical_columns=["age"],
            numerical_columns=["age"],
        )
        self.assertTrue(any("both categorical and numerical" in e
                            for e in dataset.validate()))

    def test_excluded_columns_cannot_be_features(self):
        dataset = DatasetMapping(
            feature_columns=["age"],
            excluded_columns=["age"],
        )
        self.assertTrue(any("Excluded columns" in e
                            for e in dataset.validate()))

    def test_root_and_dataset_target_must_agree(self):
        spec = CompetitionSpec(
            name="Example",
            target_column="label",
            dataset=DatasetMapping(target_column="fraud"),
        )
        self.assertTrue(any("target_column conflicts" in e
                            for e in spec.validate()))

    def test_audit_fraction_must_be_between_zero_and_one(self):
        for value in (0, -0.1, 1.1, float("inf"), True):
            with self.subTest(value=value):
                spec = CompetitionSpec(
                    name="Example", audit_fraction=value
                )
                self.assertTrue(any("audit_fraction" in e
                                    for e in spec.validate()))

    def test_audit_evaluation_configuration_is_valid(self):
        spec = CompetitionSpec(
            name="Claim audit",
            target_column="label",
            id_column="claim_id",
            evaluation_metric="NormalizedRecall@5%",
            metric_direction="maximize",
            audit_fraction=0.05,
            prediction_column="fraud_probability",
            dataset=DatasetMapping(
                target_column="label",
                id_column="claim_id",
                feature_columns=["umur", "los"],
                numerical_columns=["umur", "los"],
            ),
        )
        self.assertEqual(spec.validate(), [])

    def test_from_dict_rejects_invalid_nested_issue(self):
        with self.assertRaises(TypeError):
            CompetitionSpec.from_dict({
                "name": "Example",
                "issues": "not-a-list",
            })

    def test_constraints_must_be_non_empty_strings(self):
        spec = CompetitionSpec(
            name="Example", constraints=["valid", ""]
        )
        self.assertTrue(any("constraints" in e for e in spec.validate()))


if __name__ == "__main__":
    unittest.main()
