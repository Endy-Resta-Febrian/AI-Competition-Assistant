import unittest

from src.technical_evaluation.validators.constraint_validator import (
    ConstraintValidator,
)


class TestConstraintValidator(unittest.TestCase):

    def setUp(self):
        self.validator = ConstraintValidator()

    def test_all_constraints_pass(self):
        constraints = {
            "max_audit_fraction": 0.05,
            "test_labels_used": False,
            "cloud_allowed": False,
            "require_reproducibility": True,
            "max_training_rows": 200000,
            "max_model_size_mb": 500,
            "max_training_time_seconds": 3600,
        }

        evidence = {
            "audit_fraction": 0.05,
            "test_labels_used": False,
            "cloud_used": False,
            "random_seed": 42,
            "experiment_recorded": True,
            "training_rows": 150000,
            "model_size_mb": 100,
            "training_time_seconds": 1200,
        }

        result = self.validator.validate(constraints, evidence)
        self.assertEqual(result.status, "PASS")

    def test_audit_fraction_exceeded(self):
        result = self.validator.validate(
            {"max_audit_fraction": 0.05},
            {"audit_fraction": 0.10},
        )
        self.assertEqual(result.status, "FAIL")

    def test_test_labels_used(self):
        result = self.validator.validate(
            {"test_labels_used": False},
            {"test_labels_used": True},
        )
        self.assertEqual(result.status, "FAIL")

    def test_cloud_prohibited(self):
        result = self.validator.validate(
            {"cloud_allowed": False},
            {"cloud_used": True},
        )
        self.assertEqual(result.status, "FAIL")

    def test_missing_evidence(self):
        result = self.validator.validate(
            {"max_training_rows": 100000},
            {},
        )
        self.assertEqual(result.status, "NOT_CHECKED")

    def test_reproducibility_missing_record(self):
        result = self.validator.validate(
            {"require_reproducibility": True},
            {
                "random_seed": 42,
                "experiment_recorded": False,
            },
        )
        self.assertEqual(result.status, "FAIL")

    def test_unknown_constraint(self):
        result = self.validator.validate(
            {"maximum_gpu_memory": 8},
            {},
        )
        self.assertEqual(result.status, "NOT_CHECKED")

    def test_invalid_constraint_configuration(self):
        result = self.validator.validate(
            {"max_audit_fraction": 1.5},
            {"audit_fraction": 0.05},
        )
        self.assertEqual(result.status, "FAIL")


if __name__ == "__main__":
    unittest.main()
