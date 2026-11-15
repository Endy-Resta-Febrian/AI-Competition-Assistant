import unittest

from src.technical_evaluation.result import TechnicalEvaluationResult


class TestTechnicalEvaluationResult(unittest.TestCase):

    def test_all_pass(self):
        result = TechnicalEvaluationResult.from_checks(
            "Test Competition",
            {"dataset": {"status": "PASS", "issues": []}},
        )
        self.assertEqual(result.overall_status, "PASS")

    def test_object_check_is_normalized_and_preserved(self):
        class ObjectCheck:
            def to_dict(self):
                return {
                    "status": "WARNING",
                    "issues": [{
                        "level": "WARNING",
                        "message": "Object-based check.",
                    }],
                }

        result = TechnicalEvaluationResult.from_checks(
            "Test Competition",
            {"dataset": ObjectCheck()},
        )

        self.assertIsInstance(result.checks["dataset"], dict)
        self.assertEqual(
            result.checks["dataset"]["status"],
            "WARNING",
        )
        self.assertEqual(
            result.issues[0]["message"],
            "Object-based check.",
        )

    def test_mixed_object_and_dictionary_checks(self):
        class ObjectCheck:
            def to_dict(self):
                return {
                    "status": "PASS",
                    "issues": [],
                }

        result = TechnicalEvaluationResult.from_checks(
            "Test Competition",
            {
                "dataset": ObjectCheck(),
                "features": {
                    "status": "WARNING",
                    "issues": [],
                },
            },
        )

        self.assertTrue(
            all(
                isinstance(check, dict)
                for check in result.checks.values()
            )
        )
        self.assertEqual(result.overall_status, "WARNING")
        self.assertEqual(result.summary()["status_counts"]["PASS"], 1)
        self.assertEqual(result.summary()["status_counts"]["WARNING"], 1)

    def test_warning_priority(self):
        result = TechnicalEvaluationResult.from_checks(
            "Test Competition",
            {
                "dataset": {"status": "PASS", "issues": []},
                "features": {
                    "status": "WARNING",
                    "issues": [{"level": "WARNING", "message": "Review feature."}],
                },
            },
        )
        self.assertEqual(result.overall_status, "WARNING")

    def test_fail_priority(self):
        result = TechnicalEvaluationResult.from_checks(
            "Test Competition",
            {
                "dataset": {"status": "WARNING", "issues": []},
                "features": {
                    "status": "FAIL",
                    "issues": [{"level": "FAIL", "message": "Invalid feature."}],
                },
            },
        )
        self.assertEqual(result.overall_status, "FAIL")

    def test_not_checked_status(self):
        result = TechnicalEvaluationResult.from_checks(
            "Test Competition",
            {"constraints": {"status": "NOT_CHECKED", "issues": []}},
        )
        self.assertEqual(result.overall_status, "NOT_CHECKED")

    def test_issue_tracking(self):
        result = TechnicalEvaluationResult.from_checks(
            "Test Competition",
            {
                "dataset": {
                    "status": "WARNING",
                    "issues": [{"level": "WARNING", "message": "Missing values."}],
                }
            },
        )
        self.assertEqual(result.issues[0]["check"], "dataset")

    def test_summary(self):
        result = TechnicalEvaluationResult.from_checks(
            "Test Competition",
            {
                "dataset": {"status": "PASS", "issues": []},
                "features": {"status": "WARNING", "issues": []},
            },
        )
        summary = result.summary()
        self.assertEqual(summary["total_checks"], 2)
        self.assertEqual(summary["status_counts"]["PASS"], 1)
        self.assertEqual(summary["status_counts"]["WARNING"], 1)

    def test_empty_checks_return_not_checked(self):
        result = TechnicalEvaluationResult.from_checks(
            "Test Competition",
            {},
        )

        self.assertEqual(result.overall_status, "NOT_CHECKED")
        self.assertEqual(result.summary()["total_checks"], 0)


    def test_invalid_status_rejected(self):
        with self.assertRaises(ValueError):
            TechnicalEvaluationResult(
                competition_name="Test",
                overall_status="UNKNOWN",
            )


if __name__ == "__main__":
    unittest.main()
