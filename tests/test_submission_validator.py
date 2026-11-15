import unittest

import pandas as pd

from src.technical_evaluation.validators.submission_validator import (
    SubmissionValidator,
)


class TestSubmissionValidator(unittest.TestCase):

    def setUp(self):
        self.validator = SubmissionValidator()

        self.sample = pd.DataFrame({
            "claim_id": [101, 102, 103],
            "fraud_probability": [0.0, 0.0, 0.0],
        })

        self.submission = pd.DataFrame({
            "claim_id": [101, 102, 103],
            "fraud_probability": [0.2, 0.7, 0.4],
        })

        self.test = pd.DataFrame({
            "claim_id": [101, 102, 103],
            "age": [30, 40, 50],
        })

    def validate(self, submission=None, **kwargs):
        return self.validator.validate(
            submission if submission is not None else self.submission,
            self.sample,
            test_df=self.test,
            id_column="claim_id",
            prediction_columns=["fraud_probability"],
            prediction_bounds={"fraud_probability": (0.0, 1.0)},
            **kwargs,
        )

    def test_valid_submission(self):
        result = self.validate()
        self.assertEqual(result.status, "PASS")

    def test_missing_column(self):
        submission = self.submission.drop(
            columns=["fraud_probability"]
        )
        result = self.validate(submission)
        self.assertEqual(result.status, "FAIL")

    def test_extra_column(self):
        submission = self.submission.copy()
        submission["extra"] = 1

        result = self.validate(submission)
        self.assertEqual(result.status, "FAIL")

    def test_duplicate_ids(self):
        submission = self.submission.copy()
        submission.loc[1, "claim_id"] = 101

        result = self.validate(submission)
        self.assertEqual(result.status, "FAIL")

    def test_wrong_id_order(self):
        submission = self.submission.iloc[::-1].reset_index(drop=True)

        result = self.validate(submission)
        self.assertEqual(result.status, "FAIL")

    def test_missing_prediction_values(self):
        submission = self.submission.copy()
        submission.loc[0, "fraud_probability"] = None

        result = self.validate(submission)
        self.assertEqual(result.status, "FAIL")

    def test_prediction_outside_bounds(self):
        submission = self.submission.copy()
        submission.loc[0, "fraud_probability"] = 1.5

        result = self.validate(submission)
        self.assertEqual(result.status, "FAIL")

    def test_wrong_row_count(self):
        submission = self.submission.iloc[:2].copy()

        result = self.validate(submission)
        self.assertEqual(result.status, "FAIL")


if __name__ == "__main__":
    unittest.main()
