import unittest

import numpy as np
import pandas as pd

from src.dataset.readiness_guard import UniversalReadinessGuard


class TestUniversalReadinessGuard(unittest.TestCase):

    def setUp(self):
        self.X = pd.DataFrame({
            "age": [20, 21, 22, 23],
            "income": [100, 200, 300, 400],
        })
        self.y = np.array([1000.0, 1100.0, 1200.0, 1300.0])

        self.certificate = {
            "status": "READY",
            "ready": True,
            "task_type": "regression",
            "task_variant": None,
            "feature_columns": ["age", "income"],
        }

    def test_accepts_valid_ready_certificate(self):
        guard = UniversalReadinessGuard(self.certificate)
        result = guard.fit_transform(self.X, self.y)

        pd.testing.assert_frame_equal(result, self.X)

    def test_blocks_certificate_with_blocked_status(self):
        certificate = dict(self.certificate)
        certificate["status"] = "BLOCKED"
        certificate["ready"] = False

        guard = UniversalReadinessGuard(certificate)

        with self.assertRaisesRegex(ValueError, "Training diblokir"):
            guard.fit(self.X, self.y)

    def test_rejects_missing_certificate(self):
        guard = UniversalReadinessGuard(None)

        with self.assertRaises(TypeError):
            guard.fit(self.X, self.y)

    def test_rejects_feature_column_mismatch(self):
        X = self.X.rename(columns={"age": "age_unknown"})
        guard = UniversalReadinessGuard(self.certificate)

        with self.assertRaisesRegex(ValueError, "berbeda"):
            guard.fit(X, self.y)

    def test_rejects_missing_target(self):
        guard = UniversalReadinessGuard(self.certificate)

        with self.assertRaisesRegex(ValueError, "Target training wajib"):
            guard.fit(self.X)

    def test_rejects_missing_target_values(self):
        guard = UniversalReadinessGuard(self.certificate)
        y = np.array([1000.0, np.nan, 1200.0, 1300.0])

        with self.assertRaisesRegex(ValueError, "missing value"):
            guard.fit(self.X, y)

    def test_rejects_single_class_classification(self):
        certificate = dict(self.certificate)
        certificate.update({
            "task_type": "classification",
            "task_variant": "binary",
        })

        guard = UniversalReadinessGuard(certificate)

        with self.assertRaisesRegex(ValueError, "minimal dua"):
            guard.fit(self.X, np.array([1, 1, 1, 1]))

    def test_rejects_wrong_classification_variant(self):
        certificate = dict(self.certificate)
        certificate.update({
            "task_type": "classification",
            "task_variant": "multiclass",
        })

        guard = UniversalReadinessGuard(certificate)

        with self.assertRaisesRegex(ValueError, "Task variant"):
            guard.fit(self.X, np.array([0, 1, 0, 1]))

    def test_rejects_non_dataframe_input(self):
        guard = UniversalReadinessGuard(self.certificate)

        with self.assertRaises(TypeError):
            guard.fit(self.X.to_numpy(), self.y)

    def test_rejects_changed_columns_after_fit(self):
        guard = UniversalReadinessGuard(self.certificate)
        guard.fit(self.X, self.y)

        changed = self.X.rename(columns={"income": "revenue"})

        with self.assertRaisesRegex(ValueError, "berubah"):
            guard.transform(changed)


if __name__ == "__main__":
    unittest.main()
