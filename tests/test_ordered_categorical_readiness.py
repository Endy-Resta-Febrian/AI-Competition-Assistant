import unittest

import pandas as pd

from src.dataset.readiness_gate import UniversalDatasetReadinessGate


class TestOrderedCategoricalReadiness(unittest.TestCase):

    def test_ordered_categorical_feature_is_accepted(self):
        df = pd.DataFrame({
            "age": [20 + (i % 10) for i in range(30)],
            "rating": pd.Categorical(
                ["Low", "Medium", "High"] * 10,
                categories=["Low", "Medium", "High"],
                ordered=True,
            ),
            "target": ["yes", "no"] * 15,
        })

        result = UniversalDatasetReadinessGate().evaluate(
            dataframe=df,
            target_column="target",
            task_type="classification",
            declared_roles={
                "age": "numerical",
                "rating": "ordinal",
            },
        )

        self.assertEqual(result.status, "READY")
        self.assertTrue(result.ready)
        self.assertIn("rating", result.feature_roles["ordinal"])


if __name__ == "__main__":
    unittest.main()
