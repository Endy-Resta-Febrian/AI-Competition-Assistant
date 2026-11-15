import unittest

import numpy as np
import pandas as pd

from src.cleaning.classification_preprocessing import ClassificationPreprocessor
from src.cleaning.preprocessing import RegressionPreprocessor


class TestOrderedCategoricalPreprocessing(unittest.TestCase):

    def setUp(self):
        n = 60

        self.feature_roles = {
            "numerical": ["age"],
            "categorical": [],
            "ordinal": ["rating"],
        }

        self.df = pd.DataFrame({
            "age": list(range(20, 20 + n)),
            "rating": pd.Categorical(
                ["Low", "Medium", "High"] * 20,
                categories=["Low", "Medium", "High"],
                ordered=True,
            ),
            "target_class": ["yes", "no"] * 30,
            "target_regression": [
                float(100 + i * 1.5) for i in range(n)
            ],
        })

    def _prepare_classification(self):
        df = self.df.drop(columns=["target_regression"])
        return ClassificationPreprocessor().prepare(
            df,
            target="target_class",
            feature_roles=self.feature_roles,
        )

    def _prepare_regression(self):
        df = self.df.drop(columns=["target_class"])
        return RegressionPreprocessor().prepare(
            df,
            target="target_regression",
            feature_roles=self.feature_roles,
        )

    def _get_rating_encoding(self, result, ratings):
        sample = pd.DataFrame({
            "age": list(range(35, 35 + len(ratings))),
            "rating": ratings,
        })

        transformed = result.preprocessor.transform(sample)

        if hasattr(transformed, "toarray"):
            transformed = transformed.toarray()
        else:
            transformed = np.asarray(transformed)

        feature_names = result.preprocessor.get_feature_names_out().tolist()

        rating_index = feature_names.index(
            "ordinal_categorical__rating"
        )

        return transformed[:, rating_index]

    def test_classification_preserves_declared_ordinal_order(self):
        result = self._prepare_classification()

        encoded = self._get_rating_encoding(
            result,
            ["Low", "Medium", "High"],
        )

        np.testing.assert_array_equal(encoded, [0.0, 1.0, 2.0])

    def test_regression_preserves_declared_ordinal_order(self):
        result = self._prepare_regression()

        encoded = self._get_rating_encoding(
            result,
            ["Low", "Medium", "High"],
        )

        np.testing.assert_array_equal(encoded, [0.0, 1.0, 2.0])

    def test_classification_unknown_ordinal_category_uses_minus_one(self):
        result = self._prepare_classification()

        encoded = self._get_rating_encoding(
            result,
            ["Very High"],
        )

        self.assertEqual(float(encoded[0]), -1.0)

    def test_regression_unknown_ordinal_category_uses_minus_one(self):
        result = self._prepare_regression()

        encoded = self._get_rating_encoding(
            result,
            ["Very High"],
        )

        self.assertEqual(float(encoded[0]), -1.0)


if __name__ == "__main__":
    unittest.main()
