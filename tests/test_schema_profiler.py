import unittest

import pandas as pd

from src.dataset.schema_profiler import UniversalSchemaProfiler


class TestUniversalSchemaProfiler(unittest.TestCase):

    def test_detects_physical_and_semantic_types(self):
        df = pd.DataFrame({
            "age": [20, 30, 40],
            "active": [True, False, True],
            "city": ["Aceh", "Medan", "Aceh"],
            "description": [
                "A long description of the first record.",
                "A long description of the second record.",
                "A long description of the third record.",
            ],
            "created_at": pd.to_datetime([
                "2025-01-01", "2025-01-02", "2025-01-03"
            ]),
        })

        result = UniversalSchemaProfiler(df).profile()
        columns = {item["column"]: item for item in result["columns"]}

        self.assertEqual(columns["age"]["semantic_role"], "numerical")
        self.assertEqual(columns["active"]["semantic_role"], "categorical")
        self.assertEqual(columns["city"]["semantic_role"], "categorical")
        self.assertEqual(columns["description"]["semantic_role"], "text")
        self.assertEqual(columns["created_at"]["semantic_role"], "datetime")

    def test_detects_identifier_by_name(self):
        df = pd.DataFrame({
            "claim_id": range(100),
            "value": range(100, 200),
        })

        result = UniversalSchemaProfiler(df).profile()
        columns = {item["column"]: item for item in result["columns"]}

        self.assertEqual(
            columns["claim_id"]["semantic_role"],
            "identifier",
        )
    def test_high_cardinality_column_is_not_forced_into_identifier(self):
        df = pd.DataFrame({
            "opaque_code": range(100),
        })

        result = UniversalSchemaProfiler(df).profile()
        column = result["columns"][0]

        self.assertEqual(column["semantic_role"], "unknown")
        self.assertTrue(column["warnings"])
    def test_explicit_target_overrides_inference(self):
        df = pd.DataFrame({"value": [10, 20, 30]})

        result = UniversalSchemaProfiler(df).profile(
            target_column="value"
        )

        self.assertEqual(
            result["columns"][0]["semantic_role"], "target"
        )
        self.assertEqual(result["columns"][0]["confidence"], 1.0)

    def test_explicit_role_overrides_inference(self):
        df = pd.DataFrame({"rating": [1, 2, 3]})

        result = UniversalSchemaProfiler(df).profile(
            declared_roles={"rating": "ordinal"}
        )

        self.assertEqual(
            result["columns"][0]["semantic_role"], "ordinal"
        )

    def test_missing_and_unique_statistics(self):
        df = pd.DataFrame({
            "category": ["A", None, "A", "B"],
        })

        column = UniversalSchemaProfiler(df).profile()["columns"][0]

        self.assertEqual(column["missing_count"], 1)
        self.assertEqual(column["unique_count"], 2)
        self.assertAlmostEqual(column["missing_ratio"], 0.25)
        self.assertAlmostEqual(column["unique_ratio"], 2 / 3)

    def test_empty_column_is_unknown(self):
        df = pd.DataFrame({"empty": [None, None, None]})

        column = UniversalSchemaProfiler(df).profile()["columns"][0]

        self.assertEqual(column["semantic_role"], "unknown")
        self.assertEqual(column["confidence"], 0.0)

    def test_rejects_missing_target(self):
        df = pd.DataFrame({"value": [1, 2]})

        with self.assertRaises(ValueError):
            UniversalSchemaProfiler(df).profile(target_column="missing")

    def test_rejects_invalid_declared_role(self):
        df = pd.DataFrame({"value": [1, 2]})

        with self.assertRaises(ValueError):
            UniversalSchemaProfiler(df).profile(
                declared_roles={"value": "magic"}
            )

    def test_rejects_duplicate_dataframe_columns(self):
        df = pd.DataFrame([[1, 2]], columns=["value", "value"])

        with self.assertRaises(ValueError):
            UniversalSchemaProfiler(df)

    def test_does_not_mutate_original_dataframe(self):
        df = pd.DataFrame({
            "claim_id": [1, 2, 3],
            "value": [10, None, 30],
        })
        original = df.copy(deep=True)

        UniversalSchemaProfiler(df).profile()

        pd.testing.assert_frame_equal(df, original)

    def test_schema_shape(self):
        df = pd.DataFrame({
            "age": [20, 30],
            "city": ["A", "B"],
        })

        result = UniversalSchemaProfiler(df).profile()

        self.assertEqual(result["schema_version"], "1.0")
        self.assertEqual(result["shape"], {"rows": 2, "columns": 2})
        self.assertEqual(len(result["columns"]), 2)


    def test_string_date_values_are_detected_as_datetime(self):
        df = pd.DataFrame({
            "service_date": [
                "2025-01-01",
                "2025-01-02",
                "2025-01-03",
            ]
        })

        column = UniversalSchemaProfiler(df).profile()["columns"][0]

        self.assertEqual(column["semantic_role"], "datetime")

    def test_high_cardinality_string_categories_are_not_automatically_text(self):
        df = pd.DataFrame({
            "district": [f"District {i}" for i in range(25)]
        })

        column = UniversalSchemaProfiler(df).profile()["columns"][0]

        self.assertEqual(column["semantic_role"], "categorical")

    def test_short_free_text_is_not_assumed_to_be_categorical(self):
        df = pd.DataFrame({
            "comment": [
                "Good service",
                "Needs review",
                "Check again",
            ]
        })

        column = UniversalSchemaProfiler(df).profile()["columns"][0]

        self.assertIn(
            column["semantic_role"],
            {"unknown", "text"},
        )

    def test_high_cardinality_numeric_column_has_warning(self):
        df = pd.DataFrame({
            "claim_amount": range(100),
            "measurement": range(100),
        })

        result = UniversalSchemaProfiler(df).profile()
        columns = {
            item["column"]: item
            for item in result["columns"]
        }

        for name in ("claim_amount", "measurement"):
            with self.subTest(column=name):
                self.assertEqual(
                    columns[name]["semantic_role"],
                    "numerical",
                )
                self.assertTrue(any(
                    "Cardinality numerik tinggi" in warning
                    for warning in columns[name]["warnings"]
                ))
    def test_unordered_categorical_dtype_is_categorical(self):
        df = pd.DataFrame({
            "city": pd.Series(
                pd.Categorical(["Aceh", "Medan", "Aceh"])
            )
        })

        column = UniversalSchemaProfiler(df).profile()["columns"][0]

        self.assertEqual(column["physical_type"], "categorical")
        self.assertEqual(column["semantic_role"], "categorical")

    def test_ordered_categorical_dtype_is_ordinal(self):
        df = pd.DataFrame({
            "rating": pd.Series(
                pd.Categorical(
                    ["Low", "Medium", "High"],
                    categories=["Low", "Medium", "High"],
                    ordered=True,
                )
            )
        })

        column = UniversalSchemaProfiler(df).profile()["columns"][0]

        self.assertEqual(column["physical_type"], "categorical")
        self.assertEqual(column["semantic_role"], "ordinal")


    def test_high_cardinality_description_is_detected_as_text(self):
        df = pd.DataFrame({
            "description": [
                (
                    f"Customer reported service issue number {i} "
                    "and requested a review of the submitted record."
                )
                for i in range(30)
            ]
        })

        column = UniversalSchemaProfiler(df).profile()["columns"][0]

        self.assertEqual(column["semantic_role"], "text")

    def test_mixed_object_values_are_not_mislabeled_as_string(self):
        df = pd.DataFrame({
            "mixed_value": pd.Series(
                ["Alpha", 100, "Beta", 200],
                dtype=object,
            )
        })

        column = UniversalSchemaProfiler(df).profile()["columns"][0]

        self.assertEqual(column["physical_type"], "mixed")
        self.assertEqual(column["semantic_role"], "unknown")

    def test_rejects_non_dictionary_declared_roles_even_when_empty(self):
        df = pd.DataFrame({"value": [1, 2, 3]})

        with self.assertRaises(TypeError):
            UniversalSchemaProfiler(df).profile(declared_roles=[])


    def test_mixed_values_with_missing_data_remain_mixed(self):
        df = pd.DataFrame({
            "mixed_value": pd.Series(
                ["Alpha", None, 100, 200],
                dtype=object,
            )
        })

        column = UniversalSchemaProfiler(df).profile()["columns"][0]

        self.assertEqual(column["physical_type"], "mixed")
        self.assertEqual(column["semantic_role"], "unknown")
        self.assertEqual(column["missing_count"], 1)

    def test_numeric_dtype_variations_are_detected_consistently(self):
        df = pd.DataFrame({
            "nullable_integer": pd.Series(
                [1, 2, None],
                dtype="Int64",
            ),
            "float32_value": pd.Series(
                [1.5, 2.5, 3.5],
                dtype="float32",
            ),
            "object_numeric": pd.Series(
                [1, 2.5, None],
                dtype=object,
            ),
        })

        result = UniversalSchemaProfiler(df).profile()
        columns = {
            item["column"]: item
            for item in result["columns"]
        }

        for name in (
            "nullable_integer",
            "float32_value",
            "object_numeric",
        ):
            with self.subTest(column=name):
                self.assertEqual(
                    columns[name]["physical_type"], "numeric"
                )
                self.assertEqual(
                    columns[name]["semantic_role"], "numerical"
                )


if __name__ == "__main__":
    unittest.main()
