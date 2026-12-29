"""Logic errors found by reviewing src/features and the agent tools."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from src.agent.data_tools import register_data_tools
from src.agent.tools import ToolDefinition, ToolRegistry
from src.dataset.schema_profiler import UniversalSchemaProfiler
from src.features.interaction import FeatureInteractionAnalyzer
from src.features.profiler import FeatureProfiler
from src.features.redundancy import FeatureRedundancyAnalyzer
from src.features.relationship import FeatureTargetRelationshipAnalyzer

ROWS = 300


class TestFeatures(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_one_rare_category_does_not_cancel_the_test(self):
        city = self.rng.choice(["a", "b"], ROWS).astype(object)
        price = (city == "a") * 5 + self.rng.normal(size=ROWS)
        city[0] = "rare"
        item = FeatureTargetRelationshipAnalyzer(
            pd.DataFrame({"city": city, "price": price}), "price", "regression",
            declared_roles={"city": "categorical"},
        ).analyze()["features"][0]
        self.assertEqual(item["status"], "ANALYZED")
        self.assertTrue(item["methods"]["anova"]["significant_after_fdr"])
        self.assertIn("1 groups with one observation", " ".join(item["warnings"]))

    def test_many_categories_do_not_look_related_by_chance(self):
        roles = {"code": "categorical", "x": "numerical"}
        flagged = 0
        for _ in range(20):
            codes = np.r_[np.arange(95), self.rng.integers(0, 95, 25)]
            table = pd.DataFrame({
                "code": codes.astype(str), "x": self.rng.normal(size=120),
            })
            flagged += FeatureRedundancyAnalyzer(
                table, declared_roles=roles
            ).analyze()["summary"]["high_association_pairs"]
        self.assertLessEqual(flagged, 1)
        table["x"] = codes // 10 + self.rng.normal(0, 0.1, 120)
        self.assertEqual(
            FeatureRedundancyAnalyzer(table, declared_roles=roles)
            .analyze()["summary"]["high_association_pairs"], 1,
        )

    def test_vif_survives_a_column_with_huge_values(self):
        a = self.rng.normal(size=ROWS)
        table = pd.DataFrame({
            "a": a, "b": a + self.rng.normal(0, 0.1, ROWS),
            "stamp": 1.7e18 + self.rng.normal(0, 1e16, ROWS),
        })
        result = FeatureRedundancyAnalyzer(
            table, declared_roles=dict.fromkeys(table.columns, "numerical")
        ).analyze()["vif"]["results"]
        high = {item["feature"] for item in result if item["high_vif"]}
        self.assertEqual(high, {"a", "b"})

    def test_an_exact_or_tiny_interaction_is_reported(self):
        a, b = self.rng.normal(size=(2, ROWS))
        noise = self.rng.normal(0, 0.1, ROWS)
        for name, target, expected in (
            ("exact", a * b, True), ("tiny", 1e-9 * (a * b + noise), True),
            ("tiny without interaction", 1e-9 * (a + b + noise), False),
        ):
            with self.subTest(name):
                pair = FeatureInteractionAnalyzer(
                    pd.DataFrame({"a": a, "b": b, "y": target}), "y",
                    "regression",
                    declared_roles={"a": "numerical", "b": "numerical"},
                ).analyze()["pairs"][0]
                self.assertEqual(pair["status"], "ANALYZED")
                self.assertEqual(pair["significant_after_fdr"], expected)

    def test_elapsed_time_is_in_days_for_every_datetime_unit(self):
        days = pd.Series(pd.date_range("2024-01-01", periods=10))
        for unit in ("s", "us", "ns"):
            values = FeatureRedundancyAnalyzer._datetime_values(
                days.astype(f"datetime64[{unit}]")
            )[0]
            self.assertEqual(values.max(), 9)

    def test_top_categories_of_an_ordinal_are_the_most_frequent(self):
        levels = [f"L{i}" for i in range(12)]
        values = pd.Categorical(["L11"] * 50 + levels, levels, ordered=True)
        statistics = FeatureProfiler(
            pd.DataFrame({"level": values})
        ).analyze()["features"][0]["statistics"]
        self.assertEqual(statistics["top_categories"][0]["value"], "L11")
        self.assertEqual(statistics["ordered_levels"], levels)

    def test_a_few_repeated_words_are_categories(self):
        table = pd.DataFrame({"Sex": ["male", "female"] * 100})
        role = UniversalSchemaProfiler(table).profile()["columns"][0]
        self.assertEqual(role["semantic_role"], "categorical")


class TestAgentTools(unittest.TestCase):
    def test_csv_tools_read_a_semicolon_file_and_ignore_null_options(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "data.csv"
            path.write_text("kota;harga\nA;1\nB;\n", encoding="utf-8")
            registry = register_data_tools(ToolRegistry([temp]))
            result = registry.execute(
                "csv_missing_report", {"path": str(path), "max_rows": None}
            )
        self.assertEqual(result["columns"], 2)
        self.assertEqual(result["top_columns_with_missing"][0]["column"], "harga")

    def test_number_limits_of_the_schema_are_enforced(self):
        registry = ToolRegistry()
        registry.register(ToolDefinition(
            name="top", description="Top.", handler=lambda count: count,
            parameters={"type": "object", "properties": {
                "count": {"type": "integer", "minimum": 1, "maximum": 5}}},
        ))
        self.assertEqual(registry.execute("top", {"count": 5}), 5)
        for count in (0, 6):
            with self.assertRaisesRegex(ValueError, "out of range"):
                registry.execute("top", {"count": count})


if __name__ == "__main__":
    unittest.main()
