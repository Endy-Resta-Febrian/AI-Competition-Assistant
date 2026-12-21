import tempfile
import unittest
from pathlib import Path

from src.agent import data_tools
from src.agent.data_tools import DATA_TOOL_NAMES, register_data_tools
from src.agent.tools import ToolRegistry, create_default_tool_registry


def write_csv(path, rows):
    lines = ["grp,val,cat,note"]
    for i in range(rows):
        grp = "a" if i % 2 == 0 else "b"
        val = "" if i % 10 == 0 else str(i)
        lines.append(f"{grp},{val},{'x' if i % 3 else 'y'},{'' if i % 4 == 0 else 'n'}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


class TestDataTools(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.base = Path(self._tmp.name)
        self.csv = self.base / "d.csv"
        write_csv(self.csv, 100)
        self.registry = register_data_tools(ToolRegistry(allowed_roots=[self.base]))

    def tearDown(self):
        self._tmp.cleanup()

    def run_tool(self, name, **arguments):
        return self.registry.execute(name, arguments)

    def test_registers_three_read_only_tools(self):
        self.assertEqual(self.registry.names, DATA_TOOL_NAMES)
        for item in self.registry.describe():
            self.assertTrue(item["read_only"])
            self.assertFalse(item["requires_confirmation"])

    def test_default_registry_and_multimodal_order_are_untouched(self):
        default = create_default_tool_registry(allowed_roots=[self.base])
        self.assertEqual(len(default.names), 3)
        extended = create_default_tool_registry(allowed_roots=[self.base], include_multimodal=True)
        register_data_tools(extended)
        self.assertEqual(extended.names[-3:], DATA_TOOL_NAMES)

    def test_registering_twice_does_not_raise(self):
        register_data_tools(self.registry)
        self.assertEqual(self.registry.names, DATA_TOOL_NAMES)

    def test_app_registry_wrapper_adds_the_tools(self):
        from src.orchestrator import app

        registry = app.create_default_tool_registry(allowed_roots=[self.base])
        self.assertEqual(registry.names[-3:], DATA_TOOL_NAMES)
        self.assertEqual(len(registry.names), 6)

    def test_app_wrapper_leaves_foreign_registries_alone(self):
        from src.orchestrator import app

        class Fake:
            pass

        with unittest_patch(app, "_base_create_default_tool_registry", lambda *a, **k: Fake()):
            self.assertIsInstance(app.create_default_tool_registry(), Fake)

    def test_wrapper_survives_a_broken_data_tools_module(self):
        import io
        from contextlib import redirect_stdout

        from src.orchestrator import app

        def boom(registry):
            raise RuntimeError("kaput")

        out = io.StringIO()
        with unittest_patch(data_tools, "register_data_tools", boom), redirect_stdout(out):
            registry = app.create_default_tool_registry(allowed_roots=[self.base])
        self.assertEqual(len(registry.names), 3)
        self.assertIn("Tool data CSV tidak dimuat: kaput", out.getvalue())

    def test_missing_report(self):
        result = self.run_tool("csv_missing_report", path=str(self.csv))
        by_column = {item["column"]: item for item in result["top_columns_with_missing"]}
        self.assertEqual(result["rows_read"], 100)
        self.assertFalse(result["file_truncated_at_max_rows"])
        self.assertEqual(by_column["val"]["missing"], 10)
        self.assertEqual(by_column["note"]["missing"], 25)
        self.assertEqual(result["top_columns_with_missing"][0]["column"], "note")  # most missing first
        self.assertNotIn("cat", by_column)

    def test_truncation_is_reported(self):
        result = self.run_tool("csv_missing_report", path=str(self.csv), max_rows=40)
        self.assertEqual(result["rows_read"], 40)
        self.assertTrue(result["file_truncated_at_max_rows"])
        exact = self.run_tool("csv_missing_report", path=str(self.csv), max_rows=100)
        self.assertEqual(exact["rows_read"], 100)
        self.assertFalse(exact["file_truncated_at_max_rows"])

    def test_chunk_boundaries(self):
        with unittest_patch(data_tools, "CHUNK_ROWS", 30):
            result = self.run_tool("csv_missing_report", path=str(self.csv), max_rows=70)
            self.assertEqual(result["rows_read"], 70)
            self.assertTrue(result["file_truncated_at_max_rows"])
            full = self.run_tool("csv_column_summary", path=str(self.csv), column="grp")
            self.assertEqual(full["rows_read"], 100)

    def test_column_summary_categories(self):
        result = self.run_tool("csv_column_summary", path=str(self.csv), column="cat")
        counts = {item["value"]: item["count"] for item in result["top_values"]}
        self.assertEqual(counts, {"x": 66, "y": 34})
        self.assertEqual(result["unique"], 2)
        self.assertEqual(result["top_values"][0]["percent"], 66.0)

    def test_column_summary_numeric(self):
        result = self.run_tool("csv_column_summary", path=str(self.csv), column="val")
        self.assertEqual(result["missing"], 10)
        self.assertIn("statistics", result)
        self.assertEqual(result["statistics"]["max"], 99.0)

    def test_group_mean(self):
        result = self.run_tool("csv_group_mean", path=str(self.csv), group_column="grp", value_column="val")
        groups = {item["group"]: item for item in result["groups_listed"]}
        self.assertEqual(groups["a"]["rows"], 40)   # 50 rows minus 10 missing
        self.assertEqual(groups["b"]["rows"], 50)
        self.assertEqual(groups["b"]["mean"], 50.0)  # odd numbers 1..99
        self.assertEqual(result["groups"], 2)

    def test_group_mean_rejects_bad_input(self):
        for arguments in [
            dict(group_column="grp", value_column="grp"),
            dict(group_column="grp", value_column="cat"),  # not numeric
            dict(group_column="zzz", value_column="val"),
        ]:
            with self.assertRaises(ValueError, msg=str(arguments)):
                self.run_tool("csv_group_mean", path=str(self.csv), **arguments)

    def test_bad_column_lists_columns(self):
        with self.assertRaises(ValueError) as caught:
            self.run_tool("csv_column_summary", path=str(self.csv), column="zzz")
        self.assertIn("grp", str(caught.exception))

    def test_path_rules(self):
        other = tempfile.TemporaryDirectory()
        try:
            outside = Path(other.name) / "o.csv"
            write_csv(outside, 5)
            with self.assertRaises(PermissionError):
                self.run_tool("csv_missing_report", path=str(outside))
        finally:
            other.cleanup()
        text = self.base / "n.txt"
        text.write_text("hi", encoding="utf-8")
        with self.assertRaises(ValueError):
            self.run_tool("csv_missing_report", path=str(text))
        with self.assertRaises(FileNotFoundError):
            self.run_tool("csv_missing_report", path=str(self.base / "hilang.csv"))

    def test_max_rows_is_validated(self):
        for bad in (0, -5, True):
            with self.assertRaises((ValueError, TypeError), msg=str(bad)):
                self.run_tool("csv_missing_report", path=str(self.csv), max_rows=bad)
        capped = self.run_tool("csv_missing_report", path=str(self.csv), max_rows=10**9)
        self.assertEqual(capped["rows_read"], 100)

    def test_file_is_not_changed(self):
        before = self.csv.read_bytes()
        names = sorted(p.name for p in self.base.iterdir())
        self.run_tool("csv_missing_report", path=str(self.csv))
        self.run_tool("csv_column_summary", path=str(self.csv), column="grp")
        self.assertEqual(self.csv.read_bytes(), before)
        self.assertEqual(sorted(p.name for p in self.base.iterdir()), names)


class unittest_patch:
    def __init__(self, module, name, value):
        self.module, self.name, self.value = module, name, value

    def __enter__(self):
        self.old = getattr(self.module, self.name)
        setattr(self.module, self.name, self.value)

    def __exit__(self, *exc):
        setattr(self.module, self.name, self.old)


if __name__ == "__main__":
    unittest.main()
