import json
import tempfile
import unittest
from pathlib import Path

from src.competition import load_competition_spec
from src.competition.spec import CompetitionSpec


class TestCompetitionLoader(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.temp_path = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def write_json(self, filename, data):
        path = self.temp_path / filename
        path.write_text(
            json.dumps(data),
            encoding="utf-8"
        )
        return path

    def test_loads_valid_competition_spec(self):
        path = self.write_json(
            "valid.json",
            {
                "name": "Example Competition",
                "task_type": "classification",
                "target_column": "label",
                "id_column": "claim_id"
            }
        )

        spec = load_competition_spec(path)

        self.assertIsInstance(spec, CompetitionSpec)
        self.assertEqual(spec.name, "Example Competition")
        self.assertEqual(spec.task_type, "classification")
        self.assertEqual(spec.target_column, "label")

    def test_missing_file_raises_file_not_found(self):
        path = self.temp_path / "missing.json"

        with self.assertRaises(FileNotFoundError):
            load_competition_spec(path)

    def test_invalid_json_raises_value_error(self):
        path = self.temp_path / "invalid.json"
        path.write_text("{invalid json}", encoding="utf-8")

        with self.assertRaisesRegex(ValueError, "Invalid JSON"):
            load_competition_spec(path)

    def test_invalid_specification_raises_value_error(self):
        path = self.write_json(
            "invalid_spec.json",
            {"name": " "}
        )

        with self.assertRaisesRegex(
            ValueError,
            "Invalid competition specification"
        ):
            load_competition_spec(path)


if __name__ == "__main__":
    unittest.main()
