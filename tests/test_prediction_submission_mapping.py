import csv
import json
import os
import contextlib
import io
import unittest
from pathlib import Path

from src.prediction_submission import (
    MappingError,
    build_submission_file,
    check_submission_map,
    check_submission_record,
    propose_map,
)
from src.prediction_submission.cli import main
from src.prediction_submission.contract import file_sha256
from src.prediction_submission.mapping import _apply, _rule_problems, example_map, read_sample
from tests.test_prediction_submission_inference import InferenceBase, good_loader


def statuses(result):
    return {c["check"]: c["status"] for c in result["checks"]}


def read(path):
    with open(path, encoding="utf-8", newline="") as handle:
        return list(csv.reader(handle))


class MapBase(InferenceBase):
    def setUp(self):
        super().setUp()
        from src.prediction_submission import execute_prediction
        self.assertEqual(execute_prediction(self.folder, good_loader, base_dir=self.dir)["status"], "COMPLETED")

    def sample(self, header="id,Survived", fill="0", ids=None, name="sample_submission.csv"):
        ids = ids if ids is not None else [f"t{i}" for i in range(20)]
        path = self.dir / name
        columns = header.split(",")
        path.write_text(header + "\n" + "".join(",".join([i] + [fill] * (len(columns) - 1)) + "\n" for i in ids),
                        encoding="utf-8")
        return path

    def mspec(self, sample=None, columns=None, name="sub1"):
        sample = sample or self.sample()
        return {"schema": "aica-submission-map/1", "name": name,
                "sample": {"file": str(sample), "sha256": file_sha256(sample), "id_column": "id"},
                "columns": columns or {"Survived": {"from": "y_pred", "label_map": {"0": "no", "1": "yes"}}}}

    def check(self, spec):
        return check_submission_map(spec, self.folder, self.dir)


class BuildTests(MapBase):
    def test_labels_are_mapped_and_the_shape_is_the_samples(self):
        spec = self.mspec()
        result = self.check(spec)
        self.assertTrue(result["ok"], result["checks"])
        self.assertEqual(set(statuses(result).values()), {"PASS"})
        record = build_submission_file(spec, self.folder, self.dir)
        rows = read(record["path"])
        self.assertEqual(rows[0], ["id", "Survived"])
        self.assertEqual(rows[1], ["t0", "no"])
        self.assertEqual(rows[2], ["t1", "yes"])
        self.assertEqual(len(rows), 21)
        self.assertEqual(record["rows"], 20)
        self.assertNotIn(b"\r", Path(record["path"]).read_bytes())
        self.assertEqual(check_submission_record(Path(record["path"]).parent), [])
        self.assertEqual(record["predictions_sha256"], json.loads(
            (self.folder / "predict_metadata.json").read_text(encoding="utf-8"))["predictions"]["sha256"])
        with self.assertRaises(MappingError):
            build_submission_file(spec, self.folder, self.dir)               # never overwritten
        Path(record["path"]).write_text("x", encoding="utf-8")
        self.assertIn("changed after it was recorded", check_submission_record(Path(record["path"]).parent)[0])

    def test_probability_column_decimals_and_the_samples_order(self):
        ids = [f"t{i}" for i in reversed(range(20))]
        sample = self.sample("id,Score", "0.5", ids)
        spec = self.mspec(sample, {"Score": {"from": "prob", "label": "1", "decimals": 1}})
        result = self.check(spec)
        self.assertIn("sample's order is used", [c for c in result["checks"] if c["check"] == "ids"][0]["detail"])
        rows = read(build_submission_file(spec, self.folder, self.dir)["path"])
        self.assertEqual([r[0] for r in rows[1:]], ids)
        self.assertEqual(dict(rows[1:])["t1"], "0.9")
        self.assertEqual(dict(rows[1:])["t0"], "0.1")

    def test_one_probability_column_per_class(self):
        sample = self.sample("id,0,1", "0")
        proposal = propose_map(self.folder, sample, "id", base_dir=self.dir)
        self.assertEqual(proposal["map"]["columns"], {"0": {"from": "prob", "label": "0"},
                                                      "1": {"from": "prob", "label": "1"}})
        rows = read(build_submission_file(proposal["map"], self.folder, self.dir)["path"])
        self.assertEqual(rows[0], ["id", "0", "1"])
        self.assertAlmostEqual(float(rows[2][1]) + float(rows[2][2]), 1.0)

    def test_proposals(self):
        labels = propose_map(self.folder, self.sample(), "id", base_dir=self.dir)
        self.assertEqual(labels["map"]["columns"], {"Survived": {"from": "y_pred"}})
        self.assertTrue(any("label_map" in n for n in labels["notes"]))
        fractions = self.dir / "fractions.csv"
        fractions.write_text("id,p\nt0,0.25\nt1,0.75\n", encoding="utf-8")
        found = propose_map(self.folder, fractions, "id", "frac", self.dir)
        self.assertEqual(found["map"]["columns"], {"p": {"from": "prob", "label": "1"}})
        odd = self.sample("id,a,b,c", "0", name="odd.csv")
        self.assertEqual(propose_map(self.folder, odd, "id", base_dir=self.dir)["map"]["columns"], {})
        with self.assertRaises(MappingError):
            propose_map(self.folder, odd, "nope", base_dir=self.dir)
        with self.assertRaises(MappingError):
            propose_map(self.folder, self.sample("id", "x", name="only_id.csv"), "id", base_dir=self.dir)

    def test_example_and_reading(self):
        self.assertEqual(example_map()["schema"], "aica-submission-map/1")
        bad = self.dir / "bad.csv"
        bad.write_text("id,x\nt1\n", encoding="utf-8")
        with self.assertRaises(MappingError):
            read_sample(bad)
        with self.assertRaises(MappingError):
            read_sample(self.dir / "missing.csv")


class ProblemTests(MapBase):
    def fail(self, spec, check):
        result = self.check(spec)
        self.assertFalse(result["ok"])
        found = [c for c in result["checks"] if c["check"] == check]
        self.assertTrue(found and found[0]["status"] == "FAIL", result["checks"])
        with self.assertRaises(MappingError):
            build_submission_file(spec, self.folder, self.dir)
        return found[0]["detail"]

    def test_schema(self):
        self.fail({"schema": "x"}, "schema")
        spec = self.mspec()
        spec["name"] = "bad name!"
        self.fail(spec, "schema")

    def test_sample_problems(self):
        sample = self.sample()
        spec = self.mspec(sample)
        sample.write_text(sample.read_text(encoding="utf-8").replace("t3", "t99"), encoding="utf-8")
        self.assertIn("changed", self.fail(spec, "sample"))
        duplicate = self.sample(ids=["t0"] * 20, name="dup.csv")
        self.assertIn("not unique", self.fail(self.mspec(duplicate), "sample"))
        spec = self.mspec()
        spec["sample"]["id_column"] = "ident"
        self.assertIn("not in the sample", self.fail(spec, "sample"))
        spec = self.mspec()
        spec["sample"]["file"] = str(self.dir / "nope.csv")
        self.fail(spec, "sample")

    def test_ids_must_be_the_test_ids(self):
        short = self.sample(ids=[f"t{i}" for i in range(19)], name="short.csv")
        self.assertIn("1 test id(s) are not in the sample", self.fail(self.mspec(short), "ids"))
        other = self.sample(ids=[f"t{i}" for i in range(19)] + ["zz"], name="other.csv")
        detail = self.fail(self.mspec(other), "ids")
        self.assertIn("sample id(s) are not test ids", detail)

    def test_columns_must_be_mapped_explicitly(self):
        sample = self.sample("id,a,b", "0")
        self.assertIn("no rule for sample column(s): b", self.fail(
            self.mspec(sample, {"a": {"from": "y_pred"}}), "columns"))
        self.assertIn("not target columns", self.fail(
            self.mspec(sample, {"a": {"from": "y_pred"}, "b": {"from": "y_pred"}, "c": {"from": "y_pred"}}), "columns"))
        self.assertIn("id", self.fail(self.mspec(sample, {"a": {"from": "y_pred"}, "b": {"from": "y_pred"},
                                                         "id": {"from": "y_pred"}}), "columns"))

    def test_rule_problems(self):
        spec = self.mspec(columns={"Survived": {"from": "y_pred", "label_map": {"0": "no"}}})
        self.assertIn("does not cover the model's label(s): 1", self.fail(spec, "columns"))
        spec = self.mspec(columns={"Survived": {"from": "prob", "label": "9"}})
        self.assertIn("probability columns", self.fail(spec, "columns"))
        spec = self.mspec(columns={"Survived": {"from": "y_pred", "label_map": {"0": "", "1": "x"}}})
        self.assertIn("empty target value", self.fail(spec, "columns"))
        spec = self.mspec(columns={"Survived": {"from": "prob", "label": "1", "decimals": 99}})
        self.assertIn("decimals", self.fail(spec, "columns"))
        spec = self.mspec(columns={"Survived": {"from": "mean"}})
        self.assertIn("'from'", self.fail(spec, "columns"))
        spec = self.mspec(columns={"Survived": {"from": "y_pred", "colour": 1}})
        self.assertIn("unknown rule", self.fail(spec, "columns"))
        spec = self.mspec(columns={"Survived": {"from": "y_pred", "separator": ","}})
        self.assertIn("multilabel", self.fail(spec, "columns"))
        spec = self.mspec(columns={"Survived": {"from": "prob", "label": "1", "label_map": {}}})
        self.assertIn("belong to y_pred", self.fail(spec, "columns"))

    def test_prediction_must_be_completed_and_unchanged(self):
        spec = self.mspec()
        planned = self.new_prediction(name="notyet")["folder"]
        self.assertIn("PLANNED", [c for c in check_submission_map(spec, planned, self.dir)["checks"]
                                  if c["check"] == "prediction"][0]["detail"])
        (self.folder / "test_predictions.csv").write_bytes(
            (self.folder / "test_predictions.csv").read_bytes().replace(b"t3,", b"t3x,"))
        self.assertIn("changed", self.fail(spec, "prediction"))


class RuleTests(unittest.TestCase):
    def test_apply_per_task(self):
        self.assertEqual(_apply({"from": "y_pred", "decimals": 1}, {"y_pred": "3.14159"}, "regression"), "3.1")
        self.assertEqual(_apply({"from": "y_pred"}, {"y_pred": "4"}, "regression"), "4.0")
        with self.assertRaises(MappingError):
            _apply({"from": "y_pred"}, {"y_pred": "nan"}, "regression")
        self.assertEqual(_apply({"from": "y_pred"}, {"y_pred": "a|b"}, "multilabel_classification"), "a b")
        self.assertEqual(_apply({"from": "y_pred", "separator": ",", "label_map": {"a": "A"}}, {"y_pred": "a|b"},
                                "multilabel_classification"), "A,b")
        self.assertEqual(_apply({"from": "y_pred"}, {"y_pred": "hello world"}, "asr"), "hello world")
        self.assertEqual(_apply({"from": "prob", "label": "x"}, {"prob_x": "0.123456"}, "multiclass_classification"),
                         "0.123456")
        self.assertEqual(_rule_problems("c", {"from": "y_pred", "label_map": {"a": "x"}}, [], set(), "regression"),
                         ["c: label_map makes no sense for regression"])


class CliTests(MapBase):
    def cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        cwd = os.getcwd()
        os.chdir(self.dir)
        try:
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = main(list(argv))
        finally:
            os.chdir(cwd)
        return code, out.getvalue(), err.getvalue()

    def test_propose_check_build(self):
        sample = self.sample()
        mapfile = self.dir / "maps" / "sub1.json"
        code, out, _ = self.cli("map-propose", "--prediction", str(self.folder), "--sample", str(sample),
                                "--id-column", "id", "--output", str(mapfile))
        self.assertEqual(code, 0, out)
        self.assertIn("note:", out)
        self.assertEqual(self.cli("map-propose", "--prediction", str(self.folder), "--sample", str(sample),
                                  "--id-column", "id", "--output", str(mapfile))[0], 2)
        data = json.loads(mapfile.read_text(encoding="utf-8"))
        data["columns"]["Survived"]["label_map"] = {"0": "no", "1": "yes"}
        mapfile.write_text(json.dumps(data), encoding="utf-8")
        code, out, _ = self.cli("map-check", "--prediction", str(self.folder), "--map", str(mapfile))
        self.assertEqual(code, 0, out)
        self.assertIn("Mapping OK.", out)
        code, out, _ = self.cli("map-build", "--prediction", str(self.folder), "--map", str(mapfile))
        self.assertEqual(code, 0, out)
        self.assertIn("Nothing was uploaded", out)
        code, _, err = self.cli("map-build", "--prediction", str(self.folder), "--map", str(mapfile))
        self.assertEqual(code, 2)
        self.assertIn("already exists", err)
        data["columns"]["Survived"]["label_map"] = {"0": "no"}
        mapfile.write_text(json.dumps(data), encoding="utf-8")
        code, out, _ = self.cli("map-check", "--prediction", str(self.folder), "--map", str(mapfile))
        self.assertEqual(code, 2)
        self.assertIn("Mapping is NOT valid.", out)


if __name__ == "__main__":
    unittest.main()
