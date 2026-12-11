import contextlib
import io
import json
import os
import unittest
from pathlib import Path

from src.prediction_submission import (
    ValidationError,
    build_submission_file,
    validate_file,
    validate_submission,
    validation_is_current,
)
from src.prediction_submission.cli import main
from src.prediction_submission.validation import _column_checks, _distribution_checks
from tests.test_prediction_submission_mapping import MapBase


def statuses(report):
    return {c["check"]: c["status"] for c in report["checks"]}


class SubmissionTests(MapBase):
    def build(self, columns=None, sample=None, name="sub1"):
        spec = self.mspec(sample, columns, name)
        return Path(build_submission_file(spec, self.folder, self.dir)["path"]).parent

    def test_a_good_submission_is_ready_and_recorded(self):
        directory = self.build()
        report = validate_submission(directory, self.dir)
        self.assertTrue(report["ready"], report["checks"])
        self.assertEqual(statuses(report)["record"], "PASS")
        self.assertEqual(statuses(report)["shape"], "PASS")
        self.assertEqual(statuses(report)["distribution"], "PASS")
        self.assertEqual(len(report["sha256"]), 64)
        self.assertTrue((directory / "submission_validation.json").is_file())
        self.assertTrue(validation_is_current(directory)[0])
        self.assertFalse(validate_submission(directory, self.dir, write=False).get("file"))

    def test_probability_columns(self):
        sample = self.sample("id,0,1", "0")
        directory = self.build({"0": {"from": "prob", "label": "0", "decimals": 3},
                                "1": {"from": "prob", "label": "1", "decimals": 3}}, sample)
        report = validate_submission(directory, self.dir)
        self.assertTrue(report["ready"], report["checks"])
        self.assertIn("probabilities in [0, 1]", [c for c in report["checks"] if c["check"] == "numbers"][0]["detail"])

    def test_changed_inputs_fail_the_record_check(self):
        directory = self.build()
        validate_submission(directory, self.dir)
        file = directory / "sample_submission.csv"
        file.write_text(file.read_text(encoding="utf-8").replace("t1,yes", "t1,no"), encoding="utf-8")
        ok, reason = validation_is_current(directory)
        self.assertFalse(ok)
        self.assertIn("changed after it was validated", reason)
        report = validate_submission(directory, self.dir)
        self.assertEqual(statuses(report)["record"], "FAIL")
        self.assertFalse(report["ready"])
        self.assertEqual(list(statuses(report)), ["record"])

    def test_changed_sample_and_missing_record(self):
        directory = self.build()
        sample = self.dir / "sample_submission.csv"
        sample.write_text(sample.read_text(encoding="utf-8") + "t99,0\n", encoding="utf-8")
        self.assertIn("sample file", [c for c in validate_submission(directory, self.dir)["checks"]
                                      if c["check"] == "record"][0]["detail"])
        with self.assertRaises(ValidationError):
            validate_submission(self.dir, self.dir)
        self.assertFalse(validation_is_current(self.dir)[0])

    def test_not_validated_yet_and_a_fail_is_not_ready(self):
        directory = self.build()
        self.assertIn("not validated yet", validation_is_current(directory)[1])
        report = json.loads((self.folder / "predict_metadata.json").read_text(encoding="utf-8"))
        self.assertEqual(report["status"], "COMPLETED")
        validate_submission(directory, self.dir)
        data = json.loads((directory / "submission_validation.json").read_text(encoding="utf-8"))
        data["ready"] = False
        (directory / "submission_validation.json").write_text(json.dumps(data), encoding="utf-8")
        self.assertIn("not ready", validation_is_current(directory)[1])


class FileTests(MapBase):
    def make(self, text, name="sub.csv"):
        path = self.dir / name
        path.write_text(text, encoding="utf-8")
        return path

    def test_file_only_checks(self):
        sample = self.sample("id,p", "0.5", ids=["a", "b", "c"], name="s3.csv")
        good = self.make("id,p\na,0.1\nb,0.2\nc,0.3\n")
        report = validate_file(good, sample, "id")
        self.assertTrue(report["ready"], report["checks"])
        bad = {
            "id,q\na,0.1\nb,0.2\nc,0.3\n": "shape",
            "id,p\na,0.1\nb,0.2\n": "shape",
            "id,p\nb,0.1\na,0.2\nc,0.3\n": "shape",
            "id,p\na,0.1\nb,\nc,0.3\n": "cells",
            "id,p\na,0.1\nb,NaN\nc,0.3\n": "cells",
            "id,p\na,0.1\nb,inf\nc,0.3\n": "cells",
            "id,p\na,0.1\na,0.2\nc,0.3\n": "shape",
        }
        for number, (text, check) in enumerate(bad.items()):
            report = validate_file(self.make(text, f"b{number}.csv"), sample, "id")
            self.assertEqual(statuses(report)[check], "FAIL", text)
            self.assertFalse(report["ready"])
        constant = validate_file(self.make("id,p\na,0.1\nb,0.1\nc,0.1\n", "c.csv"), sample, "id")
        self.assertEqual(constant["status"], "WARN")
        self.assertTrue(constant["ready"])
        with self.assertRaises(ValidationError):
            validate_file(good, sample, "nope")

    def test_numbers_and_duplicates_directly(self):
        header = ["id", "a", "b"]
        rules = {"a": {"from": "prob", "label": "x"}, "b": {"from": "prob", "label": "y"}}
        rows = [["1", "0.7", "0.6"], ["2", "0.2", "0.8"]]
        found = {c["check"]: c for c in _column_checks(header, rows, "id", rules, ["x", "y"], "binary_classification",
                                                     {"x", "y"})}
        self.assertEqual(found["numbers"]["status"], "FAIL")
        self.assertIn("add up to", found["numbers"]["detail"])
        rows = [["1", "1.5", "-0.5"], ["1", "0.2", "0.8"]]
        found = {c["check"]: c for c in _column_checks(header, rows, "id", rules, ["x", "y"], "binary_classification",
                                                     {"x", "y"})}
        self.assertIn("outside [0, 1]", found["numbers"]["detail"])
        self.assertEqual(found["ids"]["status"], "FAIL")

    def test_label_domain(self):
        rules = {"t": {"from": "y_pred"}}
        rows = [["1", "cat"], ["2", "bird"]]
        found = {c["check"]: c for c in _column_checks(["id", "t"], rows, "id", rules, ["cat", "dog"],
                                                     "multiclass_classification", {"cat", "dog"})}
        self.assertEqual(found["labels"]["status"], "FAIL")
        self.assertIn("'bird'", found["labels"]["detail"])
        rows = [["1", "cat dog"], ["2", "cat"]]
        multi = {c["check"]: c for c in _column_checks(["id", "t"], rows, "id", {"t": {"from": "y_pred", "separator": " "}},
                                                     ["cat", "dog"], "multilabel_classification", {"cat", "dog"})}
        self.assertEqual(multi["labels"]["status"], "PASS")


class DistributionTests(unittest.TestCase):
    def test_classes(self):
        reference = ["0"] * 60 + ["1"] * 40
        rules = {"t": {"from": "y_pred"}}
        same = [["i", "0"]] * 6 + [["i", "1"]] * 4
        self.assertEqual(_distribution_checks(["id", "t"], same, "id", rules, "binary_classification", reference)[0]["status"],
                         "PASS")
        skew = [["i", "1"]] * 9 + [["i", "0"]]
        found = _distribution_checks(["id", "t"], skew, "id", rules, "binary_classification", reference)[0]
        self.assertEqual(found["status"], "WARN")
        self.assertIn("total variation", found["detail"])
        never = _distribution_checks(["id", "t"], [["i", "1"]] * 5, "id", rules, "binary_classification", reference)[0]
        self.assertIn("never predicted", never["detail"])
        mapped = {"t": {"from": "y_pred", "label_map": {"0": "no", "1": "yes"}}}
        rows = [["i", "no"]] * 6 + [["i", "yes"]] * 4
        self.assertEqual(_distribution_checks(["id", "t"], rows, "id", mapped, "binary_classification", reference)[0]["status"],
                         "PASS")
        prob = {"p": {"from": "prob", "label": "1"}}
        high = _distribution_checks(["id", "p"], [["i", "0.95"]] * 4, "id", prob, "binary_classification", reference)[0]
        self.assertIn("mean probability", high["detail"])
        self.assertEqual(_distribution_checks(["id", "t"], same, "id", rules, "binary_classification", [])[0]["status"],
                         "WARN")

    def test_numbers(self):
        reference = [str(v) for v in range(100)]
        rules = {"y": {"from": "y_pred"}}
        fine = [["i", str(v)] for v in range(10, 90, 10)]
        self.assertEqual(_distribution_checks(["id", "y"], fine, "id", rules, "regression", reference)[0]["status"], "PASS")
        far = [["i", "500"]] * 5
        found = _distribution_checks(["id", "y"], far, "id", rules, "regression", reference)[0]
        self.assertIn("standard deviations", found["detail"])
        self.assertIn("outside the validation range", found["detail"])
        self.assertEqual(_distribution_checks(["id", "y"], fine, "id", rules, "asr", reference)[0]["status"], "PASS")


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

    def test_commands(self):
        directory = Path(build_submission_file(self.mspec(), self.folder, self.dir)["path"]).parent
        code, out, _ = self.cli("validate-submission", "--dir", str(directory))
        self.assertEqual(code, 0, out)
        self.assertIn("ready: yes", out)
        self.assertIn("report written", out)
        code, out, _ = self.cli("validate-file", "--submission", str(directory / "sample_submission.csv"),
                                "--sample", str(self.dir / "sample_submission.csv"), "--id-column", "id")
        self.assertEqual(code, 0, out)
        (directory / "sample_submission.csv").write_text("id,Survived\n", encoding="utf-8")
        code, out, _ = self.cli("validate-submission", "--dir", str(directory), "--no-write")
        self.assertEqual(code, 2)
        self.assertIn("ready: no", out)
        code, _, err = self.cli("validate-submission", "--dir", str(self.dir))
        self.assertEqual(code, 2)
        self.assertIn("Prediction error", err)


if __name__ == "__main__":
    unittest.main()
