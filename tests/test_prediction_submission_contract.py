import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from src.prediction_submission import (
    PredictionError,
    check_prediction_folder,
    check_test_predictions,
    example_spec,
    init_prediction,
    read_metadata,
    read_test_predictions,
    resolve_source,
    spec_from_source,
    update_prediction,
    validate_predict_spec,
    write_test_predictions,
)
from src.prediction_submission.cli import main
from src.prediction_submission.contract import file_sha256
from src.shared_training import execute_run, init_run, write_predictions
from src.shared_training.contract import example_spec as run_example_spec
from tests.test_shared_training_evaluation import binary_rows

COUNTER = [0]


def runner(ctx):
    path = ctx.checkpoint_dir / "e1.bin"
    path.write_bytes(b"weights")
    ctx.report_epoch(1, {"f1": 0.8}, checkpoint=path)
    write_predictions(ctx.folder / "p.csv", binary_rows())
    return {"predictions": str(ctx.folder / "p.csv")}


def statuses(result):
    return {c["check"]: c["status"] for c in result["checks"]}


def cli(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(list(argv))
    return code, out.getvalue(), err.getvalue()


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.train = self.dir / "train.csv"
        self.train.write_text("id,label,split\n" + "".join(
            f"r{i},{i % 2},{'train' if i < 8 else 'validation'}\n" for i in range(10)) + "r10,1,test\n",
            encoding="utf-8")
        self.test = self.dir / "test.csv"
        self.test.write_text("id,feature\n" + "".join(f"t{i},{i}\n" for i in range(20)), encoding="utf-8")
        self.run = self.make_run()

    def tearDown(self):
        self.tmp.cleanup()

    def make_run(self, complete=True):
        COUNTER[0] += 1
        spec = run_example_spec("binary_classification", "tabular")
        spec["run_name"] = f"r{COUNTER[0]}"
        spec["model"] = {"kind": "scratch", "name": "small_net", "initialization": "scratch"}
        spec["dataset"] = {"name": "demo", "manifest": str(self.train), "manifest_sha256": file_sha256(self.train)}
        folder = init_run(spec, self.dir / "runs", None, base_dir=self.dir)["folder"]
        if complete:
            outcome = execute_run(folder, runner, base_dir=self.dir)
            assert outcome["status"] == "COMPLETED", outcome
        return folder

    def spec(self, **changes):
        spec = spec_from_source(self.run, self.test, "id", base_dir=self.dir)
        spec["test"]["manifest"] = str(self.test)
        for key, value in changes.items():
            spec[key] = value
        return spec

    def validate(self, spec=None, **kwargs):
        return validate_predict_spec(spec or self.spec(), base_dir=self.dir, **kwargs)


class SpecTests(Base):
    def test_valid_spec_from_a_run_and_from_best_run(self):
        result = self.validate()
        self.assertTrue(result["ok"], result["checks"])
        self.assertEqual(result["test_rows"], 20)
        self.assertEqual(set(statuses(result).values()), {"PASS"})
        self.assertEqual(result["source"]["labels"], ["0", "1"])
        self.assertEqual(result["source"]["validation_primary"]["name"], "f1")
        best = self.dir / "best_run.json"
        best.write_text(json.dumps({"schema": "aica-best-run/1", "representative_run": str(self.run)}),
                        encoding="utf-8")
        spec = spec_from_source(best, self.test, "id", base_dir=self.dir)
        self.assertEqual(spec["source"]["kind"], "best_run")
        self.assertEqual(resolve_source(spec), Path(self.run))
        self.assertTrue(self.validate(spec)["ok"])
        best.write_text(json.dumps({"schema": "other"}), encoding="utf-8")
        self.assertEqual(statuses(self.validate(spec))["source"], "FAIL")

    def test_source_problems(self):
        planned = self.make_run(complete=False)
        spec = self.spec(source={"kind": "run", "run": planned})
        self.assertIn("not COMPLETED", [c for c in self.validate(spec)["checks"] if c["check"] == "source"][0]["detail"])
        self.assertEqual(statuses(self.validate(self.spec(source={"kind": "run", "run": str(self.dir / "nope")})))
                         ["source"], "FAIL")
        self.assertEqual(statuses(self.validate(self.spec(source={"kind": "x"})))["source"], "FAIL")
        summary = Path(self.run) / "validation_summary.json"
        data = json.loads(summary.read_text(encoding="utf-8"))
        data["metrics"]["f1"] = 0.99
        summary.write_text(json.dumps(data), encoding="utf-8")
        found = [c for c in self.validate()["checks"] if c["check"] == "source"][0]
        self.assertEqual(found["status"], "FAIL")
        self.assertIn("changed after it was scored", found["detail"])

    def test_checkpoint_and_training_data_are_rechecked(self):
        checkpoint = Path(self.run) / "checkpoints" / "e1.bin"
        checkpoint.write_bytes(b"tampered")
        self.assertEqual(statuses(self.validate())["checkpoint"], "FAIL")
        self.assertTrue(self.validate(check_files=False)["checks"])
        checkpoint.unlink()
        self.assertEqual(statuses(self.validate())["checkpoint"], "FAIL")
        other = self.make_run()
        self.train.write_text(self.train.read_text(encoding="utf-8") + "r11,0,train\n", encoding="utf-8")
        result = self.validate(self.spec(source={"kind": "run", "run": other}))
        self.assertEqual(statuses(result)["training_spec"], "FAIL")
        self.assertFalse(result["ok"])

    def test_test_data_checks(self):
        spec = self.spec()
        self.test.write_text("id,feature\nt1,1\nt1,2\n", encoding="utf-8")
        self.assertEqual(statuses(self.validate(spec))["test_data"], "FAIL")           # hash changed
        spec["test"]["manifest_sha256"] = file_sha256(self.test)
        self.assertIn("not unique", [c for c in self.validate(spec)["checks"] if c["check"] == "test_data"][0]["detail"])
        self.test.write_text("name,feature\nt1,1\n", encoding="utf-8")
        spec["test"]["manifest_sha256"] = file_sha256(self.test)
        self.assertIn("not in the test", [c for c in self.validate(spec)["checks"] if c["check"] == "test_data"][0]["detail"])
        self.test.write_text("id,feature,label\nt1,1,0\nt2,2,1\n", encoding="utf-8")
        spec["test"]["manifest_sha256"] = file_sha256(self.test)
        self.assertEqual(statuses(self.validate(spec))["test_data"], "WARN")
        spec["test"]["manifest_sha256"] = ""
        self.assertEqual(statuses(self.validate(spec))["test_data"], "FAIL")

    def test_leakage_with_training_rows(self):
        self.test.write_text("id,feature\nt1,1\nr3,2\n", encoding="utf-8")
        spec = self.spec()
        result = self.validate(spec)
        self.assertEqual(statuses(result)["leakage"], "FAIL")
        self.assertFalse(result["ok"])
        self.test.write_text("id,feature\nt1,1\nr10,2\n", encoding="utf-8")         # a row of the 'test' split
        spec = self.spec()
        self.assertEqual(statuses(self.validate(spec))["leakage"], "PASS")

    def test_schema_and_options(self):
        self.assertEqual(statuses(validate_predict_spec({"schema": "x"}))["schema"], "FAIL")
        spec = self.spec()
        spec["predict_name"] = "bad name!"
        self.assertEqual(statuses(self.validate(spec))["schema"], "FAIL")
        spec = self.spec()
        spec["options"] = {"batch_size": 0, "device": "tpu", "probabilities": "yes"}
        found = [c for c in self.validate(spec)["checks"] if c["check"] == "options"][0]
        self.assertEqual(found["status"], "FAIL")
        self.assertEqual(found["detail"].count(";"), 2)
        self.assertEqual(example_spec()["schema"], "aica-predict-spec/1")


class FolderTests(Base):
    def test_init_check_and_status(self):
        created = init_prediction(self.spec(), self.dir / "preds", None, self.dir)
        folder = Path(created["folder"])
        self.assertEqual(folder.parent.parent.name, "tabular")
        self.assertEqual(check_prediction_folder(folder), [])
        meta = read_metadata(folder)
        self.assertEqual(meta["status"], "PLANNED")
        self.assertEqual(meta["test_rows"], 20)
        self.assertEqual(meta["validation_primary"]["name"], "f1")
        self.assertEqual(meta["checkpoint"]["epoch"], 1)
        update_prediction(folder, "RUNNING")
        with self.assertRaises(PredictionError):
            update_prediction(folder, "PLANNED")
        with self.assertRaises(PredictionError):
            update_prediction(folder, "RUNNING", spec_sha256="x")
        predictions = folder / "test_predictions.csv"
        sha = write_test_predictions(predictions, [{"id": f"t{i}", "y_pred": "1"} for i in range(20)])
        update_prediction(folder, "COMPLETED", predictions={"file": "test_predictions.csv", "sha256": sha})
        self.assertEqual(check_prediction_folder(folder), [])
        predictions.write_text("changed", encoding="utf-8")
        self.assertIn("changed after it was recorded", " ".join(check_prediction_folder(folder)))
        spec_file = folder / "predict_spec.json"
        data = json.loads(spec_file.read_text(encoding="utf-8"))
        data["spec"]["predict_name"] = "other"
        spec_file.write_text(json.dumps(data), encoding="utf-8")
        self.assertIn("changed after the prediction was created", " ".join(check_prediction_folder(folder)))

    def test_init_refuses_an_invalid_spec(self):
        spec = self.spec()
        spec["test"]["manifest_sha256"] = "0" * 64
        with self.assertRaisesRegex(PredictionError, "test_data"):
            init_prediction(spec, self.dir / "preds", None, self.dir)
        self.assertFalse((self.dir / "preds").exists())


class PredictionFileTests(Base):
    def rows(self, **kwargs):
        return [{"id": f"t{i}", "y_pred": str(i % 2), "probs": {"0": 0.7, "1": 0.3} if i % 2 == 0
                 else {"0": 0.2, "1": 0.8}} for i in range(20)]

    def check(self, rows=None, path="p.csv", task="binary_classification", labels=("0", "1")):
        target = self.dir / path
        if target.exists():
            target.unlink()
        write_test_predictions(target, rows if rows is not None else self.rows())
        columns, loaded = read_test_predictions(target)
        return check_test_predictions(columns, loaded, [f"t{i}" for i in range(20)], task, labels)

    def test_good_and_bad_files(self):
        good = self.check()
        self.assertTrue(good["ok"], good)
        raw = (self.dir / "p.csv").read_bytes()
        self.assertNotIn(b"\r", raw)
        self.assertFalse(self.check(self.rows()[:-1])["ok"])
        extra = self.rows() + [{"id": "zzz", "y_pred": "1", "probs": {"0": 0.5, "1": 0.5}}]
        self.assertIn("not in the test manifest", [c for c in self.check(extra)["checks"] if c["check"] == "ids"][0]["detail"])
        duplicate = self.rows() + [self.rows()[0]]
        self.assertFalse(self.check(duplicate)["ok"])
        unseen = self.rows()
        unseen[0]["y_pred"] = "7"
        self.assertEqual([c for c in self.check(unseen)["checks"] if c["check"] == "labels"][0]["status"], "FAIL")
        bad_probs = self.rows()
        bad_probs[1]["probs"] = {"0": 0.5, "1": 0.9}
        self.assertEqual([c for c in self.check(bad_probs)["checks"] if c["check"] == "probabilities"][0]["status"],
                         "FAIL")

    def test_forbidden_columns_and_regression(self):
        path = self.dir / "scored.csv"
        path.write_text("id,y_pred,y_true\nt1,1,0\n", encoding="utf-8")
        columns, rows = read_test_predictions(path)
        self.assertFalse(check_test_predictions(columns, rows, ["t1"], "binary_classification")["ok"])
        path.write_text("id,y_pred\nt1,1.5\nt2,nan\n", encoding="utf-8")
        columns, rows = read_test_predictions(path)
        result = check_test_predictions(columns, rows, ["t1", "t2"], "regression")
        self.assertEqual([c for c in result["checks"] if c["check"] == "values"][0]["status"], "FAIL")
        path.write_text("id,y_pred\nt1,1.5\nt2,2\n", encoding="utf-8")
        columns, rows = read_test_predictions(path)
        self.assertTrue(check_test_predictions(columns, rows, ["t1", "t2"], "regression")["ok"])
        path.write_text("id\nt1\n", encoding="utf-8")
        with self.assertRaises(PredictionError):
            read_test_predictions(path)
        with self.assertRaises(PredictionError):
            write_test_predictions(path, [])


class CliTests(Base):
    def test_cli(self):
        code, text, _ = cli("template")
        self.assertEqual(code, 0)
        self.assertIn("aica-predict-spec/1", text)
        spec_file = self.dir / "spec.json"
        code, text, err = cli("from-source", "--source", str(self.run), "--test-manifest", str(self.test),
                              "--id-column", "id", "--output", str(spec_file))
        self.assertEqual(code, 0, text + err)
        code, _, err = cli("from-source", "--source", str(self.run), "--test-manifest", str(self.test),
                           "--id-column", "id", "--output", str(spec_file))
        self.assertEqual(code, 2)
        self.assertIn("exists", err)
        code, text, _ = cli("validate", "--spec", str(spec_file))
        self.assertEqual(code, 0, text)
        self.assertIn("Spec OK.", text)
        code, text, _ = cli("init", "--spec", str(spec_file), "--predictions-root", str(self.dir / "preds"))
        self.assertEqual(code, 0, text)
        folder = next((self.dir / "preds").rglob("predict_spec.json")).parent
        code, text, _ = cli("check", "--prediction", str(folder))
        self.assertEqual(code, 0)
        predictions = self.dir / "tp.csv"
        write_test_predictions(predictions, [{"id": f"t{i}", "y_pred": "1", "probs": {"0": 0.1, "1": 0.9}}
                                             for i in range(20)])
        code, text, _ = cli("check-predictions", "--predictions", str(predictions), "--test-manifest",
                            str(self.test), "--id-column", "id", "--run", self.run)
        self.assertEqual(code, 0, text)
        self.assertIn("Predictions OK.", text)
        code, text, _ = cli("check-predictions", "--predictions", str(predictions), "--test-manifest",
                            str(self.test), "--id-column", "id", "--labels", "a,b")
        self.assertEqual(code, 2)
        code, _, _ = cli("validate", "--spec", str(self.dir / "missing.json"))
        self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
