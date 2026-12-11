import contextlib
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path

from src.model_recommendation import scan_run_folders
from src.shared_training import EvalError, evaluate_predictions, evaluate_run, init_run, update_run, write_predictions
from src.shared_training.cli import main
from src.shared_training.contract import example_spec, file_sha256, read_metadata
from src.shared_training.evaluation import compute_metrics, read_predictions


def binary_rows(n=40, split="validation", prefix="v"):
    rows = []
    for i in range(n):
        truth = i % 3 == 0
        p = 0.8 if truth else 0.3
        if i % 7 == 0:
            p = 1 - p
        rows.append({"id": f"{prefix}{i}", "split": split, "y_true": "1" if truth else "0",
                     "y_pred": "1" if p >= 0.5 else "0", "probs": {"0": 1 - p, "1": p}})
    return rows


def cli(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(list(argv))
    return code, out.getvalue(), err.getvalue()


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def preds(self, rows, name="p.csv", labels=None):
        path = self.dir / name
        write_predictions(path, rows, labels)
        return path

    def run_folder(self, use_test=False, status="RUNNING", task="binary_classification"):
        manifest = self.dir / "manifest.csv"
        manifest.write_text("id,label,split\n", encoding="utf-8")
        spec = example_spec(task, "image")
        self.counter = getattr(self, "counter", 0) + 1
        spec["run_name"] = f"r{self.counter}"
        spec["model"] = {"kind": "scratch", "name": "mobilenet_v3_small", "initialization": "scratch"}
        spec["dataset"] = {"name": "demo", "manifest": str(manifest), "manifest_sha256": file_sha256(manifest)}
        if use_test:
            spec["splits"]["use_test"] = True
            spec["splits"]["final_test_acknowledged"] = True
        folder = init_run(spec, self.dir / "runs", None, base_dir=self.dir)["folder"]
        if status != "PLANNED":
            update_run(folder, "RUNNING")
        if status in ("COMPLETED", "FAILED"):
            update_run(folder, status)
        return folder


class MetricTests(Base):
    def test_binary_uses_registry_evaluators(self):
        rows = [dict(r) for r in binary_rows()]
        summary = evaluate_predictions(self.preds(rows), "binary_classification", "validation", "f1",
                                       ["accuracy", "roc_auc"])
        m = summary["metrics"]
        correct = sum(r["y_true"] == r["y_pred"] for r in rows) / len(rows)
        self.assertAlmostEqual(m["accuracy"], correct)
        self.assertEqual(summary["metric_sources"]["roc_auc"], "src.evaluation.classification_metrics")
        self.assertEqual(summary["metric_sources"]["f1"], "shared_training")
        self.assertEqual(summary["positive_label"], "1")
        self.assertEqual(summary["primary"]["direction"], "higher")
        for name in ("pr_auc", "log_loss", "brier_score", "balanced_accuracy", "precision", "recall"):
            self.assertIn(name, m)
        self.assertEqual(summary["extras"]["confusion_matrix"]["labels"], ["0", "1"])

    def test_binary_without_probabilities(self):
        rows = [{k: v for k, v in r.items() if k != "probs"} for r in binary_rows()]
        summary = evaluate_predictions(self.preds(rows), "binary_classification", "validation", "f1")
        self.assertNotIn("roc_auc", summary["metrics"])
        self.assertIn("roc_auc", summary["unavailable"])
        with self.assertRaises(EvalError):
            evaluate_predictions(self.preds(rows, "q.csv"), "binary_classification", "validation", "roc_auc")

    def test_multiclass(self):
        rows = []
        for i in range(30):
            truth = "abc"[i % 3]
            guess = truth if i % 5 else "abc"[(i + 1) % 3]
            probs = {c: 0.1 for c in "abc"}
            probs[guess] = 0.8
            rows.append({"id": str(i), "split": "val", "y_true": truth, "y_pred": guess, "probs": probs})
        summary = evaluate_predictions(self.preds(rows), "multiclass_classification", "validation", "macro_f1",
                                       ["accuracy", "log_loss"])
        self.assertEqual(summary["metric_sources"]["log_loss"], "src.evaluation.multiclass_metrics")
        self.assertAlmostEqual(summary["metrics"]["accuracy"], sum(r["y_true"] == r["y_pred"] for r in rows) / 30)
        self.assertIn("roc_auc", summary["unavailable"])
        wrong_task = evaluate_predictions(self.preds(rows, "w.csv"), "multiclass_classification", "validation",
                                          "macro_f1")
        self.assertEqual(wrong_task["labels"], ["a", "b", "c"])
        with self.assertRaises(EvalError):
            evaluate_predictions(self.preds(rows, "w2.csv"), "binary_classification", "validation", "f1")

    def test_regression_values(self):
        rows = [{"id": str(i), "split": "validation", "y_true": str(t), "y_pred": str(p)}
                for i, (t, p) in enumerate([(1, 2), (2, 2), (4, 3), (5, 7)])]
        result = compute_metrics("regression", read_predictions(self.preds(rows))[1])
        self.assertAlmostEqual(result["metrics"]["mae"], 1.0)
        self.assertAlmostEqual(result["metrics"]["mse"], 1.5)
        self.assertAlmostEqual(result["metrics"]["rmse"], 1.5 ** 0.5)
        self.assertEqual(result["sources"]["rmse"], "src.evaluation.regression_metrics")

    def test_asr_and_multilabel(self):
        rows = [{"id": "1", "split": "validation", "y_true": "a b c d", "y_pred": "a x c"}]
        result = compute_metrics("asr", read_predictions(self.preds(rows))[1])
        self.assertAlmostEqual(result["metrics"]["wer"], 0.5)
        self.assertAlmostEqual(result["metrics"]["cer"], 3 / 7)
        rows = [{"id": "1", "split": "validation", "y_true": "a|b", "y_pred": "a|b"},
                {"id": "2", "split": "validation", "y_true": "a", "y_pred": "a|c"}]
        result = compute_metrics("multilabel_classification", read_predictions(self.preds(rows, "m.csv"))[1])
        self.assertAlmostEqual(result["metrics"]["accuracy"], 0.5)
        self.assertAlmostEqual(result["metrics"]["micro_f1"], 2 * 3 / (2 * 3 + 1 + 0))
        self.assertIn("roc_auc", result["unavailable"])

    def test_structured_tasks_are_not_scored_here(self):
        with self.assertRaises(EvalError):
            compute_metrics("detection", [{"y_true": "x", "y_pred": "y"}])


class CheckTests(Base):
    def manifest(self, rows):
        path = self.dir / "sm.csv"
        with open(path, "w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(["id", "label", "split"])
            writer.writerows(rows)
        return path

    def test_file_problems(self):
        rows = binary_rows(10)
        rows.append(dict(rows[0]))
        with self.assertRaisesRegex(EvalError, "id_unique"):
            evaluate_predictions(self.preds(rows), "binary_classification", "validation", "f1")
        rows = binary_rows(10)
        rows[0]["y_pred"] = ""
        with self.assertRaisesRegex(EvalError, "values_present"):
            evaluate_predictions(self.preds(rows, "b.csv"), "binary_classification", "validation", "f1")
        with self.assertRaisesRegex(EvalError, "split_rows"):
            evaluate_predictions(self.preds(binary_rows(10, "train"), "c.csv"), "binary_classification",
                                 "validation", "f1")
        bad = self.dir / "bad.csv"
        bad.write_text("id,y_pred\n1,0\n", encoding="utf-8")
        with self.assertRaisesRegex(EvalError, "needs the columns"):
            evaluate_predictions(bad, "binary_classification", "validation", "f1")

    def test_manifest_checks(self):
        rows = binary_rows(10)
        mrows = [[r["id"], r["y_true"], "validation"] for r in rows] + [["t1", "0", "train"]]
        manifest = self.manifest(mrows)
        ok = evaluate_predictions(self.preds(rows), "binary_classification", "validation", "f1",
                                  manifest_path=manifest, id_column="id", label_column="label")
        self.assertTrue(all(c["status"] == "PASS" for c in ok["checks"]))
        with_train = rows + [{"id": "t1", "split": "validation", "y_true": "0", "y_pred": "0"}]
        with self.assertRaisesRegex(EvalError, "manifest_ids"):
            evaluate_predictions(self.preds(with_train, "d.csv"), "binary_classification", "validation", "f1",
                                 manifest_path=manifest, id_column="id")
        with self.assertRaisesRegex(EvalError, "have no prediction"):
            evaluate_predictions(self.preds(rows[:-1], "e.csv"), "binary_classification", "validation", "f1",
                                 manifest_path=manifest, id_column="id")
        flipped = [dict(r) for r in rows]
        flipped[0]["y_true"] = "1" if flipped[0]["y_true"] == "0" else "0"
        with self.assertRaisesRegex(EvalError, "labels_match"):
            evaluate_predictions(self.preds(flipped, "f.csv"), "binary_classification", "validation", "f1",
                                 manifest_path=manifest, id_column="id", label_column="label")

    def test_test_and_train_splits(self):
        path = self.preds(binary_rows(10, "test", "t"))
        with self.assertRaisesRegex(EvalError, "use_test"):
            evaluate_predictions(path, "binary_classification", "test", "f1")
        with self.assertRaises(EvalError):
            evaluate_predictions(path, "binary_classification", "train", "f1")


class RunTests(Base):
    def test_run_summary_and_stage11_evidence(self):
        folder = self.run_folder()
        summary = evaluate_run(folder, self.preds(binary_rows()), "validation")
        self.assertEqual(summary["files"], ["predictions_validation.csv", "validation_summary.json"])
        raw = (Path(folder) / "predictions_validation.csv").read_bytes()
        self.assertNotIn(b"\r", raw)
        stored = json.loads((Path(folder) / "validation_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(stored["schema"], "aica-eval-summary/1")
        self.assertEqual(stored["primary"]["name"], "f1")
        meta = read_metadata(folder)
        self.assertEqual(meta["status"], "RUNNING")
        self.assertEqual(meta["evaluations"]["validation"]["rows"], 40)
        runs, _ = scan_run_folders([self.dir / "runs"])
        self.assertEqual(len(runs), 1)
        self.assertEqual(runs[0].split, "validation")
        self.assertIn("f1", runs[0].metrics)
        self.assertAlmostEqual(runs[0].metrics["f1"], stored["metrics"]["f1"])
        with self.assertRaisesRegex(EvalError, "already exists"):
            evaluate_run(folder, self.preds(binary_rows(), "again.csv"), "validation")
        evaluate_run(folder, self.preds(binary_rows(), "again2.csv"), "validation", overwrite=True)

    def test_run_state_and_test_split(self):
        planned = self.run_folder(status="PLANNED")
        with self.assertRaisesRegex(EvalError, "PLANNED"):
            evaluate_run(planned, self.preds(binary_rows()), "validation")
        locked = self.run_folder(status="RUNNING")
        with self.assertRaisesRegex(EvalError, "does not allow the test"):
            evaluate_run(locked, self.preds(binary_rows(10, "test", "t"), "t.csv"), "test")
        allowed = self.run_folder(use_test=True)
        path = self.preds(binary_rows(30, "test", "t"), "t2.csv")
        summary = evaluate_run(allowed, path, "test")
        self.assertEqual(summary["evaluation_split"], "test")
        self.assertTrue(read_metadata(allowed)["test_evaluated"])
        self.assertTrue((Path(allowed) / "test_summary.json").is_file())
        with self.assertRaisesRegex(EvalError, "already scored"):
            evaluate_run(allowed, path, "test", overwrite=True)
        runs, _ = scan_run_folders([self.dir / "runs"])
        self.assertTrue(all(r.split != "test" or not r.metrics for r in runs))

    def test_manifest_hash_is_checked(self):
        folder = self.run_folder()
        rows = binary_rows(10)
        manifest = self.dir / "sm.csv"
        manifest.write_text("id,label,split\n" + "".join(f"{r['id']},{r['y_true']},validation\n" for r in rows),
                            encoding="utf-8")
        with self.assertRaisesRegex(EvalError, "planned with"):
            evaluate_run(folder, self.preds(rows), "validation", str(manifest), "id")
        self.assertFalse((Path(folder) / "validation_summary.json").exists())


class CliTests(Base):
    def test_cli(self):
        path = self.preds(binary_rows())
        code, text, _ = cli("evaluate", "--predictions", str(path), "--task", "binary_classification", "--metric",
                            "f1", "--output", str(self.dir / "s.json"))
        self.assertEqual(code, 0, text)
        self.assertIn("roc_auc", text)
        self.assertTrue((self.dir / "s.json").is_file())
        code, _, err = cli("evaluate", "--predictions", str(path), "--task", "binary_classification", "--metric",
                           "f1", "--output", str(self.dir / "s.json"))
        self.assertEqual(code, 2)
        self.assertIn("exists", err)
        folder = self.run_folder()
        code, text, _ = cli("evaluate", "--predictions", str(path), "--run", folder, "--json")
        self.assertEqual(code, 0, text)
        self.assertEqual(json.loads(text)["task_type"], "binary_classification")
        code, _, err = cli("evaluate", "--predictions", str(path))
        self.assertEqual(code, 2)
        self.assertIn("either --run or --task", err)

    def test_write_predictions_refuses_existing(self):
        path = self.preds(binary_rows(5))
        with self.assertRaises(EvalError):
            write_predictions(path, binary_rows(5))


if __name__ == "__main__":
    unittest.main()
