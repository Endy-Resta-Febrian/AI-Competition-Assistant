import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from src.model_recommendation import read_evidence_file
from src.shared_training import (
    ComparisonError,
    collect_runs,
    compare_runs,
    evaluate_run,
    init_run,
    plan_repeats,
    update_run,
    write_comparison,
    write_predictions,
)
from src.shared_training.cli import main
from src.shared_training.contract import example_spec, file_sha256

COUNTER = [0]


def cli(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(list(argv))
    return code, out.getvalue(), err.getvalue()


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.manifest = self.dir / "data.csv"
        self.manifest.write_text("id,label,split\n" + "".join(f"r{i},{i % 2},validation\n" for i in range(40)),
                                 encoding="utf-8")
        self.runs = self.dir / "runs"

    def tearDown(self):
        self.tmp.cleanup()

    def make(self, model, seed, errors, task="binary_classification", status="COMPLETED", manifest=None,
             use_test=False, score=True):
        COUNTER[0] += 1
        spec = example_spec(task, "tabular")
        spec["run_name"] = f"r{COUNTER[0]}"
        spec["model"] = {"kind": "scratch", "name": model, "initialization": "scratch"}
        manifest = manifest or self.manifest
        spec["dataset"] = {"name": "demo", "manifest": str(manifest), "manifest_sha256": file_sha256(manifest)}
        spec["splits"]["seed"] = seed
        if use_test:
            spec["splits"].update({"use_test": True, "final_test_acknowledged": True})
        folder = init_run(spec, self.runs, None, base_dir=self.dir)["folder"]
        update_run(folder, "RUNNING")
        if score:
            rows = []
            for i in range(40):
                if task == "regression":
                    truth = float(i + 1)
                    pred = truth + (1.0 if i < errors else 0.0) * (1 + i % 3)
                    rows.append({"id": f"r{i}", "split": "validation", "y_true": str(truth), "y_pred": str(pred)})
                else:
                    truth = i % 2
                    pred = 1 - truth if i < errors else truth
                    rows.append({"id": f"r{i}", "split": "validation", "y_true": str(truth), "y_pred": str(pred)})
            path = self.dir / f"p{COUNTER[0]}.csv"
            write_predictions(path, rows)
            evaluate_run(folder, path, "validation")
            if use_test:
                trows = [{"id": f"t{i}", "split": "test", "y_true": str(i % 2), "y_pred": str(i % 2)}
                         for i in range(10)]
                tpath = self.dir / f"t{COUNTER[0]}.csv"
                write_predictions(tpath, trows)
                evaluate_run(folder, tpath, "test")
        if status != "RUNNING":
            update_run(folder, status)
        return folder

    def compare(self, **kwargs):
        return compare_runs(collect_runs(self.runs), **kwargs)


class CompareTests(Base):
    def test_repeats_are_grouped_and_ranked(self):
        for seed, errors in ((1, 2), (2, 3), (3, 4)):
            self.make("model_a", seed, errors)
        for seed, errors in ((1, 12), (2, 13), (3, 14)):
            self.make("model_b", seed, errors)
        comparison = self.compare()
        groups = comparison["groups"]
        self.assertEqual([g["model_id"] for g in groups], ["model_a", "model_b"])
        self.assertEqual([g["rank"] for g in groups], [1, 2])
        best = groups[0]
        self.assertEqual(best["primary"]["n"], 3)
        values = list(best["values"].values())
        self.assertAlmostEqual(best["primary"]["mean"], sum(values) / 3)
        mean = sum(values) / 3
        self.assertAlmostEqual(best["primary"]["std"], (sum((v - mean) ** 2 for v in values) / 2) ** 0.5)
        self.assertEqual(comparison["key"]["direction"], "higher")
        self.assertEqual(comparison["best"]["confidence"], "separated")
        self.assertEqual(comparison["best"]["runs"], 3)
        self.assertIn("accuracy", best["metrics_mean"])
        median_seed = sorted(best["values"].items(), key=lambda kv: kv[1])[1][0]
        self.assertTrue(best["representative_run"].endswith(tuple(f for f in [Path(r).name for r in best["runs"]])))
        represented = json.loads((Path(best["representative_run"]) / "run_metadata.json").read_text(encoding="utf-8"))
        self.assertEqual(str(represented["seed"]), median_seed)

    def test_confidence_levels(self):
        for seed, errors in ((1, 5), (2, 9), (3, 7)):
            self.make("model_a", seed, errors)
        for seed, errors in ((1, 6), (2, 8), (3, 10)):
            self.make("model_b", seed, errors)
        self.assertEqual(self.compare()["best"]["confidence"], "within_noise")
        self.tmp2 = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp2.cleanup)
        self.runs = Path(self.tmp2.name) / "runs"
        self.make("model_a", 1, 2)
        self.assertEqual(self.compare()["best"]["confidence"], "only_one_configuration")
        self.make("model_b", 1, 12)
        self.assertEqual(self.compare()["best"]["confidence"], "single_run")

    def test_lower_is_better(self):
        for seed, errors in ((1, 3), (2, 4)):
            self.make("good", seed, errors, "regression")
        for seed, errors in ((1, 30), (2, 31)):
            self.make("bad", seed, errors, "regression")
        comparison = self.compare()
        self.assertEqual(comparison["key"]["primary_metric"], "rmse")
        self.assertEqual(comparison["key"]["direction"], "lower")
        self.assertEqual(comparison["groups"][0]["model_id"], "good")
        self.assertLess(comparison["groups"][0]["primary"]["mean"], comparison["groups"][1]["primary"]["mean"])

    def test_exclusions_and_other_data(self):
        self.make("model_a", 1, 2)
        self.make("model_a", 2, 3)
        self.make("model_b", 1, 9, status="STOPPED")
        self.make("model_b", 2, 9, score=False, status="COMPLETED")
        tampered = self.make("model_c", 1, 4)
        summary = Path(tampered) / "validation_summary.json"
        data = json.loads(summary.read_text(encoding="utf-8"))
        data["metrics"]["f1"] = 0.999
        summary.write_text(json.dumps(data), encoding="utf-8")
        other = self.dir / "other.csv"
        other.write_text("id,label,split\nz1,0,validation\n", encoding="utf-8")
        self.make("model_d", 1, 1, manifest=other)
        comparison = self.compare()
        reasons = " | ".join(e["reason"] for e in comparison["excluded"])
        self.assertIn("STOPPED", reasons)
        self.assertIn("no validation_summary.json", reasons)
        self.assertIn("changed after it was scored", reasons)
        self.assertEqual([g["model_id"] for g in comparison["groups"]], ["model_a"])
        self.assertEqual(len(comparison["other_comparisons"]), 1)
        self.assertTrue(any("other comparison" in w for w in comparison["warnings"]))
        self.assertEqual(self.compare(dataset="nothing")["best"], None)

    def test_scored_test_split_is_warned(self):
        self.make("model_a", 1, 2, use_test=True)
        self.make("model_a", 2, 3)
        comparison = self.compare()
        self.assertEqual(len(comparison["groups"][0]["test_scored"]), 1)
        self.assertTrue(any("test split was already scored" in w for w in comparison["warnings"]))


class WriteTests(Base):
    def test_files_and_stage11_evidence(self):
        for seed, errors in ((1, 2), (2, 4)):
            self.make("model_a", seed, errors)
        self.make("model_b", 1, 14)
        comparison = self.compare()
        out = self.dir / "cmp"
        written = write_comparison(comparison, out)
        self.assertEqual(sorted(Path(w).name for w in written),
                         ["best_run.json", "comparison.json", "comparison.md", "comparison_evidence.csv"])
        best = json.loads((out / "best_run.json").read_text(encoding="utf-8"))
        self.assertEqual(best["schema"], "aica-best-run/1")
        self.assertEqual(best["model_id"], "model_a")
        self.assertEqual(best["selected_on"], "validation split only")
        self.assertNotIn(b"\r", (out / "comparison_evidence.csv").read_bytes())
        runs = read_evidence_file(out / "comparison_evidence.csv")
        by_model = {r.model: r for r in runs}
        self.assertAlmostEqual(by_model["model_a"].metrics["f1"], comparison["groups"][0]["primary"]["mean"])
        self.assertEqual(by_model["model_a"].split, "validation")
        self.assertIs(by_model["model_a"].pretrained, False)
        self.assertIn("Best: **model_a**", (out / "comparison.md").read_text(encoding="utf-8"))
        with self.assertRaises(ComparisonError):
            write_comparison(comparison, out)
        with self.assertRaises(ComparisonError):
            write_comparison(compare_runs([]), self.dir / "empty")


class RepeatTests(Base):
    def test_repeat_specs_and_folders(self):
        folder = self.make("model_a", 1, 2)
        out = self.dir / "specs"
        result = plan_repeats(folder, [2, 3], out, self.runs, None, self.dir)
        self.assertEqual(len(result["run_folders"]), 2)
        self.assertEqual(sorted(p.name for p in out.iterdir()), sorted(f"{s['run_name']}.json"
                                                                       for s in result["specs"]))
        base = json.loads((Path(folder) / "run_spec.json").read_text(encoding="utf-8"))["spec"]
        for spec in result["specs"]:
            self.assertEqual(spec["model"], base["model"])
            self.assertTrue(spec["run_name"].endswith(f"_s{spec['splits']['seed']}"))
        from src.shared_training.comparison import config_identity
        self.assertEqual({config_identity(s) for s in result["specs"]}, {config_identity(base)})
        with self.assertRaisesRegex(ComparisonError, "already used"):
            plan_repeats(folder, [3, 4], None, self.runs, None, self.dir)
        with self.assertRaisesRegex(ComparisonError, "already used"):
            plan_repeats(folder, [1], None, None, None, self.dir)
        with self.assertRaises(ComparisonError):
            plan_repeats(folder, [5, 5], None, None, None, self.dir)
        with self.assertRaises(ComparisonError):
            plan_repeats(folder, [], None, None, None, self.dir)
        with self.assertRaisesRegex(ComparisonError, "new or empty"):
            plan_repeats(folder, [6], out, None, None, self.dir)

    def test_cli(self):
        for seed, errors in ((1, 2), (2, 3)):
            self.make("model_a", seed, errors)
        self.make("model_b", 1, 15)
        out = self.dir / "cli_out"
        code, text, _ = cli("compare", "--runs-root", str(self.runs), "--output-dir", str(out))
        self.assertEqual(code, 0, text)
        self.assertIn("model_a", text)
        self.assertTrue((out / "best_run.json").is_file())
        code, text, _ = cli("compare", "--runs-root", str(self.runs), "--json")
        self.assertEqual(json.loads(text)["best"]["model_id"], "model_a")
        code, _, _ = cli("compare", "--runs-root", str(self.runs), "--dataset", "nope")
        self.assertEqual(code, 2)
        folder = next(Path(self.runs).rglob("run_spec.json")).parent
        code, text, err = cli("repeat", "--run", str(folder), "--seeds", "7,8", "--output-dir", str(self.dir / "rs"))
        self.assertEqual(code, 0, text + err)
        self.assertIn("spec:", text)
        code, _, err = cli("repeat", "--run", str(folder), "--seeds", "a,b")
        self.assertEqual(code, 2)
        self.assertIn("seeds must look like", err)


if __name__ == "__main__":
    unittest.main()
