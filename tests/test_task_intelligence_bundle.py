"""Saved models of every training mode: core-3 notebook, cv run folder and CatBoost refit."""
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path

import numpy as np
import pandas as pd

from src.task_intelligence import cv_blend, modeling, pipeline_core as core
from src.task_intelligence.cli import format_report
from src.task_intelligence.notebook import notebook_cross_source, write_bundle
from src.task_intelligence.pipeline import understand_task
from tests.test_task_intelligence_schema import make_competition

HAS_XGB = importlib.util.find_spec("xgboost") is not None
SMALL = dict(rounds=12, patience=5, threads=1, leaves=7, min_leaf=5)


def make_scan_competition(root):
    """``make_competition`` with the scan columns and the month column that the core-3 features read."""
    make_competition(root, 180, 60)
    for split in ("train", "test"):
        path = root / split / "scan_events.csv"
        scans = pd.read_csv(path).rename(columns={"gap": "gap_hours"})
        scans["scan_quality"] = 1.0 + np.arange(len(scans)) % 5
        scans.to_csv(path, index=False)
        path = root / split / "orders.csv"
        orders = pd.read_csv(path)
        orders["ship_month"] = 1 + np.arange(len(orders)) % 12
        orders["ship_hour"] = np.arange(len(orders)) % 24
        orders.to_csv(path, index=False)
    return root


class BundleBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="aica_bundle_"))
        cls.root = make_scan_competition(cls.tmp / "comp")
        cls.out = cls.tmp / "task"
        understand_task(cls.root, None, cls.out, client=None)
        spec_path = cls.out / "competition_spec.json"
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        spec["evaluation_metric"] = "macro_f1"
        spec_path.write_text(json.dumps(spec), encoding="utf-8")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def run_bundle(self, run_dir, name, retrain=False):
        """Run the notebook code outside this repository; returns (bundle folder, submission, stdout)."""
        bundle = self.tmp / name
        write_bundle(run_dir, bundle)
        nb = json.loads((bundle / "inference.ipynb").read_text(encoding="utf-8"))
        code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
        code = code.replace('DATA_DIR = r"."', f'DATA_DIR = r"{self.root}"')
        if retrain:
            code = code.replace("RETRAIN = False  ", "RETRAIN = True  ")
        (bundle / "run_notebook.py").write_text(code, encoding="utf-8")
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        proc = subprocess.run([sys.executable, "-I", "run_notebook.py"], cwd=bundle, capture_output=True, text=True, env=env)
        self.assertEqual(proc.returncode, 0, proc.stderr[-1500:])
        return bundle, pd.read_csv(bundle / "submission.csv"), proc.stdout

    def assert_reproduced(self, run_dir, name):
        expected = pd.read_csv(Path(run_dir) / "submission.csv")
        out_csv = self.tmp / f"{name}.csv"
        modeling.predict(run_dir, self.root, out_csv)
        pd.testing.assert_frame_equal(pd.read_csv(out_csv), expected)
        bundle, sub, stdout = self.run_bundle(run_dir, name)
        self.assertIn("nothing is trained", stdout)
        pd.testing.assert_frame_equal(sub, expected)
        return bundle


class Core3NotebookTests(BundleBase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.run_dir = modeling.train_run(cls.out, feature_set="core-3", **SMALL)["run_dir"]

    def test_core3_notebook_runs_without_the_repository(self):
        columns = json.loads((Path(self.run_dir) / "model_meta.json").read_text(encoding="utf-8"))["feature_columns"]
        self.assertTrue(any(c.startswith("cx_") for c in columns))
        self.assertTrue(any(c.startswith("cx_hub_mean_xg_") for c in columns))      # the scan pivot is exercised
        self.assert_reproduced(self.run_dir, "core3")

    def test_core3_retrain_keeps_the_saved_model(self):
        bundle, sub, stdout = self.run_bundle(self.run_dir, "core3_retrain", retrain=True)
        self.assertIn("retrained;", stdout)
        self.assertEqual(len(sub), 60)
        for name in ("model.txt", "encoders.joblib", "model_meta.json"):
            self.assertEqual((bundle / name).read_bytes(), (Path(self.run_dir) / name).read_bytes())
            self.assertTrue((bundle / "retrained" / name).is_file())

    def test_a_new_repository_import_is_refused(self):
        with self.assertRaises(RuntimeError):
            notebook_cross_source("import numpy as np\n")
        with self.assertRaises(RuntimeError):
            notebook_cross_source("from src.task_intelligence.pipeline_core import duck_event_sums, table_path, use_duckdb\n"
                                  "from src.task_intelligence import schema\n")


class CvRunTests(BundleBase):
    def cv(self, **kw):
        messages = []
        args = dict(folds=2, rounds=12, patience=5, threads=1, leaves=7, min_leaf=5, progress=messages.append)
        return cv_blend.run_cv(self.out, **{**args, **kw}), messages

    def test_cv_run_predicts_without_training(self):
        r, _ = self.cv(models=("lgbm", "catboost"), cat_iters=8)
        run = Path(r["run_dir"])
        meta = json.loads((run / "model_meta.json").read_text(encoding="utf-8"))
        self.assertAlmostEqual(sum(m["weight"] for m in meta["models"]), 1.0)
        self.assertIn("macro_f1", format_report(run))
        _, proba = core.predict_run(str(run), str(self.root))
        blend = sum(w * np.load(run / f"test_{m}.npy") for m, w in r["weights"].items())
        np.testing.assert_allclose(proba, blend, atol=1e-5)
        self.assert_reproduced(run, "cv")

    def test_catboost_folds(self):
        r, _ = self.cv(models=("catboost",), cat_iters=8, feature_set="core-1")
        self.assert_reproduced(r["run_dir"], "cv_cat")
        _, sub, stdout = self.run_bundle(r["run_dir"], "cv_cat_retrain", retrain=True)
        self.assertIn("retrained;", stdout)
        self.assertEqual(len(sub), 60)

    @unittest.skipUnless(HAS_XGB, "xgboost is optional")
    def test_xgboost_folds(self):
        r, _ = self.cv(models=("xgb",), xgb_rounds=12)
        run = Path(r["run_dir"])
        _, proba = core.predict_run(str(run), str(self.root))
        np.testing.assert_allclose(proba, np.load(run / "test_xgb.npy"), atol=1e-5)
        bundle = self.assert_reproduced(run, "cv_xgb")
        self.assertIn("xgboost==", (bundle / "requirements.txt").read_text(encoding="utf-8"))

    def test_resume_trains_only_folds_without_a_saved_model(self):
        self.cv(seed=7)
        _, again = self.cv(seed=7)
        self.assertEqual(sum("done earlier" in m for m in again), 2)
        settings = [p for p in (self.out / "cv_cache").glob("*/settings.json")
                    if json.loads(p.read_text(encoding="utf-8"))["seed"] == 7]
        next(settings[0].parent.glob("fold0_lgbm_*.txt")).unlink()      # as left by a version that kept no models
        r, partial = self.cv(seed=7)
        self.assertEqual(sum("done earlier" in m for m in partial), 1)
        self.assertEqual(sum("without a saved model" in m for m in partial), 1)
        self.assertTrue((Path(r["run_dir"]) / "model_lgbm_fold0.txt").is_file())


class CatBoostRefitTests(BundleBase):
    def test_refit_uses_all_rows_and_keeps_the_holdout_score(self):
        rng = np.random.RandomState(0)
        X = pd.DataFrame({"a": rng.rand(200), "c": rng.choice(["u", "v"], 200)})
        y = (X["a"] > 0.5).astype(int).to_numpy()
        tr, va = np.arange(150), np.arange(150, 200)
        X.loc[va, "c"] = "only_in_holdout"
        args = (X, y, ["c"], tr, va, np.ones(2), 20)
        plain, p1, it1 = core.train_catboost(*args, threads=1)
        full, p2, it2 = core.train_catboost(*args, threads=1, refit=True)
        np.testing.assert_allclose(p1, p2)
        self.assertEqual(it2, max(1, int(it1 * 1.1)))
        self.assertEqual(full.tree_count_, it2)
        self.assertFalse(np.allclose(plain.predict_proba(X), full.predict_proba(X)))

    def test_train_run_passes_refit_on(self):
        r = modeling.train_run(self.out, refit=True, catboost_iters=20, **SMALL)
        run = Path(r["run_dir"])
        import joblib
        meta = json.loads((run / "model_meta.json").read_text(encoding="utf-8"))
        entry = meta["models"][-1]
        self.assertEqual(entry["kind"], "catboost")
        self.assertEqual(joblib.load(run / entry["file"]).tree_count_, entry["best_iteration"])
        with unittest.mock.patch.object(core, "train_catboost", side_effect=RuntimeError("stop")) as spy:
            with self.assertRaises(RuntimeError):
                modeling.train_run(self.out, refit=True, catboost_iters=20, **SMALL)
        self.assertTrue(spy.call_args.kwargs["refit"])


if __name__ == "__main__":
    unittest.main()
