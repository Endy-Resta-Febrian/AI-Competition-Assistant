"""Phase 19.4: encoders, training from an understand folder, prediction without retraining, notebook bundle."""

import contextlib
import io
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.task_intelligence import cv_blend, modeling, pipeline_core as core
from src.task_intelligence.cli import main as task_main
from src.task_intelligence.notebook import build_notebook, write_bundle
from src.task_intelligence.pipeline import understand_task
from tests.test_task_intelligence_schema import make_competition

CONTEXT = "# Evaluation\nScored with Macro F1-score. Predict status for each order_id.\n# Rules\nLLM and AutoML must not be used.\n"
TINY = dict(rounds=25, patience=10, threads=1, leaves=7, min_leaf=5)


def quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.mkdtemp(prefix="aica_p194_")
        cls.tmp = Path(cls._tmp)
        cls.root = make_competition(cls.tmp / "comp", n_train=300, n_test=90)
        ctx = cls.tmp / "ctx.md"
        ctx.write_text(CONTEXT, encoding="utf-8")
        cls.out = cls.tmp / "understand"
        understand_task(cls.root, [ctx], cls.out, client=None, name="Toy")
        cls.result = modeling.train_run(cls.out, **TINY)
        cls.run_dir = Path(cls.result["run_dir"])

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls._tmp, ignore_errors=True)


class TrainTests(Base):
    def test_run_folder_and_metadata(self):
        for name in ("model.txt", "encoders.joblib", "model_meta.json", "submission.csv", "valid_report.json",
                     "feature_importance.csv"):
            self.assertTrue((self.run_dir / name).is_file(), name)
        meta = json.loads((self.run_dir / "model_meta.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["classes"], ["late", "lost", "normal"])
        self.assertEqual(meta["config"]["main_table"], "orders")
        self.assertEqual(meta["config"]["target_column"], "status")
        self.assertEqual(len(meta["class_multipliers"]), 3)
        self.assertIn("customer_id", meta["target_encoding_keys"])
        self.assertTrue((self.out / "run_config.json").is_file())

    def test_submission_follows_sample_submission(self):
        sub = pd.read_csv(self.run_dir / "submission.csv")
        sample = pd.read_csv(self.root / "sample_submission.csv")
        self.assertEqual(list(sub.columns), ["order_id", "status"])
        self.assertEqual(list(sub["order_id"]), list(sample["order_id"]))
        self.assertTrue(set(sub["status"]) <= {"late", "lost", "normal"})

    def test_predict_from_saved_model_equals_training_submission(self):
        out_csv = self.tmp / "pred.csv"
        r = quiet(modeling.predict, self.run_dir, self.root, out_csv)
        self.assertEqual(r["rows"], 90)
        self.assertTrue(pd.read_csv(out_csv).equals(pd.read_csv(self.run_dir / "submission.csv")))

    def test_data_folder_can_move(self):
        moved = self.tmp / "moved"
        shutil.copytree(self.root, moved)
        out_csv = self.tmp / "pred_moved.csv"
        quiet(modeling.predict, self.run_dir, moved, out_csv)
        self.assertTrue(pd.read_csv(out_csv).equals(pd.read_csv(self.run_dir / "submission.csv")))

    def test_no_language_model_in_the_pipeline(self):
        source = Path(core.__file__).read_text(encoding="utf-8")
        for word in ("router", "lm_studio", "LMStudio", "openai", "urlopen", "requests"):
            self.assertNotIn(word, source)

    def test_missing_inputs_and_target(self):
        with self.assertRaises(FileNotFoundError):
            modeling.make_config(self.tmp / "nowhere")
        bad = self.tmp / "no_target"
        shutil.copytree(self.out, bad, ignore=shutil.ignore_patterns("runs", "cache"))
        spec = json.loads((bad / "competition_spec.json").read_text(encoding="utf-8"))
        spec["target_column"] = None
        (bad / "competition_spec.json").write_text(json.dumps(spec), encoding="utf-8")
        with self.assertRaises(ValueError):
            modeling.make_config(bad)


class FeatureCacheTests(Base):
    def test_changed_data_is_not_served_from_the_cache(self):
        root, out = self.tmp / "data2", self.tmp / "out2"
        shutil.copytree(self.root, root)
        shutil.copytree(self.out, out, ignore=shutil.ignore_patterns("runs", "cache"))
        cfg, spec = modeling.make_config(out, root)
        load = lambda: cv_blend.load_frames(out, cfg, spec, None, "core-1", False, core.CHUNK_ROWS, core.BLOCK_IDS,
                                            0.0, said.append)[0]
        said = []
        first = load()
        said.clear()
        pd.testing.assert_frame_equal(first, load())
        self.assertTrue(any("using cached features" in s for s in said))
        before = modeling.data_fingerprint(cfg)
        path = Path(core.table_path(cfg, cfg["main_table"], "train"))
        table = pd.read_csv(path)
        table.loc[0, "status"] = "lost" if table.loc[0, "status"] != "lost" else "late"
        table.to_csv(path, index=False)
        self.assertNotEqual(before, modeling.data_fingerprint(cfg))
        said.clear()
        self.assertEqual(load().loc[0, "status"], table.loc[0, "status"])
        self.assertFalse(any("using cached features" in s for s in said))


class EncoderTests(Base):
    def setUp(self):
        self.cfg, _ = modeling.make_config(self.out)
        self.train, rep = core.build_frame(self.cfg, "train")
        self.test, _ = core.build_frame(self.cfg, "test", levels=rep["levels"])
        self.classes = ["late", "lost", "normal"]
        self.y = self.train["status"].map({c: i for i, c in enumerate(self.classes)}).to_numpy()

    def test_oof_target_encoding_does_not_use_own_label(self):
        # a key that is unique per row can never be seen in the other folds: its encoding is the prior
        self.train["unique_key"] = [f"u{i}" for i in range(len(self.train))]
        self.test["unique_key"] = [f"t{i}" for i in range(len(self.test))]
        Xtr, Xte, enc = core.fit_encoders(self.train, self.test, self.y, self.classes, self.cfg, te_keys=["unique_key"])
        cols = [f"te_unique_key_{j}" for j in range(3)]
        np.testing.assert_allclose(Xtr[cols].to_numpy(), np.tile(enc["prior"], (len(Xtr), 1)), atol=1e-6)
        np.testing.assert_allclose(Xte[cols].to_numpy(), np.tile(enc["prior"], (len(Xte), 1)), atol=1e-6)

    def test_apply_matches_fit_for_test_and_handles_unseen_values(self):
        _, Xte, enc = core.fit_encoders(self.train, self.test, self.y, self.classes, self.cfg)
        again = core.apply_encoders(self.test, enc)
        def plain(df):      # categories compared by value (the string dtype flavour differs, the codes do not)
            return df.reset_index(drop=True).apply(lambda c: c.astype(str) if str(c.dtype) == "category" else c)
        pd.testing.assert_frame_equal(plain(again), plain(Xte), check_dtype=False)
        odd = self.test.head(3).copy()
        odd["customer_id"] = "CUS-NEW-1"
        odd["hub_id"] = "HUB-NEW"
        X = core.apply_encoders(odd, enc)
        self.assertTrue((X["customer_id_freq"] == 0).all())
        self.assertTrue((X["te_customer_id_n"] == 0).all())
        np.testing.assert_allclose(X[[f"te_customer_id_{j}" for j in range(3)]].to_numpy(),
                                   np.tile(enc["prior"], (3, 1)), atol=1e-6)
        self.assertEqual(list(X.columns), enc["feature_columns"])

    def test_identifiers_with_many_levels_are_not_model_features(self):
        frame = pd.DataFrame({"order_id": [f"O{i}" for i in range(2400)], "status": ["a", "b"] * 1200,
                              "big": [f"v{i}" for i in range(2400)], "small": ["x", "y", "z"] * 800})
        cfg = {"id_column": "order_id", "target_column": "status", "fk_columns": ["big"]}
        y = np.array([0, 1] * 1200)
        Xtr, Xte, enc = core.fit_encoders(frame, frame.drop(columns=["status"]).copy(), y, ["a", "b"], cfg)
        self.assertNotIn("big", enc["feature_columns"])
        self.assertIn("big_freq", enc["feature_columns"])
        self.assertIn("small", enc["feature_columns"])

    def test_multiplier_search_improves_macro_f1(self):
        proba = np.array([[0.5, 0.4, 0.1]] * 6 + [[0.45, 0.5, 0.05]] * 4)
        y = np.array([0] * 3 + [1] * 3 + [1] * 4)
        w, best = core.tune_class_multipliers(proba, y)
        self.assertGreaterEqual(best, core.macro_f1(y, proba.argmax(1), 3))
        self.assertEqual(len(w), 3)


class NotebookTests(Base):
    def test_notebook_content(self):
        meta = json.loads((self.run_dir / "model_meta.json").read_text(encoding="utf-8"))
        nb = build_notebook(meta, {}, Path(core.__file__).read_text(encoding="utf-8"))
        text = json.dumps(nb)
        self.assertEqual(nb["nbformat"], 4)
        self.assertIn("RETRAIN = False", text)
        self.assertIn("def build_frame", text)
        self.assertIn("def fit_encoders", text)
        self.assertIn("def train_lgbm", text)
        self.assertIn("No language model", text)
        self.assertIn("`late`", text)
        self.assertEqual(sum(c["cell_type"] == "code" for c in nb["cells"]), 6)

    def test_bundle_runs_without_retraining(self):
        bundle = self.tmp / "bundle"
        r = write_bundle(self.run_dir, bundle)
        for name in ("model.txt", "encoders.joblib", "model_meta.json", "inference.ipynb", "requirements.txt", "README.txt"):
            self.assertTrue((bundle / name).is_file(), name)
        self.assertFalse(r["executed"])
        nb = json.loads((bundle / "inference.ipynb").read_text(encoding="utf-8"))
        code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
        code = code.replace('DATA_DIR = r"."', f'DATA_DIR = r"{self.root}"')
        self.assertIn("RETRAIN = False", code)
        (bundle / "run_notebook.py").write_text(code, encoding="utf-8")
        before = (bundle / "model.txt").read_bytes()
        proc = subprocess.run([sys.executable, "-I", "run_notebook.py"], cwd=bundle, capture_output=True, text=True,
                              env={"PYTHONPATH": ""} | {k: v for k, v in __import__("os").environ.items() if k != "PYTHONPATH"})
        self.assertEqual(proc.returncode, 0, proc.stderr[-800:])
        self.assertIn("nothing is trained", proc.stdout)
        self.assertEqual((bundle / "model.txt").read_bytes(), before)
        self.assertTrue(pd.read_csv(bundle / "submission.csv").equals(pd.read_csv(self.run_dir / "submission.csv")))


class CliTests(Base):
    def test_train_predict_notebook_commands(self):
        out_csv = self.tmp / "cli_pred.csv"
        bundle = self.tmp / "cli_bundle"
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(task_main(["train", "--out", str(self.out), "--rounds", "20", "--patience", "5", "--threads", "1",
                                        "--leaves", "7", "--min-leaf", "5"]), 0)
            self.assertEqual(task_main(["predict", "--run", str(self.run_dir), "--data", str(self.root), "--out", str(out_csv)]), 0)
            self.assertEqual(task_main(["notebook", "--run", str(self.run_dir), "--out", str(bundle)]), 0)
        text = buf.getvalue()
        self.assertIn("macro F1", text)
        self.assertIn("written", text)
        self.assertTrue((bundle / "inference.ipynb").is_file())
        self.assertEqual(len(pd.read_csv(out_csv)), 90)
        self.assertGreaterEqual(len(list((self.out / "runs").glob("run_*"))), 2)


if __name__ == "__main__":
    unittest.main()
