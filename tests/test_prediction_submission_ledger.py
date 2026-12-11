import contextlib
import io
import json
import os
import unittest
from datetime import datetime, timezone
from pathlib import Path

from src.prediction_submission import (
    BlendError,
    LedgerError,
    build_submission_file,
    check_prediction_folder,
    create_blend,
    execute_prediction,
    ledger_summary,
    plan_blend,
    read_ledger,
    read_test_predictions,
    record_event,
    record_prepared,
    validate_submission,
    verify_ledger,
)
from src.prediction_submission.blend import _blend, _validation_score, check_blend_folder, compute_weights
from src.prediction_submission.cli import main
from tests.test_prediction_submission_mapping import MapBase


def second_loader(ctx):
    def predict_batch(rows):
        out = []
        for r in rows:
            p1 = 0.7 if int(r["id"][1:]) % 2 else 0.3
            out.append({"id": r["id"], "y_pred": "1" if p1 > 0.5 else "0", "probs": {"0": 1 - p1, "1": p1}})
        return out
    return predict_batch


class BlendBase(MapBase):
    def second(self, name="other"):
        run, self.run = self.run, self.make_run()
        try:
            created = self.new_prediction(name=name)
        finally:
            self.run = run
        folder = Path(created["folder"])
        self.assertEqual(execute_prediction(folder, second_loader, base_dir=self.dir)["status"], "COMPLETED")
        return folder

    def probs(self, folder):
        _, rows = read_test_predictions(Path(folder) / "test_predictions.csv")
        return {r["id"]: float(r["prob_1"]) for r in rows}


class BlendTests(BlendBase):
    def test_equal_blend_is_a_normal_prediction(self):
        other = self.second()
        plan, _ = plan_blend([self.folder, other])
        self.assertTrue(plan["ok"], plan["checks"])
        self.assertEqual(plan["weights"], [0.5, 0.5])
        found = {c["check"]: c for c in plan["checks"]}
        self.assertEqual(found["validation"]["status"], "WARN")              # identical runs: no gain
        self.assertFalse(plan["validation"]["improves_on_best_single"])
        made = create_blend([self.folder, other], "blend1", self.dir / "preds", base_dir=self.dir)
        self.assertEqual(made["outcome"]["status"], "COMPLETED", made["outcome"])
        blended = Path(made["folder"])
        self.assertEqual(check_prediction_folder(blended), [])
        self.assertEqual(check_blend_folder(blended), [])
        probs = self.probs(blended)
        self.assertAlmostEqual(probs["t1"], 0.8)
        self.assertAlmostEqual(probs["t0"], 0.2)
        _, rows = read_test_predictions(blended / "test_predictions.csv")
        self.assertEqual({r["id"]: r["y_pred"] for r in rows}["t1"], "1")
        meta = json.loads((blended / "predict_metadata.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["model_id"], "blend")
        self.assertEqual(meta["blend"]["method"], "equal")
        self.assertEqual(meta["validation_primary"]["name"], "f1")
        self.assertEqual(len(meta["blend"]["components"]), 2)

    def test_the_blend_goes_through_mapping_validation_and_ledger(self):
        other = self.second()
        blended = Path(create_blend([self.folder, other], "blend1", self.dir / "preds", base_dir=self.dir)["folder"])
        spec = self.mspec()
        directory = Path(build_submission_file(spec, blended, self.dir)["path"]).parent
        report = validate_submission(directory, self.dir)
        self.assertTrue(report["ready"], report["checks"])
        ledger = self.dir / "ledger" / "ledger.jsonl"
        entry = record_prepared(ledger, directory, self.dir)
        self.assertEqual(entry["blend"], "equal")
        self.assertEqual(entry["model_id"], "blend")

    def test_explicit_and_score_weights(self):
        other = self.second()
        made = create_blend([self.folder, other], "w31", self.dir / "preds", "explicit", [3, 1], base_dir=self.dir)
        self.assertAlmostEqual(self.probs(made["folder"])["t1"], 0.75 * 0.9 + 0.25 * 0.7)
        plan, components = plan_blend([self.folder, other], "score")
        self.assertEqual(plan["weights"], [0.5, 0.5])                        # equal validation scores
        self.assertEqual(compute_weights(components, "equal"), [0.5, 0.5])
        lower = [{"primary": {"value": 0.2, "direction": "lower"}}, {"primary": {"value": 0.4, "direction": "lower"}}]
        w = compute_weights(lower, "score")
        self.assertAlmostEqual(w[0], 2 / 3)
        higher = [{"primary": {"value": 0.9, "direction": "higher"}}, {"primary": {"value": 0.3, "direction": "higher"}}]
        self.assertAlmostEqual(compute_weights(higher, "score")[0], 0.75)
        for bad in ([], [1], [1, -1], [0, 0], [1, "x"], [float("nan"), 1]):
            with self.assertRaises(BlendError):
                compute_weights(higher, "explicit", bad)
        with self.assertRaises(BlendError):
            compute_weights([{"primary": {"value": 0, "direction": "higher"}}] * 2, "score")
        with self.assertRaises(BlendError):
            compute_weights(higher, "median")

    def test_refusals(self):
        other = self.second()
        plan, _ = plan_blend([self.folder])
        self.assertFalse(plan["ok"])
        twice, _ = plan_blend([self.folder, self.folder])
        self.assertIn("twice", twice["checks"][0]["detail"])
        with self.assertRaises(BlendError):
            create_blend([self.folder], "x", self.dir / "preds", base_dir=self.dir)
        planned = Path(self.new_prediction(name="planned")["folder"])
        with self.assertRaises(BlendError):
            plan_blend([self.folder, planned])
        with self.assertRaises(BlendError):
            plan_blend([self.folder, self.dir / "nope"])
        bad, _ = plan_blend([self.folder, other], "explicit", [1])
        self.assertFalse(bad["ok"])
        self.assertEqual(bad["checks"][-1]["check"], "weights")

    def test_unscored_blend_is_refused_unless_allowed(self):
        other = self.second()
        run = json.loads((other / "predict_metadata.json").read_text(encoding="utf-8"))["source_run"]
        (Path(run) / "predictions_validation.csv").unlink()
        plan, _ = plan_blend([self.folder, other])
        self.assertFalse(plan["validation"]["available"])
        with self.assertRaises(BlendError) as caught:
            create_blend([self.folder, other], "u", self.dir / "preds", base_dir=self.dir)
        self.assertIn("cannot be scored", str(caught.exception))
        made = create_blend([self.folder, other], "u", self.dir / "preds", base_dir=self.dir, allow_unscored=True)
        self.assertEqual(made["outcome"]["status"], "COMPLETED")
        meta = json.loads((Path(made["folder"]) / "predict_metadata.json").read_text(encoding="utf-8"))
        self.assertIsNone(meta["validation_primary"])

    def test_a_changed_component_is_noticed(self):
        other = self.second()
        blended = Path(create_blend([self.folder, other], "b", self.dir / "preds", base_dir=self.dir)["folder"])
        file = other / "test_predictions.csv"
        file.write_bytes(file.read_bytes().replace(b"t2,", b"t2,"))
        self.assertEqual(check_blend_folder(blended), [])
        data = json.loads((blended / "blend.json").read_text(encoding="utf-8"))
        data["weights"] = [0.9, 0.1]
        (blended / "blend.json").write_text(json.dumps(data), encoding="utf-8")
        self.assertIn("differs from the prediction metadata", check_blend_folder(blended)[0])
        self.assertTrue(check_blend_folder(self.dir))

    def test_blend_arithmetic_and_validation_gain(self):
        labels = ["0", "1"]
        a = {"x": {"id": "x", "prob_0": "0.1", "prob_1": "0.9", "y_pred": "1"}}
        b = {"x": {"id": "x", "prob_0": "0.6", "prob_1": "0.4", "y_pred": "0"}}
        out = _blend("binary_classification", labels, "1", [a, b], [0.5, 0.5])
        self.assertEqual(out["x"]["y_pred"], "1")
        self.assertAlmostEqual(out["x"]["probs"]["1"], 0.65)
        tie = _blend("binary_classification", labels, "1", [a, b], [0.0, 1.0])
        self.assertEqual(tie["x"]["y_pred"], "0")
        multi = {"y": {"id": "y", "prob_a": "0.2", "prob_b": "0.5", "prob_c": "0.3"}}
        self.assertEqual(_blend("multiclass_classification", ["a", "b", "c"], None, [multi, multi], [0.5, 0.5])["y"]
                         ["y_pred"], "b")
        reg = _blend("regression", [], None, [{"r": {"y_pred": "2"}}, {"r": {"y_pred": "4"}}], [0.25, 0.75])
        self.assertEqual(float(reg["r"]["y_pred"]), 3.5)
        columns = ["id", "split", "y_true", "y_pred", "prob_0", "prob_1"]

        def rows(strong_right):
            out = []
            for i in range(20):
                truth = i % 2
                right = strong_right(i)
                p1 = (0.9 if truth else 0.1) if right else (0.4 if truth else 0.6)
                out.append({"id": f"v{i}", "split": "validation", "y_true": str(truth), "y_pred": "1" if p1 >= 0.5 else "0",
                            "prob_0": str(1 - p1), "prob_1": str(p1)})
            return out

        primary = {"name": "accuracy", "value": 0.7, "direction": "higher"}
        components = [{"folder": "A", "primary": primary, "positive_label": "1", "validation": (columns, rows(lambda i: i < 14))},
                      {"folder": "B", "primary": primary, "positive_label": "1", "validation": (columns, rows(lambda i: i >= 6))}]
        result = _validation_score(components, [0.5, 0.5], "binary_classification", labels)
        self.assertTrue(result["available"], result)
        self.assertEqual(result["value"], 1.0)
        self.assertTrue(result["improves_on_best_single"])
        components[1]["validation"] = (columns, rows(lambda i: i >= 6)[:10])
        self.assertIn("different rows", _validation_score(components, [0.5, 0.5], "binary_classification", labels)["reason"])
        components[1]["validation"] = None
        self.assertIn("no validation predictions", _validation_score(components, [0.5, 0.5], "binary_classification",
                                                                      labels)["reason"])


class LedgerTests(MapBase):
    def submission(self, name="sub1"):
        return Path(build_submission_file(self.mspec(name=name), self.folder, self.dir)["path"]).parent

    def test_prepared_needs_a_current_ready_validation(self):
        directory = self.submission()
        ledger = self.dir / "led" / "ledger.jsonl"
        with self.assertRaises(LedgerError) as caught:
            record_prepared(ledger, directory, self.dir)
        self.assertIn("not validated yet", str(caught.exception))
        validate_submission(directory, self.dir)
        entry = record_prepared(ledger, directory, self.dir, now=datetime(2026, 12, 11, tzinfo=timezone.utc))
        self.assertEqual((entry["seq"], entry["event"], entry["source"]), (1, "prepared", "tool"))
        self.assertEqual(entry["validation_primary"]["name"], "f1")
        with self.assertRaises(LedgerError):
            record_prepared(ledger, directory, self.dir)
        (directory / "sample_submission.csv").write_text("id,Survived\n", encoding="utf-8")
        self.assertFalse(validate_submission(directory, self.dir)["ready"])

    def test_events_and_their_order(self):
        directory = self.submission()
        validate_submission(directory, self.dir)
        ledger = self.dir / "ledger.jsonl"
        sha = record_prepared(ledger, directory, self.dir)["submission_sha256"]
        with self.assertRaises(LedgerError):
            record_event(ledger, sha, "scored", public_score=0.8)               # not submitted yet
        with self.assertRaises(LedgerError):
            record_event(ledger, "0" * 64, "submitted")                         # never prepared
        with self.assertRaises(LedgerError):
            record_event(ledger, sha, "prepared")
        with self.assertRaises(LedgerError):
            record_event(ledger, sha, "submitted", public_score=0.5)
        with self.assertRaises(LedgerError):
            record_event(ledger, sha, "note", note="x" * 2000)
        record_event(ledger, sha, "submitted", note="competition X, day 1")
        with self.assertRaises(LedgerError):
            record_event(ledger, sha, "submitted")
        for bad in (None, float("nan"), True, "0.8"):
            with self.assertRaises(LedgerError):
                record_event(ledger, sha, "scored", public_score=bad)
        record_event(ledger, sha, "scored", public_score=0.81, metric="f1")
        record_event(ledger, sha, "scored", public_score=0.79, metric="f1")
        record_event(ledger, sha, "note", note="looks fine")
        summary = ledger_summary(ledger)
        self.assertTrue(summary["ok"])
        row = summary["submissions"][0]
        self.assertEqual((row["state"], row["notes"], [s["score"] for s in row["public_scores"]]),
                         ("scored", 1, [0.81, 0.79]))
        entries, problems = read_ledger(ledger)
        self.assertEqual((len(entries), problems), (5, []))
        self.assertEqual(entries[2]["source"], "user_reported")

    def test_the_chain_notices_edits_removals_and_reordering(self):
        directory = self.submission()
        validate_submission(directory, self.dir)
        ledger = self.dir / "ledger.jsonl"
        sha = record_prepared(ledger, directory, self.dir)["submission_sha256"]
        record_event(ledger, sha, "submitted")
        record_event(ledger, sha, "scored", public_score=0.5)
        original = ledger.read_bytes()
        self.assertTrue(verify_ledger(ledger)["ok"])
        ledger.write_bytes(original.replace(b"0.5", b"0.9"))
        self.assertIn("edited", verify_ledger(ledger)["problems"][0])
        lines = original.split(b"\n")
        ledger.write_bytes(b"\n".join([lines[0]] + lines[2:]))
        self.assertTrue(any("removed or reordered" in p for p in verify_ledger(ledger)["problems"]))
        ledger.write_bytes(b"\n".join([lines[1], lines[0]] + lines[2:]))
        self.assertFalse(verify_ledger(ledger)["ok"])
        ledger.write_bytes(original + b"not json\n")
        self.assertIn("not JSON", verify_ledger(ledger)["problems"][0])
        with self.assertRaises(LedgerError) as caught:
            record_event(ledger, sha, "note", note="x")
        self.assertIn("nothing was appended", str(caught.exception))
        self.assertEqual(ledger.read_bytes(), original + b"not json\n")
        self.assertEqual(verify_ledger(self.dir / "none.jsonl"), {"ok": True, "entries": 0, "problems": []})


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

    def test_ledger_commands(self):
        directory = Path(build_submission_file(self.mspec(), self.folder, self.dir)["path"]).parent
        ledger = str(self.dir / "l" / "ledger.jsonl")
        self.assertEqual(self.cli("ledger-add", "--ledger", ledger, "--dir", str(directory))[0], 2)
        self.cli("validate-submission", "--dir", str(directory))
        code, out, _ = self.cli("ledger-add", "--ledger", ledger, "--dir", str(directory))
        self.assertEqual(code, 0, out)
        self.assertEqual(self.cli("ledger-event", "--ledger", ledger, "--event", "submitted", "--dir", str(directory),
                                  "--note", "day 1")[0], 0)
        code, out, _ = self.cli("ledger-event", "--ledger", ledger, "--event", "scored", "--dir", str(directory),
                                "--public-score", "0.77", "--metric", "f1")
        self.assertEqual(code, 0, out)
        self.assertEqual(self.cli("ledger-event", "--ledger", ledger, "--event", "note")[0], 2)
        code, out, _ = self.cli("ledger-show", "--ledger", ledger)
        self.assertIn("scored", out)
        self.assertIn("public 0.77", out)
        self.assertIn("chain OK", out)
        code, out, _ = self.cli("ledger-verify", "--ledger", ledger)
        self.assertIn("ledger OK.", out)
        Path(ledger).write_bytes(Path(ledger).read_bytes().replace(b"0.77", b"0.99"))
        self.assertEqual(self.cli("ledger-verify", "--ledger", ledger)[0], 2)
        self.assertEqual(self.cli("ledger-show", "--ledger", ledger)[0], 2)

    def test_blend_commands(self):
        other = BlendBase.second(self)
        code, out, _ = self.cli("blend-plan", "--predictions", str(self.folder), str(other))
        self.assertEqual(code, 0, out)
        self.assertIn("Blend OK", out)
        code, out, _ = self.cli("blend-build", "--predictions", str(self.folder), str(other), "--name", "cli1",
                                "--predictions-root", str(self.dir / "preds"))
        self.assertEqual(code, 0, out)
        self.assertIn("status: COMPLETED", out)
        code, _, _ = self.cli("blend-plan", "--predictions", str(self.folder))
        self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
