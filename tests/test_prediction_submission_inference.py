import contextlib
import io
import json
import os
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from src.model_discovery.hardware_fit import hardware_from_mapping
from src.prediction_submission import (
    InferenceError,
    check_determinism,
    check_prediction_folder,
    check_test_predictions,
    execute_prediction,
    init_prediction,
    plan_prediction,
    prediction_status,
    read_metadata,
    read_test_predictions,
    request_stop,
    resume_prediction,
    stop_prediction,
)
from src.prediction_submission.cli import main
from src.prediction_submission.inference import PARTIAL_FILE, STATE_FILE, hidden_columns
from tests.test_prediction_submission_contract import Base

SEEN = []
STAMPS = [0]


def good_loader(ctx):
    SEEN.append(("load", ctx.task_type, list(ctx.labels), bool(ctx.checkpoint)))

    def predict_batch(rows):
        SEEN.append(("batch", [r["id"] for r in rows], sorted(rows[0])))
        out = []
        for r in rows:
            p1 = 0.9 if int(r["id"][1:]) % 2 else 0.1
            out.append({"id": r["id"], "y_pred": "1" if p1 > 0.5 else "0", "probs": {"0": 1 - p1, "1": p1}})
        return out
    return predict_batch


def cli_loader(ctx):
    return good_loader(ctx)


def failing_loader(ctx):
    def predict_batch(rows):
        if rows[0]["id"] != "t0":
            raise RuntimeError("out of memory")
        return good_loader(ctx)(rows)
    return predict_batch


def shuffled_loader(ctx):
    return lambda rows: list(reversed(good_loader(ctx)(rows)))


def bad_label_loader(ctx):
    return lambda rows: [{"id": r["id"], "y_pred": "7", "probs": {"0": 0.5, "1": 0.5}} for r in rows]


def no_probs_loader(ctx):
    return lambda rows: [{"id": r["id"], "y_pred": "1"} for r in rows]


def stopping_loader(ctx):
    inner = good_loader(ctx)
    calls = []

    def predict_batch(rows):
        calls.append(1)
        if len(calls) == 2:
            request_stop(ctx.folder)
        return inner(rows)
    return predict_batch


CALLS = [0]


def flaky_loader(ctx):
    def predict_batch(rows):
        CALLS[0] += 1
        out = good_loader(ctx)(rows)
        for item in out:
            item["probs"]["1"] = item["probs"]["1"] - CALLS[0] * 1e-3
            item["probs"]["0"] = 1 - item["probs"]["1"]
        return out
    return predict_batch


def tiny_noise_loader(ctx):
    def predict_batch(rows):
        CALLS[0] += 1
        out = good_loader(ctx)(rows)
        for item in out:
            item["probs"]["1"] -= CALLS[0] * 1e-9
            item["probs"]["0"] = 1 - item["probs"]["1"]
        return out
    return predict_batch


def batch_dependent_loader(ctx):
    def predict_batch(rows):
        out = good_loader(ctx)(rows)
        if len(rows) > 1:
            for item in out:
                item["y_pred"] = "0"
        return out
    return predict_batch


class InferenceBase(Base):
    def setUp(self):
        super().setUp()
        del SEEN[:]
        self.test.write_text("id,feature,label\n" + "".join(f"t{i},{i},{i % 2}\n" for i in range(20)),
                             encoding="utf-8")
        self.created = self.new_prediction()
        self.folder = Path(self.created["folder"])

    def new_prediction(self, batch=6, probabilities=True, name="final"):
        spec = self.spec()
        spec["predict_name"] = name
        spec["options"] = {"batch_size": batch, "device": "auto", "probabilities": probabilities}
        from src.prediction_submission.contract import file_sha256
        spec["test"]["manifest_sha256"] = file_sha256(self.test)
        STAMPS[0] += 1
        return init_prediction(spec, self.dir / "preds", None, self.dir,
                               now=datetime(2026, 12, 11, 8, 0, 0, tzinfo=timezone.utc) + timedelta(seconds=STAMPS[0]))

    def run_loader(self, loader=good_loader, **kwargs):
        return execute_prediction(self.folder, loader, base_dir=self.dir, **kwargs)


class PlanTests(InferenceBase):
    def test_dry_run_is_ready_and_writes_only_on_request(self):
        plan = plan_prediction(self.folder, base_dir=self.dir)
        self.assertTrue(plan["ready"], plan["checks"])
        names = {c["check"]: c["status"] for c in plan["checks"]}
        self.assertEqual(names["spec"], "WARN")             # the test file has a label-like column
        self.assertEqual(names["test_rows"], "PASS")
        self.assertEqual(names["checkpoint"], "PASS")
        self.assertEqual(names["output"], "PASS")
        self.assertEqual(plan["rows"], 20)
        self.assertFalse((self.folder / "prediction_plan.json").exists())
        written = plan_prediction(self.folder, base_dir=self.dir, write=True)
        self.assertTrue((self.folder / "prediction_plan.json").is_file())
        self.assertEqual(len(written["sha256"]), 64)
        self.assertEqual(check_prediction_folder(self.folder), [])

    def test_resources_with_and_without_hardware(self):
        plan = plan_prediction(self.folder, base_dir=self.dir)
        self.assertEqual(plan["resources"]["verdict"], "UNKNOWN")
        self.assertEqual(next(c for c in plan["checks"] if c["check"] == "resources")["status"], "WARN")
        wrapper = json.loads((Path(self.run) / "run_spec.json").read_text(encoding="utf-8"))
        self.assertIn("model", wrapper["spec"])
        from src.prediction_submission.inference import estimate_inference
        small = estimate_inference("image", 25_000_000, "hint", 1000, 8, "auto",
                                   hardware_from_mapping({"ram_gb": 16, "gpu_vram_gb": 8, "disk_free_gb": 50}))
        self.assertEqual(small["verdict"], "FIT")
        self.assertIsNotNone(small["time"]["hours_total"])
        huge = estimate_inference("text", 70_000_000_000, "hint", 1000, 8, "auto",
                                  hardware_from_mapping({"ram_gb": 16, "gpu_vram_gb": 8, "disk_free_gb": 50}))
        self.assertEqual(huge["verdict"], "NO_FIT")
        none = estimate_inference("text", None, "unknown", 10, 8)
        self.assertIsNone(none["memory"])

    def test_dry_run_problems(self):
        self.test.write_text("id,feature\nt1,1\n", encoding="utf-8")
        plan = plan_prediction(self.folder, base_dir=self.dir)
        self.assertFalse(plan["ready"])
        self.assertEqual(plan["checks"][0]["status"], "FAIL")
        self.assertIn("test_rows", {c["check"] for c in plan["checks"]})
        with self.assertRaises(InferenceError) as caught:
            self.run_loader()
        self.assertIn("the dry run failed", str(caught.exception))
        self.assertEqual(read_metadata(self.folder)["status"], "PLANNED")
        missing = plan_prediction(self.folder, base_dir=self.dir, find_spec=lambda name: None)
        self.assertEqual({c["check"]: c["status"] for c in missing["checks"]}["libraries"], "FAIL")


class RunTests(InferenceBase):
    def test_full_run_writes_a_valid_file(self):
        outcome = self.run_loader()
        self.assertEqual(outcome["status"], "COMPLETED", outcome)
        self.assertEqual(outcome["rows_done"], 20)
        meta = read_metadata(self.folder)
        self.assertEqual(meta["status"], "COMPLETED")
        self.assertEqual(meta["predictions"]["rows"], 20)
        self.assertEqual(check_prediction_folder(self.folder), [])
        columns, rows = read_test_predictions(self.folder / "test_predictions.csv")
        self.assertEqual(columns, ["id", "y_pred", "prob_0", "prob_1"])
        self.assertTrue(check_test_predictions(columns, rows, [f"t{i}" for i in range(20)], "binary_classification",
                                               ["0", "1"])["ok"])
        batches = [x for x in SEEN if x[0] == "batch"]
        self.assertEqual([len(b[1]) for b in batches], [6, 6, 6, 2])
        self.assertEqual(SEEN[0], ("load", "binary_classification", ["0", "1"], True))
        self.assertEqual((self.folder / PARTIAL_FILE).read_bytes().count(b"\n"), 20)
        with self.assertRaises(InferenceError):
            self.run_loader()                                           # a COMPLETED prediction is not started again

    def test_label_columns_never_reach_the_predictor(self):
        self.run_loader()
        features = [x[2] for x in SEEN if x[0] == "batch"][0]
        self.assertEqual(features, ["feature", "id"])
        self.assertIn("label", hidden_columns({}))
        self.assertIn("price", hidden_columns({"dataset": {"target_column": "price"}}))

    def test_without_probabilities(self):
        self.created = self.new_prediction(probabilities=False, name="plain")
        self.folder = Path(self.created["folder"])
        self.assertEqual(self.run_loader(no_probs_loader)["status"], "COMPLETED")
        columns, _ = read_test_predictions(self.folder / "test_predictions.csv")
        self.assertEqual(columns, ["id", "y_pred"])

    def test_predictor_failures_are_results(self):
        outcome = self.run_loader(failing_loader)
        self.assertEqual(outcome["status"], "FAILED")
        self.assertIn("out of memory", outcome["error"])
        self.assertEqual(outcome["rows_done"], 6)
        self.assertEqual(read_metadata(self.folder)["status"], "FAILED")
        with self.assertRaises(InferenceError):
            resume_prediction(self.folder, good_loader, base_dir=self.dir)

    def test_bad_batches_fail_the_run(self):
        self.assertIn("different order", self.run_loader(shuffled_loader)["error"])
        self.created = self.new_prediction(name="nop")
        self.folder = Path(self.created["folder"])
        outcome = self.run_loader(no_probs_loader)
        self.assertEqual(outcome["status"], "FAILED")
        self.assertIn("probs for every label", outcome["error"])
        self.created = self.new_prediction(name="notcallable")
        self.folder = Path(self.created["folder"])
        self.assertIn("predict_batch", self.run_loader(lambda ctx: 5)["error"])

    def test_unknown_labels_are_not_accepted(self):
        outcome = self.run_loader(bad_label_loader)
        self.assertEqual(outcome["status"], "STOPPED")
        self.assertIn("never saw", outcome["error"])
        self.assertFalse((self.folder / "test_predictions.csv").exists())
        self.assertEqual(read_metadata(self.folder)["status"], "STOPPED")

    def test_stop_and_resume(self):
        outcome = self.run_loader(stopping_loader)
        self.assertEqual(outcome["status"], "STOPPED")
        self.assertEqual(outcome["rows_done"], 12)
        self.assertFalse((self.folder / "STOP_REQUESTED").exists())
        info = prediction_status(self.folder)
        self.assertEqual(info["state"]["rows_done"], 12)
        del SEEN[:]
        resumed = resume_prediction(self.folder, good_loader, base_dir=self.dir)
        self.assertEqual(resumed["status"], "COMPLETED")
        done = [r for x in SEEN if x[0] == "batch" for r in x[1]]
        self.assertEqual(done, [f"t{i}" for i in range(12, 20)])          # only the rows that were left
        self.assertEqual(read_metadata(self.folder)["predictions"]["rows"], 20)
        self.assertEqual(prediction_status(self.folder)["state"]["resumes"], 1)
        reference = self.new_prediction(name="ref")
        whole = Path(reference["folder"])
        execute_prediction(whole, good_loader, base_dir=self.dir)
        self.assertEqual((whole / "test_predictions.csv").read_bytes(), (self.folder / "test_predictions.csv").read_bytes())

    def test_resume_drops_a_torn_line_and_refuses_a_wrong_partial_file(self):
        self.run_loader(stopping_loader)
        with open(self.folder / PARTIAL_FILE, "ab") as handle:
            handle.write(b'{"id": "t12", "y_pr')
        self.assertEqual(resume_prediction(self.folder, good_loader, base_dir=self.dir)["status"], "COMPLETED")
        self.assertTrue(prediction_status(self.folder)["state"]["torn_line_dropped"])
        other = self.new_prediction(name="other")
        self.folder = Path(other["folder"])
        self.run_loader(stopping_loader)
        lines = (self.folder / PARTIAL_FILE).read_bytes().splitlines()
        lines[3] = lines[3].replace(b"t3", b"t99")
        (self.folder / PARTIAL_FILE).write_bytes(b"\n".join(lines) + b"\n")
        with self.assertRaises(InferenceError) as caught:
            resume_prediction(self.folder, good_loader, base_dir=self.dir)
        self.assertIn("does not match", str(caught.exception))

    def test_start_rules(self):
        with self.assertRaises(InferenceError):
            resume_prediction(self.folder, good_loader, base_dir=self.dir)       # PLANNED cannot resume
        with self.assertRaises(InferenceError):
            execute_prediction(self.folder, "no_colon", base_dir=self.dir)
        with self.assertRaises(InferenceError):
            execute_prediction(self.folder, "no_such_module_x:fn", base_dir=self.dir)
        (self.folder / PARTIAL_FILE).write_bytes(b"x\n")
        with self.assertRaises(InferenceError):
            self.run_loader()
        (self.folder / PARTIAL_FILE).unlink()
        self.assertEqual(self.run_loader(allow_warnings=True)["status"], "COMPLETED")

    def test_stop_helpers(self):
        with self.assertRaises(InferenceError):
            request_stop(self.folder)
        with self.assertRaises(InferenceError):
            stop_prediction(self.folder)
        from src.prediction_submission import update_prediction
        update_prediction(self.folder, "RUNNING")
        (self.folder / STATE_FILE).write_text(json.dumps({"schema": "aica-predict-state/1",
                                                          "heartbeat_at": datetime.now(timezone.utc).isoformat()}),
                                              encoding="utf-8")
        with self.assertRaises(InferenceError) as caught:
            stop_prediction(self.folder)
        self.assertIn("may still be running", str(caught.exception))
        later = datetime.now(timezone.utc) + timedelta(hours=1)
        self.assertEqual(stop_prediction(self.folder, "crashed", now=later)["status"], "STOPPED")
        self.assertEqual(resume_prediction(self.folder, good_loader, base_dir=self.dir)["status"], "COMPLETED")


class DeterminismTests(InferenceBase):
    def check(self, loader, **kwargs):
        return check_determinism(self.folder, loader, base_dir=self.dir, **kwargs)

    def test_deterministic_predictor(self):
        report = self.check(good_loader, sample=10)
        self.assertEqual(report["status"], "IDENTICAL")
        self.assertEqual(report["rows"], 10)
        self.assertTrue((self.folder / "determinism_check.json").is_file())
        self.assertEqual(read_metadata(self.folder)["status"], "PLANNED")
        self.assertEqual(prediction_status(self.folder)["determinism"], "IDENTICAL")

    def test_not_repeatable_and_not_batch_invariant(self):
        report = self.check(flaky_loader)
        self.assertEqual(report["status"], "DIFFERENT")
        self.assertEqual(report["repeatable"]["status"], "DIFFERENT")
        self.assertGreater(report["repeatable"]["max_probability_difference"], 1e-4)
        batch = self.check(batch_dependent_loader, sample=8)
        self.assertEqual(batch["repeatable"]["status"], "IDENTICAL")
        self.assertEqual(batch["batch_invariant"]["status"], "DIFFERENT")
        self.assertGreater(batch["batch_invariant"]["mismatched_rows"], 0)

    def test_tolerance(self):
        self.assertEqual(self.check(tiny_noise_loader)["status"], "WITHIN_TOLERANCE")
        self.assertEqual(self.check(tiny_noise_loader, tolerance=1e-12)["status"], "DIFFERENT")

    def test_errors(self):
        report = self.check(lambda ctx: (_ for _ in ()).throw(RuntimeError("boom")))
        self.assertEqual(report["status"], "ERROR")
        self.assertIn("boom", report["error"])
        with self.assertRaises(InferenceError):
            self.check(good_loader, sample=0)
        with self.assertRaises(InferenceError):
            self.check(shuffled_loader)
        from src.prediction_submission import update_prediction
        update_prediction(self.folder, "RUNNING")
        with self.assertRaises(InferenceError):
            self.check(good_loader)


class CliTests(InferenceBase):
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

    def test_plan_run_status_determinism_stop(self):
        loader = "tests.test_prediction_submission_inference:cli_loader"
        hardware = self.dir / "hw.json"
        hardware.write_text(json.dumps({"ram_gb": 16, "gpu_vram_gb": 8, "disk_free_gb": 50}), encoding="utf-8")
        code, out, _ = self.cli("plan", "--prediction", str(self.folder), "--hardware", str(hardware), "--write")
        self.assertEqual(code, 0, out)
        self.assertIn("Dry run OK", out)
        self.assertIn("plan written", out)
        code, out, _ = self.cli("determinism", "--prediction", str(self.folder), "--loader", loader, "--sample", "5")
        self.assertEqual(code, 0, out)
        self.assertIn("determinism: IDENTICAL", out)
        code, out, _ = self.cli("run", "--prediction", str(self.folder), "--loader", loader)
        self.assertEqual(code, 0, out)
        self.assertIn("status: COMPLETED  rows: 20/20", out)
        code, out, _ = self.cli("status", "--prediction", str(self.folder))
        self.assertEqual(json.loads(out)["status"], "COMPLETED")
        code, _, err = self.cli("run", "--prediction", str(self.folder), "--loader", loader)
        self.assertEqual(code, 2)
        self.assertIn("Prediction error", err)
        code, _, err = self.cli("stop", "--prediction", str(self.folder))
        self.assertEqual(code, 2)
        code, out, _ = self.cli("check", "--prediction", str(self.folder))
        self.assertEqual(code, 0)

    def test_cli_failures(self):
        code, out, _ = self.cli("run", "--prediction", str(self.folder), "--loader",
                                "tests.test_prediction_submission_inference:failing_loader")
        self.assertEqual(code, 2)
        self.assertIn("status: FAILED", out)
        code, out, _ = self.cli("determinism", "--prediction", str(self.folder), "--loader",
                                "tests.test_prediction_submission_inference:flaky_loader")
        self.assertEqual(code, 2)
        self.assertIn("repeatable: DIFFERENT", out)


if __name__ == "__main__":
    unittest.main()
