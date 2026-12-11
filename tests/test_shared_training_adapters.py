import contextlib
import io
import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from src.model_discovery.hardware_fit import hardware_from_mapping
from src.shared_training import (
    LifecycleError,
    build_config,
    execute_run,
    init_run,
    plan_run,
    read_metadata,
    request_stop,
    resume_info,
    resume_run,
    stop_run,
    translate_config,
    write_predictions,
)
from src.shared_training.cli import main
from src.shared_training.contract import example_spec, file_sha256
from src.shared_training.lifecycle import STATE_FILE, STOP_FILE, StopRequested, read_state
from tests.test_shared_training_evaluation import binary_rows

ANY = lambda name: object()          # noqa: E731  every library "is installed"
NONE = lambda name: None             # noqa: E731  no library is installed
COUNTER = [0]


def demo_runner(ctx):
    path = ctx.folder / "preds.csv"
    if not path.exists():
        write_predictions(path, binary_rows())
    ctx.report_epoch(1, {"macro_f1": 0.5})
    return {"predictions": str(path)}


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
        self.manifest.write_text("id,label,split\n" + "".join(
            f"r{i},{i % 2},{'train' if i < 8 else 'validation'}\n" for i in range(10)), encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def spec(self, modality="tabular", task="binary_classification", **dataset):
        COUNTER[0] += 1
        spec = example_spec(task, modality)
        spec["run_name"] = f"r{COUNTER[0]}"
        spec["model"] = {"kind": "scratch", "name": "small_net", "initialization": "scratch"}
        spec["dataset"] = {"name": "demo", "manifest": str(self.manifest),
                           "manifest_sha256": file_sha256(self.manifest), **dataset}
        spec["training"]["max_epochs"] = 4
        return spec

    def run_folder(self, **kwargs):
        return init_run(self.spec(**kwargs), self.dir / "runs", None, base_dir=self.dir)["folder"]


def status(plan):
    return {c["check"]: c["status"] for c in plan["checks"]}


class PlanTests(Base):
    def test_vision_translation_and_config(self):
        spec = self.spec("image")
        spec["training"].update({"max_epochs": 7, "early_stopping_patience": 0, "precision": "fp16"})
        translated = translate_config(spec)
        self.assertEqual(translated["kwargs"]["task_type"], "classification")
        self.assertEqual(translated["kwargs"]["epochs"], 7)
        self.assertIsNone(translated["kwargs"]["early_stopping_patience"])
        self.assertIn("precision", translated["ignored"])
        self.assertEqual(build_config(spec).epochs, 7)
        plan = plan_run(spec, base_dir=self.dir, find_spec=ANY)
        self.assertTrue(plan["ready"], plan["checks"])
        self.assertEqual(status(plan)["config"], "PASS")
        self.assertEqual(plan["rows"], {"train": 8, "validation": 2})

    def test_missing_libraries_and_unsupported_task(self):
        plan = plan_run(self.spec("image"), base_dir=self.dir, find_spec=NONE)
        self.assertFalse(plan["ready"])
        self.assertEqual(status(plan)["libraries"], "FAIL")
        plan = plan_run(self.spec("image", "regression"), base_dir=self.dir, find_spec=ANY)
        self.assertFalse(plan["ready"])
        self.assertEqual(status(plan)["adapter"], "FAIL")

    def test_text_config_needs_a_target_and_is_validated_by_the_pipeline(self):
        spec = self.spec("text", "multiclass_classification")
        spec["metrics"]["primary"] = "macro_f1"
        plan = plan_run(spec, base_dir=self.dir, find_spec=ANY)
        self.assertEqual(status(plan)["config"], "FAIL")
        spec["dataset"]["target_column"] = "label"
        plan = plan_run(spec, base_dir=self.dir, find_spec=ANY)
        self.assertEqual(status(plan)["config"], "PASS", plan["checks"])
        self.assertEqual(plan["config"]["kwargs"]["primary_metric"], "macro_f1")
        spec["metrics"]["primary"] = "wer_not_a_metric"
        self.assertFalse(plan_run(spec, base_dir=self.dir, find_spec=ANY)["ready"])

    def test_other_adapters_build_their_config(self):
        for modality in ("audio", "video", "multimodal"):
            spec = self.spec(modality, "multiclass_classification")
            spec["metrics"]["primary"] = "macro_f1"
            plan = plan_run(spec, base_dir=self.dir, find_spec=ANY)
            self.assertEqual(status(plan)["config"], "PASS", (modality, plan["checks"]))

    def test_data_checks(self):
        spec = self.spec()
        plan = plan_run(spec, base_dir=self.dir, find_spec=ANY)
        self.assertEqual(status(plan)["data"], "PASS")
        self.manifest.write_text("id,label\nr1,0\nr2,1\n", encoding="utf-8")
        spec["dataset"]["manifest_sha256"] = file_sha256(self.manifest)
        self.assertEqual(status(plan_run(spec, base_dir=self.dir, find_spec=ANY))["data"], "WARN")
        self.manifest.write_text("id,label,split\nr1,0,train\n", encoding="utf-8")
        spec["dataset"]["manifest_sha256"] = file_sha256(self.manifest)
        plan = plan_run(spec, base_dir=self.dir, find_spec=ANY)
        self.assertEqual(status(plan)["data"], "FAIL")
        self.assertFalse(plan["ready"])

    def test_resource_estimate_and_verdict(self):
        spec = self.spec("image")
        spec["model"]["parameters"] = 100_000_000
        big = hardware_from_mapping({"ram_gb": 32, "gpu_vram_gb": 24, "disk_free_gb": 100})
        plan = plan_run(spec, base_dir=self.dir, hardware=big, find_spec=ANY)
        resources = plan["resources"]
        self.assertEqual(resources["verdict"], "FIT")
        self.assertAlmostEqual(resources["memory"]["required_gb"], 100e6 * 16 / 1e9 + 0.4 + 0.5, places=2)
        self.assertEqual(resources["time"]["confidence"], "low")
        self.assertIsNotNone(resources["time"]["hours_total"])
        small = hardware_from_mapping({"ram_gb": 32, "gpu_vram_gb": 2})
        plan = plan_run(spec, base_dir=self.dir, hardware=small, find_spec=ANY)
        self.assertEqual(status(plan)["resources"], "FAIL")
        self.assertFalse(plan["ready"])
        unknown = plan_run(self.spec("image"), base_dir=self.dir, find_spec=ANY)
        self.assertEqual(unknown["resources"]["verdict"], "UNKNOWN")
        self.assertEqual(status(unknown)["resources"], "WARN")

    def test_plan_file(self):
        folder = self.run_folder()
        spec = json.loads((Path(folder) / "run_spec.json").read_text(encoding="utf-8"))["spec"]
        plan = plan_run(spec, base_dir=self.dir, folder=folder, write=True, find_spec=ANY)
        stored = json.loads((Path(folder) / "training_plan.json").read_text(encoding="utf-8"))
        self.assertEqual(stored["schema"], "aica-training-plan/1")
        self.assertEqual(plan["sha256"], file_sha256(Path(folder) / "training_plan.json"))
        self.assertTrue(stored["ready"])


class LifecycleTests(Base):
    def go(self, folder, runner, **kwargs):
        return execute_run(folder, runner, base_dir=self.dir, **kwargs)

    def test_success_path(self):
        folder = self.run_folder()

        def runner(ctx):
            self.assertIsNone(ctx.resume)
            for epoch in range(1, 4):
                path = ctx.checkpoint_dir / f"e{epoch}.bin"
                path.write_bytes(b"w" * epoch)
                ctx.report_epoch(epoch, {"loss": 1.0 / epoch, "f1": 0.5 + epoch / 10}, checkpoint=path)
            write_predictions(ctx.folder / "p.csv", binary_rows())
            return {"predictions": str(ctx.folder / "p.csv"), "training_seconds": 12.5}

        outcome = self.go(folder, runner)
        self.assertEqual(outcome["status"], "COMPLETED", outcome)
        meta = read_metadata(folder)
        self.assertEqual(meta["status"], "COMPLETED")
        self.assertEqual(meta["training_seconds"], 12.5)
        state = read_state(folder)
        self.assertEqual(state["epochs_done"], 3)
        self.assertEqual(state["best"], {"metric": "f1", "value": 0.8, "epoch": 3})
        self.assertTrue((Path(folder) / "validation_summary.json").is_file())
        with self.assertRaisesRegex(LifecycleError, "only a PLANNED"):
            self.go(folder, runner)

    def test_failure_and_interrupt(self):
        folder = self.run_folder()

        def boom(ctx):
            raise RuntimeError("out of memory")

        outcome = self.go(folder, boom)
        self.assertEqual(outcome["status"], "FAILED")
        self.assertIn("out of memory", read_metadata(folder)["error"])
        with self.assertRaises(LifecycleError):
            resume_run(folder, boom, base_dir=self.dir)
        other = self.run_folder()

        def interrupt(ctx):
            raise KeyboardInterrupt

        with self.assertRaises(KeyboardInterrupt):
            self.go(other, interrupt)
        self.assertEqual(read_metadata(other)["status"], "STOPPED")

    def test_cooperative_stop_then_resume(self):
        folder = self.run_folder()

        def first(ctx):
            path = ctx.checkpoint_dir / "e1.bin"
            path.write_bytes(b"weights-1")
            ctx.report_epoch(1, {"f1": 0.6}, checkpoint=path)
            request_stop(ctx.folder)
            self.assertTrue(ctx.should_stop())
            return {}

        self.assertEqual(self.go(folder, first)["status"], "STOPPED")
        self.assertFalse((Path(folder) / STOP_FILE).exists())
        info = resume_info(folder)
        self.assertTrue(info["can_resume"], info)
        self.assertEqual((info["epochs_done"], info["epochs_left"]), (1, 3))
        seen = {}

        def second(ctx):
            seen.update(ctx.resume)
            ctx.report_epoch(2, {"f1": 0.7})
            write_predictions(ctx.folder / "p.csv", binary_rows())
            return {"predictions": str(ctx.folder / "p.csv")}

        outcome = resume_run(folder, second, base_dir=self.dir)
        self.assertEqual(outcome["status"], "COMPLETED", outcome)
        self.assertEqual(seen["epochs_left"], 3)
        self.assertEqual(read_state(folder)["resumes"], 1)

    def test_resume_refuses_changed_or_missing_checkpoint(self):
        folder = self.run_folder()

        def first(ctx):
            path = ctx.checkpoint_dir / "e1.bin"
            path.write_bytes(b"weights-1")
            ctx.report_epoch(1, {}, checkpoint=path)
            raise StopRequested()

        self.assertEqual(self.go(folder, first)["status"], "STOPPED")
        (Path(folder) / "checkpoints" / "e1.bin").write_bytes(b"tampered!")
        info = resume_info(folder)
        self.assertFalse(info["can_resume"])
        self.assertIn("SHA-256", info["reason"])
        (Path(folder) / "checkpoints" / "e1.bin").unlink()
        self.assertIn("missing", resume_info(folder)["reason"])
        with self.assertRaisesRegex(LifecycleError, "cannot resume"):
            resume_run(folder, demo_runner, base_dir=self.dir)

    def test_checkpoint_must_be_inside_the_run(self):
        folder = self.run_folder()
        outside = self.dir / "outside.bin"
        outside.write_bytes(b"x")

        def runner(ctx):
            ctx.report_epoch(1, {}, checkpoint=outside)

        self.assertEqual(self.go(folder, runner)["status"], "FAILED")
        self.assertIn("inside the run folder", read_metadata(folder)["error"])

    def test_no_predictions_and_bad_predictions_stop_the_run(self):
        folder = self.run_folder()
        self.assertEqual(self.go(folder, lambda ctx: None)["status"], "STOPPED")
        other = self.run_folder()
        bad = self.dir / "bad.csv"
        bad.write_text("id,split,y_true,y_pred\n1,validation,1,\n", encoding="utf-8")
        outcome = self.go(other, lambda ctx: {"predictions": str(bad)})
        self.assertEqual(outcome["status"], "STOPPED")
        self.assertIn("values_present", outcome["error"])

    def test_dry_run_gate(self):
        self.manifest.write_text("id,label,split\nr1,0,train\n", encoding="utf-8")
        spec = self.spec()
        spec["dataset"]["manifest_sha256"] = file_sha256(self.manifest)
        folder = init_run(spec, self.dir / "runs", None, base_dir=self.dir)["folder"]
        with self.assertRaisesRegex(LifecycleError, "dry run failed"):
            self.go(folder, demo_runner)
        self.assertEqual(read_metadata(folder)["status"], "PLANNED")

    def test_stop_run_needs_a_stale_heartbeat(self):
        folder = self.run_folder()
        result = {}

        def runner(ctx):
            ctx.report_epoch(1, {})
            with self.assertRaisesRegex(LifecycleError, "may still be running"):
                stop_run(ctx.folder)
            later = datetime.now(timezone.utc) + timedelta(hours=1)
            result["meta"] = stop_run(ctx.folder, "crashed", now=later)
            return {}

        self.go(folder, runner)
        self.assertEqual(result["meta"]["status"], "STOPPED")
        self.assertEqual(result["meta"]["stop_reason"], "crashed")
        with self.assertRaises(LifecycleError):
            request_stop(folder)


class CliTests(Base):
    def test_plan_status_run(self):
        spec = self.spec()
        spec_file = self.dir / "spec.json"
        spec_file.write_text(json.dumps(spec), encoding="utf-8")
        code, text, _ = cli("plan", "--spec", str(spec_file))
        self.assertEqual(code, 0, text)
        self.assertIn("Dry run OK.", text)
        folder = init_run(spec, self.dir / "runs2", None, base_dir=Path.cwd())["folder"]
        code, text, _ = cli("plan", "--run", folder, "--write", "--json")
        self.assertEqual(code, 0, text)
        self.assertTrue((Path(folder) / "training_plan.json").is_file())
        code, text, err = cli("run", "--run", folder, "--runner", "tests.test_shared_training_adapters:demo_runner")
        self.assertEqual(code, 0, text + err)
        self.assertIn("COMPLETED", text)
        code, text, _ = cli("status", "--run", folder)
        self.assertEqual(code, 0)
        self.assertIn("COMPLETED", text)
        code, _, err = cli("run", "--run", folder, "--runner", "tests.nothing:run")
        self.assertEqual(code, 2)
        code, _, err = cli("plan")
        self.assertEqual(code, 2)
        self.assertIn("either --run or --spec", err)
        self.assertTrue((Path(folder) / STATE_FILE).is_file())


if __name__ == "__main__":
    unittest.main()
