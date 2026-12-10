import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from src.model_discovery import (
    GpuInfo,
    HardwareProfile,
    build_task_profile,
    compile_model_report,
    load_model_policy,
    normalize_hub_model,
    policy_template,
    write_model_report,
)
from src.model_recommendation import RecommendationConfig, RecommendationError, run_pipeline, verify_decision
from src.model_recommendation.__main__ import run as cli_run
from src.model_recommendation.pipeline import SUMMARY_FILE

SHA = "5" * 40
GPU = HardwareProfile(ram_gb=32.0, gpus=(GpuInfo("RTX", 12.0),), disk_free_gb=200.0, source="declared")


def record(repo_id, license_value="apache-2.0"):
    return normalize_hub_model({
        "id": repo_id, "sha": SHA, "pipeline_tag": "image-classification", "downloads": 1000,
        "lastModified": "2026-06-01T00:00:00Z", "cardData": {"license": license_value, "datasets": ["imagenet-1k"]},
        "safetensors": {"parameters": {"F32": 5_000_000}},
        "siblings": [{"rfilename": "README.md"}, {"rfilename": "model.safetensors", "size": 20_000_000}]})


def write_policy(path, **changes):
    data = policy_template()
    data.update({"verified_by_user": True, "rules_source": "test", "pretrained_models": {"status": "ALLOWED"},
                 "external_data": {"status": "ALLOWED", "applies_to_pretrained_weights": True},
                 "licenses": {"default": "ALLOWED"}, "limits": {"gated_models": "ALLOWED"},
                 "models": {"restricted": [{"pattern": "cond/*", "conditions": ["cite the model"]}]}})
    data.update(changes)
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def fake_stage10(records, policy_path=None):
    calls = []

    def main(argv):
        calls.append(list(argv))
        out = Path(argv[argv.index("--output-dir") + 1])
        policy = load_model_policy(policy_path) if policy_path else None
        report = compile_model_report(records=records, profile=build_task_profile("image", "classification",
                                                                                  num_samples=5000),
                                      policy=policy, hardware=GPU, modes=("inference", "finetune_full"))
        write_model_report(report, out)
        return 0

    return main, calls


class PipelineTests(unittest.TestCase):
    def test_pipeline_runs_stage10_then_recommends(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            policy = write_policy(tmp / "policy.json")
            stage10, calls = fake_stage10([record("cond/mobilenet-v3"), record("other/resnet-18", "other")], policy)
            run = run_pipeline(tmp / "out", RecommendationConfig(), ["--modality", "image", "--task",
                                                                     "classification", "--policy", str(policy)],
                               stage10_main=stage10)
            self.assertEqual(calls[0][:6], ["--modality", "image", "--task", "classification", "--policy",
                                            str(policy)])
            self.assertEqual(calls[0][-2:], ["--output-dir", str(tmp / "out" / "discovery")])
            self.assertEqual(run["result"].status, "RECOMMENDED_WITH_CONDITIONS")
            self.assertTrue((tmp / "out" / "discovery" / "model_discovery_report.json").is_file())
            self.assertTrue((tmp / "out" / "recommendation" / "model_recommendation.json").is_file())
            summary = (tmp / "out" / SUMMARY_FILE).read_bytes().decode("utf-8")
            self.assertNotIn("\r", summary)
            self.assertIn("--model cond/mobilenet-v3 --accept-conditions", summary)
            code = cli_run(["decide", "--recommendation", str(tmp / "out" / "recommendation"), "--model",
                            "cond/mobilenet-v3", "--accept-conditions", "--output-dir",
                            str(tmp / "out" / "decision")])
            self.assertEqual(code, 0)
            self.assertEqual(verify_decision(tmp / "out" / "decision"), [])

    def test_pipeline_refusals(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            stage10, calls = fake_stage10([record("acme/efficientnet-b0")])
            with self.assertRaises(RecommendationError):
                run_pipeline(tmp / "a", stage10_argv=["--output-dir", "x"], stage10_main=stage10)
            with self.assertRaises(RecommendationError):
                run_pipeline(tmp / "b", stage10_argv=["--online"], from_discovery_report=tmp,
                             stage10_main=stage10)
            (tmp / "full").mkdir()
            (tmp / "full" / "keep.txt").write_text("x", encoding="utf-8")
            with self.assertRaises(RecommendationError):
                run_pipeline(tmp / "full", stage10_main=stage10)
            self.assertEqual(calls, [])
            with self.assertRaises(RecommendationError):
                run_pipeline(tmp / "c", stage10_main=lambda argv: 2)

    def test_no_policy_gives_no_decide_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            stage10, _ = fake_stage10([record("acme/efficientnet-b0")])
            run = run_pipeline(tmp / "out", stage10_main=stage10)
            self.assertEqual(run["result"].status, "PROVISIONAL_ONLY")
            summary = Path(run["summary"]).read_text(encoding="utf-8")
            self.assertIn("No model can be chosen yet", summary)
            self.assertNotIn(" decide ", summary)

    def test_cli_report_from_existing_and_real_stage10(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            policy = write_policy(tmp / "policy.json")
            stage10, _ = fake_stage10([record("acme/efficientnet-b0")], policy)
            stage10(["--output-dir", str(tmp / "existing")])
            buffer = io.StringIO()
            with redirect_stdout(buffer):
                code = cli_run(["report", "--from-discovery-report", str(tmp / "existing"), "--target-mode",
                                "inference", "--output-dir", str(tmp / "out1")])
            self.assertEqual(code, 0)
            self.assertIn("Recommended: acme/efficientnet-b0", buffer.getvalue())
            data = json.loads((tmp / "out1" / "recommendation" / "model_recommendation.json").read_text("utf-8"))
            self.assertEqual(data["config"]["target_mode"], "inference")
            self.assertFalse((tmp / "out1" / "discovery").exists())
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                code = cli_run(["report", "--modality", "image", "--task", "classification", "--no-hardware",
                                "--cache-dir", str(tmp / "cache"), "--output-dir", str(tmp / "out2")])
            self.assertEqual(code, 0)
            self.assertTrue((tmp / "out2" / "discovery" / "model_discovery_report.json").is_file())
            self.assertTrue((tmp / "out2" / SUMMARY_FILE).is_file())
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                code = cli_run(["report", "--modality", "smell", "--task", "x", "--output-dir", str(tmp / "o3")])
            self.assertEqual(code, 2)
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                cli_run(["families", "--unknown-flag"])


if __name__ == "__main__":
    unittest.main()
