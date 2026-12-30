import io
import json
import tempfile
import unittest
import urllib.parse
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from src.model_discovery import (
    GpuInfo,
    HardwareProfile,
    ReportError,
    build_task_profile,
    compile_model_report,
    load_model_report,
    normalize_hub_model,
    policy_from_dict,
    policy_template,
    rank_models,
    render_text_summary,
    write_model_report,
)
from src.model_discovery.__main__ import run as cli_run

SHA = "2" * 40
GPU = HardwareProfile(ram_gb=32.0, gpus=(GpuInfo("RTX", 12.0),), disk_free_gb=200.0, source="declared")


def entry(repo_id, license_value="apache-2.0", params=5_000_000, **extra):
    data = {"id": repo_id, "sha": SHA, "pipeline_tag": "image-classification", "gated": False,
            "downloads": 1000, "lastModified": "2026-06-01T00:00:00Z",
            "cardData": {"license": license_value, "datasets": ["imagenet-1k"]},
            "safetensors": {"parameters": {"F32": params}},
            "siblings": [{"rfilename": "README.md"}, {"rfilename": "model.safetensors", "size": params * 4}]}
    data.update(extra)
    return data


def record(*args, **kwargs):
    return normalize_hub_model(entry(*args, **kwargs))


def verified_policy(**changes):
    data = policy_template()
    data.update({"verified_by_user": True, "rules_source": "test",
                 "pretrained_models": {"status": "ALLOWED"},
                 "external_data": {"status": "ALLOWED", "applies_to_pretrained_weights": True},
                 "licenses": {"default": "UNKNOWN", "by_category": {"permissive": "ALLOWED",
                                                                    "non_commercial": "PROHIBITED"}},
                 "models": {"restricted": [{"pattern": "cond/*", "conditions": ["cite the model"]}]}})
    data.update(changes)
    return policy_from_dict(data)


class CompileReportTests(unittest.TestCase):
    def setUp(self):
        self.profile = build_task_profile("image", "classification", num_samples=1000)
        self.records = [record("acme/efficientnet-b0"), record("nc/resnet-50", "cc-by-nc-4.0"),
                        record("cond/mobilenet-v3"), record("big/vit-huge", params=4_000_000_000)]

    def test_no_policy_means_not_cleared(self):
        report = compile_model_report(records=self.records, profile=self.profile)
        self.assertEqual(report["phase"], "10.6")
        self.assertTrue(all(m["overall"]["status"] == "not_cleared" for m in report["models"]))
        self.assertIn("no policy file: every model is UNKNOWN (not cleared)", report["warnings"])
        self.assertIn("hardware not checked", report["warnings"])
        self.assertEqual([m["rank"] for m in report["models"]], [1, 2, 3, 4])
        self.assertIsNone(report["models"][0]["hardware"])

    def test_overall_statuses_with_policy_and_hardware(self):
        report = compile_model_report(records=self.records, profile=self.profile, policy=verified_policy(),
                                      hardware=GPU, modes=("inference", "finetune_full"))
        by_id = {m["repo_id"]: m for m in report["models"]}
        self.assertEqual(by_id["acme/efficientnet-b0"]["overall"]["status"], "candidate")
        self.assertEqual(by_id["nc/resnet-50"]["overall"]["status"], "blocked")
        self.assertEqual(by_id["cond/mobilenet-v3"]["overall"]["status"], "candidate_with_conditions")
        self.assertEqual(by_id["cond/mobilenet-v3"]["competition"]["conditions"], ["model_list: cite the model"])
        big = by_id["big/vit-huge"]
        self.assertEqual(big["hardware"]["finetune_full"]["verdict"], "NO_FIT")
        self.assertEqual(big["hardware"]["inference"]["verdict"], "FIT")
        self.assertEqual(big["overall"]["status"], "candidate")
        counts = report["summary"]["by_overall_status"]
        self.assertEqual(sum(counts.values()), 4)
        self.assertTrue(report["policy"]["verified_by_user"])
        json.dumps(report)

    def test_does_not_fit(self):
        tiny = HardwareProfile(ram_gb=1.0, disk_free_gb=100.0)
        report = compile_model_report(records=[record("big/vit-huge", params=4_000_000_000)],
                                      policy=verified_policy(), hardware=tiny, modes=("inference",))
        self.assertEqual(report["models"][0]["overall"]["status"], "does_not_fit")
        self.assertIsNone(report["models"][0]["rank"])

    def test_ranking_input_and_errors(self):
        ranking = rank_models(self.records + [record("text/bert", pipeline_tag="text-classification")],
                              self.profile)
        report = compile_model_report(ranking=ranking, profile=self.profile)
        self.assertEqual(report["summary"]["excluded"], 1)
        with self.assertRaises(ReportError):
            compile_model_report(ranking=["x"])
        with self.assertRaises(ReportError):
            compile_model_report(records=[{"id": "x"}])
        with self.assertRaises(ReportError):
            compile_model_report(records=self.records, modes=("training",))

    def test_text_summary_and_files(self):
        report = compile_model_report(records=self.records, profile=self.profile, policy=verified_policy(),
                                      hardware=GPU, modes=("inference",))
        text = render_text_summary(report, top=2)
        self.assertIn("| Rank | Model | Score | License | Policy | Fit inference | Overall |", text)
        self.assertIn("2 more models in the JSON report.", text)
        self.assertIn("not a decision to use a model", text)
        unverified = compile_model_report(records=self.records[:1], policy=verified_policy(verified_by_user=False))
        self.assertIn("NOT verified", render_text_summary(unverified))
        with tempfile.TemporaryDirectory() as tmp:
            paths = write_model_report(report, Path(tmp) / "out")
            self.assertTrue(Path(paths["summary"]).is_file())
            self.assertEqual(load_model_report(Path(tmp) / "out")["phase"], "10.6")
            self.assertEqual(load_model_report(paths["report"])["summary"], report["summary"])
            with self.assertRaises(ReportError):
                write_model_report(report, Path(tmp) / "out")
            bad = Path(tmp) / "bad.json"
            bad.write_text(json.dumps({"phase": "10.2"}), encoding="utf-8")
            with self.assertRaises(ReportError):
                load_model_report(bad)
            with self.assertRaises(FileNotFoundError):
                load_model_report(Path(tmp) / "missing")


class FakeTransport:
    def __init__(self, payload):
        self.payload = payload
        self.calls = []

    def __call__(self, url, headers, timeout):
        self.calls.append(url)
        params = dict(urllib.parse.parse_qsl(urllib.parse.urlparse(url).query))
        return 200, json.dumps(self.payload if "search" not in params else []).encode("utf-8")


class ReportCliTests(unittest.TestCase):
    def run_cli(self, argv, transport=None):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            from src.model_discovery.discovery_report import main

            code = main(argv, transport=transport) if transport else cli_run(["report"] + argv)
        return code, out.getvalue(), err.getvalue()

    def test_online_report_with_declared_hardware_and_policy(self):
        with tempfile.TemporaryDirectory() as tmp:
            policy_path = Path(tmp) / "policy.json"
            policy_path.write_text(json.dumps(verified_policy().data), encoding="utf-8")
            transport = FakeTransport([entry("acme/efficientnet-b0"), entry("nc/resnet-50", "cc-by-nc-4.0")])
            out_dir = Path(tmp) / "report"
            code, out, err = self.run_cli(
                ["--modality", "image", "--task", "classification", "--num-samples", "800", "--online",
                 "--cache-dir", str(Path(tmp) / "c"), "--policy", str(policy_path), "--no-detect",
                 "--ram-gb", "16", "--gpu-vram-gb", "8", "--disk-free-gb", "50", "--mode", "inference",
                 "--output-dir", str(out_dir)], transport)
            self.assertEqual(code, 0, err)
            self.assertEqual(sum("/api/models?" in url for url in transport.calls), 5)
            for url in transport.calls:
                self.assertNotIn("800", url)
            report = load_model_report(out_dir)
            self.assertTrue(report["network_used"])
            statuses = {m["repo_id"]: m["overall"]["status"] for m in report["models"]}
            self.assertEqual(statuses, {"acme/efficientnet-b0": "candidate", "nc/resnet-50": "blocked"})
            self.assertTrue((out_dir / "model_discovery_summary.md").is_file())

    def test_offline_default_and_from_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, out, _ = self.run_cli(["--modality", "image", "--task", "classification", "--no-hardware",
                                         "--cache-dir", str(Path(tmp) / "c")])
            self.assertEqual(code, 0)
            self.assertIn("Network used: False", out)
            source = Path(tmp) / "discover.json"
            source.write_text(json.dumps({"ranked": [{"record": record("acme/efficientnet-b0").to_dict()}]}),
                              encoding="utf-8")
            code, out, _ = self.run_cli(["--from-report", str(source), "--no-hardware",
                                         "--cache-dir", str(Path(tmp) / "c")])
            self.assertEqual(code, 0)
            self.assertIn("acme/efficientnet-b0", out)
            self.assertIn("not_cleared", out)

    def test_errors(self):
        code, _, err = self.run_cli(["--no-hardware"])
        self.assertEqual(code, 2)
        self.assertIn("give a task", err)
        code, _, err = self.run_cli(["--modality", "image", "--task", "classification", "--no-detect"])
        self.assertEqual(code, 2)
        self.assertIn("needs declared hardware", err)


if __name__ == "__main__":
    unittest.main()
