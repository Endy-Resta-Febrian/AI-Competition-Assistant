import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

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
from src.model_recommendation import (
    DecisionError,
    RecommendationConfig,
    decide,
    load_decision,
    recommend_from_file,
    verify_decision,
    write_recommendation,
)
from src.model_recommendation.__main__ import run as cli_run

SHA = "7" * 40
GPU = HardwareProfile(ram_gb=32.0, gpus=(GpuInfo("RTX", 12.0),), disk_free_gb=200.0, source="declared")


def record(repo_id, license_value="apache-2.0", sha=SHA, gated=False, params=5_000_000):
    return normalize_hub_model({
        "id": repo_id, "sha": sha, "pipeline_tag": "image-classification", "gated": gated, "downloads": 1000,
        "lastModified": "2026-06-01T00:00:00Z", "cardData": {"license": license_value, "datasets": ["imagenet-1k"]},
        "safetensors": {"parameters": {"F32": params}},
        "siblings": [{"rfilename": "README.md"}, {"rfilename": "model.safetensors", "size": params * 4}]})


def policy_data(**changes):
    data = policy_template()
    data.update({"verified_by_user": True, "rules_source": "test", "pretrained_models": {"status": "ALLOWED"},
                 "external_data": {"status": "ALLOWED", "applies_to_pretrained_weights": True},
                 "licenses": {"default": "ALLOWED"},
                 "limits": {"gated_models": "ALLOWED"},
                 "models": {"restricted": [{"pattern": "cond/*", "conditions": ["cite the model"]}]}})
    data.update(changes)
    return data


class Setup:
    def __init__(self, tmp, records=None, policy_changes=None):
        self.tmp = Path(tmp)
        self.policy_path = self.tmp / "policy.json"
        self.policy_path.write_text(json.dumps(policy_data(**(policy_changes or {}))), encoding="utf-8")
        policy = load_model_policy(self.policy_path)
        records = records or [record("acme/efficientnet-b0"), record("cond/mobilenet-v3"),
                              record("other/resnet-18", "other"), record("gate/convnext-tiny", gated="manual"),
                              record("loose/vit-small", sha="main")]
        profile = build_task_profile("image", "classification", num_samples=5000)
        report = compile_model_report(records=records, profile=profile, policy=policy, hardware=GPU,
                                      modes=("inference", "finetune_full"))
        write_model_report(report, self.tmp / "report")
        self.report_file = self.tmp / "report" / "model_discovery_report.json"
        result = recommend_from_file(self.tmp / "report", RecommendationConfig(alternatives=10))
        write_recommendation(result, self.tmp / "rec")
        self.result = result


class DecisionTests(unittest.TestCase):
    def test_primary_decision_and_verify(self):
        with tempfile.TemporaryDirectory() as tmp:
            s = Setup(tmp)
            primary = "acme/efficientnet-b0"
            log = Path(tmp) / "audit" / "log.jsonl"
            decision = decide(s.tmp / "rec", s.tmp / "dec", repo_id=primary, decided_by="F",
                              note="first try", audit_log=log, accept_conditions=True)
            self.assertEqual(decision["choice"]["repo_id"], primary)
            self.assertEqual({c["check"] for c in decision["checks"]},
                             {"recommendation", "report_unchanged", "competition", "policy_unchanged",
                              "pinned_revision", "conditions", "license", "gated"})
            manifest = json.loads((s.tmp / "dec" / "install_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["schema"], "aica-install-manifest/1")
            self.assertEqual(manifest["status"], "PENDING_STAGE_12")
            self.assertEqual((manifest["repo_id"], manifest["revision"]), (primary, SHA))
            self.assertTrue(manifest["download_needed"])
            self.assertGreater(manifest["estimated_download_gb"], 0)
            self.assertIn("*.safetensors", manifest["allow_patterns"])
            self.assertEqual(load_decision(s.tmp / "dec")["decided_by"], "F")
            self.assertIn("# Model Decision", (s.tmp / "dec" / "model_decision.md").read_text(encoding="utf-8"))
            self.assertEqual(len(log.read_text(encoding="utf-8").splitlines()), 1)
            self.assertEqual(verify_decision(s.tmp / "dec"), [])
            # tampering is detected
            manifest["revision"] = "main"
            (s.tmp / "dec" / "install_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            problems = verify_decision(s.tmp / "dec")
            self.assertTrue(any("changed after the decision" in p for p in problems))
            self.assertTrue(any("differ from the decision" in p for p in problems))
            with self.assertRaises(DecisionError):
                decide(s.tmp / "rec", s.tmp / "dec", repo_id=primary)

    def test_refusals_write_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            s = Setup(tmp)
            cases = {
                "cond/mobilenet-v3": "conditions",
                "other/resnet-18": "license",
                "gate/convnext-tiny": "gated",
                "loose/vit-small": "pinned_revision",
                "nobody/model": "recommendation",
            }
            for repo_id, failed_check in cases.items():
                with self.assertRaises(DecisionError, msg=repo_id) as caught:
                    decide(s.tmp / "rec", s.tmp / "out", repo_id=repo_id)
                self.assertIn(failed_check, [c["check"] for c in caught.exception.failed], repo_id)
                self.assertFalse((s.tmp / "out").exists())
            ok = decide(s.tmp / "rec", s.tmp / "c", repo_id="cond/mobilenet-v3", accept_conditions=True)
            self.assertEqual(ok["conditions_accepted"], ["model_list: cite the model"])
            decide(s.tmp / "rec", s.tmp / "l", repo_id="other/resnet-18", acknowledge_license=True)
            decide(s.tmp / "rec", s.tmp / "g", repo_id="gate/convnext-tiny", acknowledge_gated=True)
            with self.assertRaises(DecisionError):
                decide(s.tmp / "rec", s.tmp / "x")
            with self.assertRaises(DecisionError):
                decide(s.tmp / "rec", s.tmp / "x", repo_id="a/b", baseline_id="tab_gbdt")
            with self.assertRaises(DecisionError):
                decide(s.tmp / "rec", s.tmp / "x", repo_id="acme/efficientnet-b0", note="x" * 501)

    def test_changed_report_or_policy_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            s = Setup(tmp)
            primary = "acme/efficientnet-b0"
            original = s.policy_path.read_text(encoding="utf-8")
            s.policy_path.write_text(json.dumps(policy_data(notes="changed")), encoding="utf-8")
            with self.assertRaises(DecisionError) as caught:
                decide(s.tmp / "rec", s.tmp / "out", repo_id=primary)
            self.assertEqual([c["check"] for c in caught.exception.failed], ["policy_unchanged"])
            s.policy_path.unlink()
            with self.assertRaises(DecisionError):
                decide(s.tmp / "rec", s.tmp / "out", repo_id=primary)
            s.policy_path.write_text(original, encoding="utf-8")
            decide(s.tmp / "rec", s.tmp / "ok", repo_id=primary, dry_run=True)
            self.assertFalse((s.tmp / "ok").exists())
            data = json.loads(s.report_file.read_text(encoding="utf-8"))
            data["models"][0]["competition"]["status"] = "UNKNOWN"
            s.report_file.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaises(DecisionError) as caught:
                decide(s.tmp / "rec", s.tmp / "out", repo_id=data["models"][0]["repo_id"],
                       accept_conditions=True)
            self.assertIn("report_unchanged", [c["check"] for c in caught.exception.failed])

    def test_provisional_and_baseline(self):
        with tempfile.TemporaryDirectory() as tmp:
            s = Setup(tmp, policy_changes={"verified_by_user": False})
            self.assertEqual(s.result.status, "PROVISIONAL_ONLY")
            with self.assertRaises(DecisionError) as caught:
                decide(s.tmp / "rec", s.tmp / "out", repo_id=s.result.provisional[0].repo_id)
            self.assertIn("PROVISIONAL", str(caught.exception))
            decision = decide(s.tmp / "rec", s.tmp / "b", baseline_id="img_small_cnn")
            self.assertEqual(decision["choice"]["kind"], "baseline")
            manifest = json.loads((s.tmp / "b" / "install_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["status"], "NOTHING_TO_DOWNLOAD")
            self.assertEqual(verify_decision(s.tmp / "b"), [])
            with self.assertRaises(DecisionError):
                decide(s.tmp / "rec", s.tmp / "b2", baseline_id="nothing")

    def test_windows_newlines_do_not_break_hashes(self):
        # Phase 11.5.1: on Windows Path.write_text writes CRLF. The decision must
        # write bytes itself, so simulate a text-mode write that turns LF into CRLF.
        original = Path.write_text

        def crlf_write_text(path, data, encoding=None, errors=None, newline=None):
            return original(path, data.replace("\n", "\r\n"), encoding=encoding, errors=errors)

        with tempfile.TemporaryDirectory() as tmp:
            s = Setup(tmp)
            with mock.patch.object(Path, "write_text", crlf_write_text):
                decide(s.tmp / "rec", s.tmp / "d", repo_id="acme/efficientnet-b0",
                       audit_log=s.tmp / "log.jsonl")
                decide(s.tmp / "rec", s.tmp / "b", baseline_id="img_small_cnn")
            for name in ("install_manifest.json", "model_decision.json", "model_decision.md"):
                self.assertNotIn(b"\r", (s.tmp / "d" / name).read_bytes(), name)
            self.assertNotIn(b"\r", (s.tmp / "log.jsonl").read_bytes())
            self.assertEqual(verify_decision(s.tmp / "d"), [])
            self.assertEqual(verify_decision(s.tmp / "b"), [])
            # a manifest re-saved with CRLF by an editor is reported as changed
            path = s.tmp / "d" / "install_manifest.json"
            path.write_bytes(path.read_bytes().replace(b"\n", b"\r\n"))
            self.assertIn("install_manifest.json was changed after the decision", verify_decision(s.tmp / "d"))

    def test_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            s = Setup(tmp)
            out = io.StringIO()
            with redirect_stdout(out):
                code = cli_run(["decide", "--recommendation", str(s.tmp / "rec"), "--model",
                                "acme/efficientnet-b0", "--decided-by", "F", "--output-dir", str(s.tmp / "d")])
            self.assertEqual(code, 0)
            self.assertIn("Nothing was downloaded", out.getvalue())
            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(cli_run(["verify", "--decision", str(s.tmp / "d")]), 0)
                self.assertEqual(cli_run(["decide", "--recommendation", str(s.tmp / "rec"), "--model",
                                          "acme/efficientnet-b0", "--dry-run", "--output-dir",
                                          str(s.tmp / "dry")]), 0)
            self.assertIn("Decision folder OK", out.getvalue())
            self.assertIn("Dry run", out.getvalue())
            err = io.StringIO()
            with redirect_stderr(err):
                self.assertEqual(cli_run(["decide", "--recommendation", str(s.tmp / "rec"), "--model",
                                          "gate/convnext-tiny", "--output-dir", str(s.tmp / "e")]), 2)
                self.assertEqual(cli_run(["verify", "--decision", str(s.tmp / "missing")]), 2)
                self.assertEqual(cli_run(["decide", "--recommendation", str(s.tmp / "none"), "--model", "a/b",
                                          "--output-dir", str(s.tmp / "e")]), 2)
            self.assertIn("Model decision refused", err.getvalue())
            self.assertIn("--acknowledge-gated", err.getvalue())


if __name__ == "__main__":
    unittest.main()
