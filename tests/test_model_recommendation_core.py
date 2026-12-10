import copy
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
    normalize_hub_model,
    policy_from_dict,
    policy_template,
    write_model_report,
)
from src.model_recommendation import (
    OBJECTIVES,
    RecommendationConfig,
    RecommendationError,
    derive_overall,
    efficiency_score,
    load_discovery_report,
    load_recommendation,
    recommend_from_file,
    recommend_from_report,
    render_recommendation,
    write_recommendation,
)
from src.model_recommendation.__main__ import run as cli_run
from src.model_recommendation.recommender import RESULT_PHASE

SHA = "3" * 40
GPU = HardwareProfile(ram_gb=32.0, gpus=(GpuInfo("RTX", 12.0),), disk_free_gb=200.0, source="declared")
SMALL_GPU = HardwareProfile(ram_gb=32.0, gpus=(GpuInfo("small", 4.0),), disk_free_gb=200.0, source="declared")


def record(repo_id, license_value="apache-2.0", params=5_000_000, **extra):
    data = {"id": repo_id, "sha": SHA, "pipeline_tag": "image-classification", "gated": False,
            "downloads": 1000, "lastModified": "2026-06-01T00:00:00Z",
            "cardData": {"license": license_value, "datasets": ["imagenet-1k"]},
            "safetensors": {"parameters": {"F32": params}},
            "siblings": [{"rfilename": "README.md"}, {"rfilename": "model.safetensors", "size": params * 4}]}
    data.update(extra)
    return normalize_hub_model(data)


def policy(**changes):
    data = policy_template()
    data.update({"verified_by_user": True, "rules_source": "test",
                 "pretrained_models": {"status": "ALLOWED"},
                 "external_data": {"status": "ALLOWED", "applies_to_pretrained_weights": True},
                 "licenses": {"default": "UNKNOWN", "by_category": {"permissive": "ALLOWED",
                                                                    "non_commercial": "PROHIBITED"}},
                 "models": {"restricted": [{"pattern": "cond/*", "conditions": ["cite the model"]}]}})
    data.update(changes)
    return policy_from_dict(data)


PROFILE = build_task_profile("image", "classification", num_samples=1000)
RECORDS = [record("acme/efficientnet-b0"), record("nc/resnet-50", "cc-by-nc-4.0"),
           record("cond/mobilenet-v3"), record("big/vit-huge", params=4_000_000_000),
           record("acme/convnext-tiny", params=28_000_000)]


def report(records=RECORDS, pol="default", hardware=GPU, modes=("inference", "finetune_head", "finetune_full")):
    pol = policy() if pol == "default" else pol
    return compile_model_report(records=records, profile=PROFILE, policy=pol, hardware=hardware, modes=modes)


class ConfigTests(unittest.TestCase):
    def test_presets_and_validation(self):
        for name in OBJECTIVES:
            weights = RecommendationConfig(objective=name).resolved_weights()
            self.assertAlmostEqual(sum(weights.values()), 1.0, places=6)
        self.assertEqual(RecommendationConfig(weights={"local": 0.5}).resolved_weights()["local"], 0.5)
        bad = [dict(objective="fast"), dict(weights={"popularity": 1}), dict(weights={"local": -1}),
               dict(weights={"local": True}), dict(target_mode="training"), dict(alternatives=-1),
               dict(alternatives=True), dict(max_parameters=0), dict(exclude="a/b"),
               dict(weights={k: 0 for k in OBJECTIVES["balanced"]})]
        for kwargs in bad:
            with self.assertRaises(RecommendationError, msg=kwargs):
                RecommendationConfig(**kwargs).validate()

    def test_efficiency_steps(self):
        self.assertEqual(efficiency_score(None), 0.3)
        self.assertEqual(efficiency_score(5_000_000), 1.0)
        self.assertEqual(efficiency_score(90_000_000), 0.8)
        self.assertEqual(efficiency_score(5_000_000_000), 0.2)


class RecommendTests(unittest.TestCase):
    def test_primary_alternatives_and_rejections(self):
        result = recommend_from_report(report())
        self.assertEqual(result.status, "RECOMMENDED")
        self.assertEqual(result.primary.role, "primary")
        self.assertEqual(result.primary.competition_status, "ALLOWED")
        ids = [result.primary.repo_id] + [a.repo_id for a in result.alternatives]
        self.assertNotIn("nc/resnet-50", ids)
        rejected = {r["repo_id"]: r for r in result.rejected}
        self.assertIn("blocked", rejected["nc/resnet-50"]["reason"])
        self.assertEqual(result.provisional, [])
        scores = [result.primary.score] + [a.score for a in result.alternatives]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertEqual([a.position for a in result.alternatives], list(range(2, 2 + len(result.alternatives))))
        data = result.to_dict()
        json.dumps(data)
        self.assertEqual(data["phase"], RESULT_PHASE)
        self.assertEqual(data["summary"]["recommended"], 1 + len(result.alternatives))

    def test_big_model_falls_back_to_lighter_mode(self):
        result = recommend_from_report(report(), RecommendationConfig(alternatives=5))
        items = {i.repo_id: i for i in [result.primary] + result.alternatives}
        big = items["big/vit-huge"]
        self.assertEqual(big.hardware_verdict, "TIGHT")
        self.assertEqual(big.suggested_mode, "finetune_head")
        self.assertTrue(any("does NOT fit" in c for c in big.cautions))
        self.assertEqual(big.components["hardware"], 0.25)
        self.assertIn("plan finetune_head with fp16/bf16 and a small batch", big.next_steps)
        self.assertEqual(items["acme/efficientnet-b0"].suggested_mode, "finetune_full")

    def test_no_fit_in_any_mode_is_rejected(self):
        tiny = HardwareProfile(ram_gb=2.0, gpus=(GpuInfo("tiny", 1.0),), disk_free_gb=200.0, source="declared")
        result = recommend_from_report(report([record("big/vit-huge", params=4_000_000_000)], hardware=tiny))
        self.assertEqual(result.status, "NO_ELIGIBLE_MODEL")
        self.assertIn("does not fit", result.rejected[0]["reason"])

    def test_only_inference_checked_and_target_full(self):
        result = recommend_from_report(report(modes=("inference",)))
        self.assertTrue(any("was not checked" in c for c in result.primary.cautions))
        self.assertEqual(result.primary.components["hardware"], 0.25)

    def test_conditions(self):
        only_cond = report([record("cond/mobilenet-v3")])
        result = recommend_from_report(only_cond)
        self.assertEqual(result.status, "RECOMMENDED_WITH_CONDITIONS")
        self.assertEqual(result.primary.conditions, ["model_list: cite the model"])
        self.assertIn("meet condition: model_list: cite the model", result.primary.next_steps)
        refused = recommend_from_report(only_cond, RecommendationConfig(allow_conditions=False))
        self.assertEqual(refused.status, "NO_ELIGIBLE_MODEL")
        self.assertIn("--no-conditions", refused.rejected[0]["reason"])

    def test_no_policy_gives_provisional_only(self):
        result = recommend_from_report(report(pol=None))
        self.assertEqual(result.status, "PROVISIONAL_ONLY")
        self.assertIsNone(result.primary)
        self.assertEqual(result.alternatives, [])
        self.assertEqual(len(result.provisional), 3)
        self.assertTrue(all(p.role == "provisional" for p in result.provisional))
        self.assertTrue(all("do not use this model" in p.next_steps[0] for p in result.provisional))
        self.assertIn("PROVISIONAL", result.headline())
        self.assertTrue(any("no policy file" in w for w in result.warnings))
        self.assertEqual(len(result.rejected), len(RECORDS) - 3)
        none = recommend_from_report(report(pol=None), RecommendationConfig(provisional=0))
        self.assertEqual(none.status, "NO_ELIGIBLE_MODEL")

    def test_unverified_policy_never_recommends(self):
        result = recommend_from_report(report(pol=policy(verified_by_user=False)))
        self.assertIsNone(result.primary)
        self.assertEqual(result.status, "PROVISIONAL_ONLY")
        self.assertIn("cond/mobilenet-v3", [p.repo_id for p in result.provisional])
        self.assertTrue(any("NOT verified" in w for w in result.warnings))

    def test_tampered_report_cannot_grant_permission(self):
        data = report(pol=None)
        for model in data["models"]:
            model["overall"]["status"] = "candidate"
        result = recommend_from_report(data)
        self.assertIsNone(result.primary)
        self.assertEqual(result.status, "PROVISIONAL_ONLY")
        self.assertTrue(any("using 'not_cleared'" in w for w in result.warnings))
        forged = report(pol=policy(verified_by_user=False))
        for model in forged["models"]:
            model["competition"]["status"] = "ALLOWED"
            model["overall"]["status"] = "candidate"
        self.assertIsNone(recommend_from_report(forged).primary)

    def test_stricter_stored_status_is_kept(self):
        data = report([record("acme/efficientnet-b0")])
        model = data["models"][0]
        model["overall"]["status"] = "blocked"
        status, note = derive_overall(model, True)
        self.assertEqual((status, note), ("blocked", None))
        self.assertEqual(recommend_from_report(data).status, "NO_ELIGIBLE_MODEL")

    def test_user_filters(self):
        data = report()
        result = recommend_from_report(data, RecommendationConfig(
            exclude=("ACME/efficientnet-b0",), max_parameters=20_000_000, require_local_weights=False))
        reasons = {r["repo_id"]: r["reason"] for r in result.rejected}
        self.assertEqual(reasons["acme/efficientnet-b0"], "excluded by the user")
        self.assertIn("above the limit", reasons["acme/convnext-tiny"])
        local = recommend_from_report(data, RecommendationConfig(require_local_weights=True))
        self.assertEqual(local.status, "NO_ELIGIBLE_MODEL")
        commercial = policy(licenses={"default": "ALLOWED", "by_category": {}})
        mixed = report(pol=commercial)
        allowed_nc = recommend_from_report(mixed, RecommendationConfig(alternatives=10))
        self.assertIn("nc/resnet-50", [a.repo_id for a in allowed_nc.alternatives] + [allowed_nc.primary.repo_id])
        strict = recommend_from_report(mixed, RecommendationConfig(commercial_use_required=True, alternatives=10))
        self.assertIn("commercial use", {r["repo_id"]: r["reason"] for r in strict.rejected}["nc/resnet-50"])

    def test_objectives_change_order(self):
        data = report([record("acme/efficientnet-b0"), record("acme/convnext-tiny", params=900_000_000)])
        speed = recommend_from_report(data, RecommendationConfig(objective="speed"))
        self.assertEqual(speed.primary.repo_id, "acme/efficientnet-b0")
        self.assertEqual(speed.to_dict()["config"]["resolved_weights"], OBJECTIVES["speed"])

    def test_alternatives_cut_and_duplicates(self):
        data = report()
        data["models"].append(copy.deepcopy(data["models"][0]))
        result = recommend_from_report(data, RecommendationConfig(alternatives=1))
        self.assertEqual(len(result.alternatives), 1)
        self.assertTrue(any("below the top 2" in r["reason"] for r in result.rejected))
        self.assertTrue(any("duplicate entry skipped" in w for w in result.warnings))

    def test_hardware_not_checked(self):
        data = report(hardware=None)
        result = recommend_from_report(data)
        self.assertEqual(result.primary.hardware_verdict, None)
        self.assertEqual(result.primary.components["hardware"], 0.5)
        self.assertTrue(any("not checked" in c for c in result.primary.cautions))

    def test_invalid_reports(self):
        for bad in ({}, {"phase": "10.2", "models": []}, {"phase": "10.6"},
                    {"phase": "10.6", "models": [{"repo_id": "a/b"}]}, ["x"]):
            with self.assertRaises(RecommendationError):
                recommend_from_report(bad)


class FileAndCliTests(unittest.TestCase):
    def test_files_roundtrip_and_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            write_model_report(report(), tmp / "discovery")
            loaded, source = load_discovery_report(tmp / "discovery")
            self.assertEqual(len(source["sha256"]), 64)
            result = recommend_from_file(tmp / "discovery")
            self.assertEqual(result.source["sha256"], source["sha256"])
            paths = write_recommendation(result, tmp / "rec")
            self.assertEqual(load_recommendation(tmp / "rec")["status"], "RECOMMENDED")
            text = Path(paths["summary"]).read_text(encoding="utf-8")
            self.assertIn("# Model Recommendation", text)
            self.assertIn("| # | Model | Role | Score |", text)
            self.assertIn("## Not recommended", text)
            with self.assertRaises(RecommendationError):
                write_recommendation(result, tmp / "rec")
            with self.assertRaises(RecommendationError):
                load_recommendation(tmp / "discovery" / "model_discovery_report.json")
            with self.assertRaises(RecommendationError):
                load_discovery_report(tmp / "missing")
            (tmp / "broken.json").write_text("{", encoding="utf-8")
            with self.assertRaises(RecommendationError):
                load_discovery_report(tmp / "broken.json")

            out = io.StringIO()
            with redirect_stdout(out):
                code = cli_run(["recommend", "--report", str(tmp / "discovery"), "--objective", "low_risk",
                                "--output-dir", str(tmp / "cli")])
            self.assertEqual(code, 0)
            self.assertIn("Recommended:", out.getvalue())
            self.assertEqual(load_recommendation(tmp / "cli")["config"]["objective"], "low_risk")
            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(cli_run(["recommend", "--report", str(tmp / "discovery"), "--json"]), 0)
            self.assertEqual(json.loads(out.getvalue())["phase"], RESULT_PHASE)
            (tmp / "w.json").write_text(json.dumps({"local": 1.0}), encoding="utf-8")
            with redirect_stdout(io.StringIO()):
                self.assertEqual(cli_run(["recommend", "--report", str(tmp / "discovery"),
                                          "--weights-json", str(tmp / "w.json")]), 0)
            err = io.StringIO()
            with redirect_stderr(err):
                self.assertEqual(cli_run(["recommend", "--report", str(tmp / "nothing")]), 2)
            self.assertIn("Model recommendation error", err.getvalue())
            with redirect_stdout(io.StringIO()):
                self.assertEqual(cli_run(["objectives"]), 0)
                self.assertEqual(cli_run([]), 2)

    def test_render_provisional(self):
        text = render_recommendation(recommend_from_report(report(pol=None)))
        self.assertIn("PROVISIONAL_ONLY", text)
        self.assertIn("Policy: none", text)


if __name__ == "__main__":
    unittest.main()
