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
    EvidenceError,
    RecommendationConfig,
    RecommendationError,
    build_portfolio,
    collect_evidence,
    load_recommendation,
    read_evidence_file,
    recommend_from_report,
    render_recommendation,
    scan_run_folders,
    summarize_evidence,
)
from src.model_recommendation.__main__ import run as cli_run
from src.model_recommendation.recommender import RESULT_PHASE

SHA = "6" * 40
GPU = HardwareProfile(ram_gb=32.0, gpus=(GpuInfo("RTX", 12.0),), disk_free_gb=200.0, source="declared")
# Same layout as artifacts/vision/<dataset>/<run>/ written by the Stage 5 baseline runner.
RUN_METADATA = {"run_id": "20261115_112532", "model_id": "mobilenet_v3_small", "initialization": "scratch",
                "pretrained": False, "manifest_sha256": "abc", "training_seconds": 520.4, "status": "COMPLETED"}
VALIDATION_SUMMARY = {"evaluation_split": "validation", "sample_count": 1818, "accuracy": 0.643,
                      "macro_f1": 0.377, "balanced_accuracy": 0.370, "best_validation_loss": 0.72}


def write_run(root, name, metadata, summary):
    folder = Path(root) / "vision" / "ds" / name
    folder.mkdir(parents=True)
    (folder / "run_metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    (folder / "validation_summary.json").write_text(json.dumps(summary), encoding="utf-8")
    return folder


def record(repo_id, params=5_000_000, architectures=None):
    data = {"id": repo_id, "sha": SHA, "pipeline_tag": "image-classification", "gated": False, "downloads": 1000,
            "lastModified": "2026-06-01T00:00:00Z", "cardData": {"license": "apache-2.0", "datasets": ["imagenet-1k"]},
            "safetensors": {"parameters": {"F32": params}},
            "siblings": [{"rfilename": "README.md"}, {"rfilename": "model.safetensors", "size": params * 4}]}
    if architectures:
        data["config"] = {"architectures": list(architectures)}
    return normalize_hub_model(data)


def policy():
    data = policy_template()
    data.update({"verified_by_user": True, "rules_source": "test", "pretrained_models": {"status": "ALLOWED"},
                 "external_data": {"status": "ALLOWED", "applies_to_pretrained_weights": True},
                 "licenses": {"default": "ALLOWED"}})
    return policy_from_dict(data)


RECORDS = [record("google/mobilenet_v2_1.0_224", 3_500_000), record("microsoft/resnet-50", 25_000_000),
           record("facebook/convnext-tiny-224", 28_000_000), record("timm/resnet18.a1_in1k", 11_000_000)]


def report(records=RECORDS, num_samples=5000):
    profile = build_task_profile("image", "classification", num_samples=num_samples)
    return compile_model_report(records=records, profile=profile, policy=policy(), hardware=GPU,
                                modes=("inference", "finetune_head", "finetune_full"))


class EvidenceReadingTests(unittest.TestCase):
    def test_scan_real_layout(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_run(tmp, "run1", RUN_METADATA, VALIDATION_SUMMARY)
            (Path(tmp) / "vision" / "ds" / "empty").mkdir()
            (Path(tmp) / "vision" / "ds" / "broken").mkdir()
            (Path(tmp) / "vision" / "ds" / "broken" / "metrics.json").write_text("{", encoding="utf-8")
            runs, warnings = scan_run_folders([tmp, Path(tmp) / "missing"])
        self.assertEqual(len(runs), 1)
        run = runs[0]
        self.assertEqual((run.model, run.family, run.split, run.dataset), ("mobilenet_v3_small", "mobilenet",
                                                                           "validation", "abc"))
        self.assertEqual(run.metrics, {"accuracy": 0.643, "macro_f1": 0.377, "balanced_accuracy": 0.370})
        self.assertIs(run.pretrained, False)
        self.assertEqual(run.training_seconds, 520.4)
        self.assertTrue(any("not found" in w for w in warnings))

    def test_evidence_file_csv_and_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ev.csv"
            path.write_text("model,metric,value,split,dataset,pretrained\n"
                            "convnext_tiny,macro_f1,0.61,validation,d1,true\n"
                            "convnext_tiny,accuracy,0.80,validation,d1,true\n"
                            "lightgbm,macro_f1,0.40,validation,d1,false\n", encoding="utf-8")
            runs = read_evidence_file(path)
            by_model = {r.model: r for r in runs}
            self.assertEqual(by_model["convnext_tiny"].metrics, {"macro_f1": 0.61, "accuracy": 0.80})
            self.assertIs(by_model["convnext_tiny"].pretrained, True)
            self.assertIsNone(by_model["lightgbm"].family)
            jpath = Path(tmp) / "ev.json"
            jpath.write_text(json.dumps([{"model": "resnet50", "metric": "val_f1_macro", "value": 0.5}]),
                             encoding="utf-8")
            self.assertEqual(read_evidence_file(jpath)[0].metrics, {"macro_f1": 0.5})
            for content in ("model,metric,value\nx,acc,abc\n", "model,metric\nx,acc\n"):
                path.write_text(content, encoding="utf-8")
                with self.assertRaises(EvidenceError):
                    read_evidence_file(path)
            jpath.write_text(json.dumps({"model": "x"}), encoding="utf-8")
            with self.assertRaises(EvidenceError):
                read_evidence_file(jpath)
            with self.assertRaises(EvidenceError):
                read_evidence_file(Path(tmp) / "none.csv")

    def test_summary_scaling_direction_and_test_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ev.csv"
            path.write_text("model,metric,value,split,dataset\n"
                            "mobilenet_v3,macro_f1,0.40,validation,d1\n"
                            "resnet50,macro_f1,0.60,validation,d1\n"
                            "resnet18,macro_f1,0.55,validation,d1\n"
                            "convnext_tiny,macro_f1,0.70,validation,d1\n"
                            "convnext_tiny,macro_f1,0.99,test,d1\n"
                            "vit_base,macro_f1,0.90,validation,other\n"
                            "resnet50,rmse,2.0,validation,r\n"
                            "convnext_tiny,rmse,1.0,validation,r\n", encoding="utf-8")
            runs, _ = collect_evidence(files=[path])
        summary = summarize_evidence(runs)
        self.assertEqual((summary.metric, summary.dataset), ("macro_f1", "d1"))
        self.assertEqual(summary.family_scores, {"mobilenet": 0.0, "resnet": 0.6667, "convnext": 1.0})
        self.assertEqual(summary.family_best["resnet"]["model"], "resnet50")
        self.assertTrue(any("test-split result skipped" in w for w in summary.warnings))
        self.assertTrue(any("only 'd1' is compared" in w for w in summary.warnings))
        with_test = summarize_evidence(runs, allow_test_split=True)
        self.assertEqual(with_test.family_best["convnext"]["value"], 0.99)
        lower = summarize_evidence(runs, metric="rmse")
        self.assertFalse(lower.higher_is_better)
        self.assertEqual(lower.family_scores, {"resnet": 0.0, "convnext": 1.0})
        other = summarize_evidence(runs, dataset="other")
        self.assertEqual(other.family_scores, {"vit": 0.5})
        self.assertTrue(any("only one model family" in w for w in other.warnings))
        empty = summarize_evidence([])
        self.assertIsNone(empty.metric)
        self.assertEqual(empty.family_scores, {})


class RecommendationEvidenceTests(unittest.TestCase):
    def evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ev.csv"
            path.write_text("model,metric,value\nconvnext_tiny,macro_f1,0.50\nmobilenet_v3,macro_f1,0.80\n"
                            "lightgbm_features,macro_f1,0.45\n", encoding="utf-8")
            runs, _ = collect_evidence(files=[path])
        return summarize_evidence(runs)

    def test_scores_unchanged_without_evidence(self):
        plain = recommend_from_report(report())
        self.assertNotIn("evidence", plain.weights_used)
        self.assertNotIn("evidence", plain.primary.components)
        self.assertIsNone(plain.evidence)
        warned = recommend_from_report(report(), RecommendationConfig(weights={"evidence": 1.0}))
        self.assertTrue(any("no usable local evidence" in w for w in warned.warnings))
        self.assertEqual(warned.primary.score, plain.primary.score)

    def test_evidence_changes_ranking(self):
        plain = recommend_from_report(report(), RecommendationConfig(alternatives=5))
        result = recommend_from_report(report(), RecommendationConfig(alternatives=5, evidence_weight=2.0),
                                       evidence=self.evidence())
        self.assertEqual(result.weights_used["evidence"], 2.0)
        self.assertEqual(result.primary.repo_id, "google/mobilenet_v2_1.0_224")
        self.assertNotEqual(plain.primary.repo_id, result.primary.repo_id)
        items = {i.repo_id: i for i in [result.primary] + result.alternatives}
        self.assertEqual(items["facebook/convnext-tiny-224"].components["evidence"], 0.0)
        self.assertEqual(items["google/mobilenet_v2_1.0_224"].components["evidence"], 1.0)
        self.assertEqual(items["microsoft/resnet-50"].components["evidence"], 0.5)
        self.assertTrue(any("no local experiment result" in c for c in items["microsoft/resnet-50"].cautions))
        self.assertEqual(items["google/mobilenet_v2_1.0_224"].evidence["value"], 0.8)
        self.assertTrue(any(r.startswith("local evidence: family mobilenet") for r in result.primary.reasons))
        data = result.to_dict()
        json.dumps(data)
        self.assertEqual(data["phase"], RESULT_PHASE)
        self.assertEqual(data["evidence"]["baseline_runs"][0]["model"], "lightgbm_features")
        text = render_recommendation(result)
        self.assertIn("## Local experiment evidence", text)
        self.assertIn("Other local run: lightgbm_features", text)
        unmatched = summarize_evidence(collect_evidence(files=[])[0])
        none = recommend_from_report(report(), evidence=unmatched)
        self.assertTrue(any("evidence not used" in w for w in none.warnings))
        with self.assertRaises(RecommendationError):
            recommend_from_report(report(), evidence={"metric": "x"})

    def test_portfolio_diversity_and_budget(self):
        result = recommend_from_report(report())
        portfolio = result.portfolio
        families = [m["family"] for m in portfolio["members"]]
        self.assertEqual(len(families), 3)
        self.assertEqual(len(set(families)), 3, "resnet-18 and resnet-50 are not both picked before others")
        self.assertIn("average the class probabilities", portfolio["ensemble_method"])
        text = render_recommendation(result)
        self.assertIn("## Diverse shortlist (ensemble candidates)", text)
        tight = recommend_from_report(report(num_samples=200_000),
                                      RecommendationConfig(time_budget_hours=0.5, portfolio_size=4))
        self.assertLessEqual(tight.portfolio["total_hours"], 0.5)
        self.assertTrue(tight.portfolio["skipped"])
        none = recommend_from_report(report(), RecommendationConfig(portfolio_size=0))
        self.assertIsNone(none.portfolio)
        with self.assertRaises(RecommendationError):
            RecommendationConfig(time_budget_hours=0).validate()
        with self.assertRaises(RecommendationError):
            RecommendationConfig(evidence_weight=-1).validate()
        with self.assertRaises(EvidenceError):
            build_portfolio([], size=-1)
        with self.assertRaises(EvidenceError):
            build_portfolio([], time_budget_hours=0)
        single = build_portfolio(recommend_from_report(report([record("microsoft/resnet-50")])).alternatives
                                 + [recommend_from_report(report([record("microsoft/resnet-50")])).primary])
        self.assertEqual(single["ensemble_method"], "single model (fewer than 2 members)")

    def test_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            write_run(tmp / "artifacts", "run1", RUN_METADATA, VALIDATION_SUMMARY)
            write_run(tmp / "artifacts", "run2", {**RUN_METADATA, "model_id": "convnext_tiny", "pretrained": True},
                      {**VALIDATION_SUMMARY, "macro_f1": 0.61})
            write_model_report(report(), tmp / "d")
            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(cli_run(["evidence", "--evidence-root", str(tmp / "artifacts")]), 0)
            self.assertIn("convnext: best 0.61 (convnext_tiny, pretrained True), scaled 1.0", out.getvalue())
            with redirect_stdout(io.StringIO()):
                self.assertEqual(cli_run(["recommend", "--report", str(tmp / "d"), "--evidence-root",
                                          str(tmp / "artifacts"), "--portfolio", "2", "--time-budget-hours", "10",
                                          "--output-dir", str(tmp / "r")]), 0)
            saved = load_recommendation(tmp / "r")
            self.assertEqual(saved["phase"], RESULT_PHASE)
            self.assertEqual(saved["primary"]["repo_id"], "facebook/convnext-tiny-224")
            self.assertEqual(len(saved["portfolio"]["members"]), 2)
            self.assertEqual(saved["config"]["time_budget_hours"], 10)
            err = io.StringIO()
            with redirect_stderr(err):
                self.assertEqual(cli_run(["evidence"]), 2)
                self.assertEqual(cli_run(["evidence", "--evidence-file", str(tmp / "none.csv")]), 2)
                self.assertEqual(cli_run(["recommend", "--report", str(tmp / "d"), "--portfolio", "-1"]), 2)


if __name__ == "__main__":
    unittest.main()
