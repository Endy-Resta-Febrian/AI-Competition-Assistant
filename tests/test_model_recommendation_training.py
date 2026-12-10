import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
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
    BASELINE_HINTS,
    BASELINES,
    RecommendationConfig,
    RecommendationError,
    TrainingPlanError,
    baseline_hint,
    estimate_time,
    load_recommendation,
    plan_training,
    recommend_from_report,
    render_recommendation,
)
from src.model_recommendation.__main__ import run as cli_run
from src.model_recommendation.recommender import RESULT_PHASE

SHA = "5" * 40
GPU = HardwareProfile(ram_gb=32.0, gpus=(GpuInfo("RTX", 12.0),), disk_free_gb=200.0, source="declared")
CPU_ONLY = HardwareProfile(ram_gb=32.0, disk_free_gb=200.0, source="declared")


def record(repo_id, params=5_000_000, pipeline_tag="image-classification", architectures=None):
    data = {"id": repo_id, "sha": SHA, "pipeline_tag": pipeline_tag, "gated": False, "downloads": 1000,
            "lastModified": "2026-06-01T00:00:00Z",
            "cardData": {"license": "apache-2.0", "datasets": ["imagenet-1k"], "language": ["en"]},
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


def report(records, hardware=GPU, modality="image", task="classification", num_samples=800, num_classes=3,
           modes=("inference", "finetune_head", "finetune_full")):
    profile = build_task_profile(modality, task, num_classes=num_classes, num_samples=num_samples)
    return compile_model_report(records=records, profile=profile, policy=policy(), hardware=hardware,
                                modes=modes)


def item(**changes):
    data = {"repo_id": "acme/model", "suggested_mode": "finetune_full", "hardware_verdict": "FIT",
            "parameters": 86_000_000, "family": "vit", "knowledge": {"typical_input": "224x224 RGB"}}
    data.update(changes)
    return data


class PlanTests(unittest.TestCase):
    def test_full_finetune_transformer_on_gpu(self):
        plan = plan_training(item(), {"modality": "image", "task": "classification", "data_size": "medium",
                                      "num_samples": 10_000, "num_classes": 2},
                             {"best_gpu_gb": 12.0, "ram_gb": 32.0},
                             hardware_entry={"device": "gpu", "required": {"accelerator_gb": 2.0}})
        self.assertEqual(plan.approach, "finetune_full")
        self.assertEqual(plan.device, "gpu")
        self.assertIn("bf16", plan.precision)
        self.assertEqual(plan.learning_rate, [1e-5, 5e-5])
        self.assertEqual((plan.batch_size, plan.gradient_accumulation), (32, 1))
        self.assertEqual(plan.epochs, [2, 6])
        self.assertIn("hold-out", plan.validation)
        self.assertIn("binary: tune the decision threshold on validation", plan.imbalance)
        self.assertGreater(plan.time_estimate["hours_total"], 0)
        json.dumps(plan.to_dict())

    def test_cnn_small_data_cpu_and_tight(self):
        cnn = plan_training(item(family="resnet"), {"modality": "image", "task": "classification",
                                                    "data_size": "small", "num_samples": 500},
                            {"ram_gb": 16.0}, hardware_entry={"device": "cpu", "required": {}})
        self.assertEqual(cnn.device, "cpu")
        self.assertEqual(cnn.precision, "fp32")
        self.assertEqual(cnn.batch_size, 8)
        self.assertEqual(cnn.gradient_accumulation, 4)
        self.assertEqual(cnn.learning_rate, [1e-4, 1e-3])
        self.assertEqual(cnn.epochs, [15, 40])
        self.assertIn("5-fold", cnn.validation)
        self.assertTrue(any("gradual unfreezing" in n for n in cnn.notes))
        tight = plan_training(item(hardware_verdict="TIGHT"), {"modality": "text", "task": "classification"},
                              {"best_gpu_gb": 6.0}, hardware_entry={"device": "gpu",
                                                                     "required": {"accelerator_gb": 5.5}})
        self.assertEqual((tight.batch_size, tight.gradient_accumulation, tight.effective_batch), (4, 4, 16))
        self.assertTrue(any("tight" in n for n in tight.notes))
        half = plan_training(item(), {"modality": "image"}, {"best_gpu_gb": 12.0},
                             hardware_entry={"device": "gpu", "required": {"accelerator_gb": 5.0}})
        self.assertEqual(half.batch_size, 16)

    def test_head_features_and_unknown_hardware(self):
        head = plan_training(item(suggested_mode="finetune_head"), {"modality": "audio", "task": "classification",
                                                                     "data_size": "large", "num_samples": 50_000})
        self.assertEqual(head.approach, "finetune_head")
        self.assertEqual(head.learning_rate, [1e-3, 1e-2])
        self.assertEqual(head.epochs, [5, 15])
        self.assertEqual(head.device, "unknown")
        self.assertIn("SpecAugment (time / frequency masking)", head.augmentation)
        self.assertTrue(any("full fine-tuning usually scores higher" in n for n in head.notes))
        features = plan_training(item(suggested_mode="inference", family="deberta"),
                                 {"modality": "text", "task": "classification"}, {"best_gpu_gb": 8.0},
                                 hardware_entry={"device": "gpu"})
        self.assertEqual(features.approach, "features_plus_classical")
        self.assertEqual(features.learning_rate, [])
        self.assertEqual(features.epochs, [1, 1])
        self.assertIsNone(features.weight_decay)
        self.assertTrue(any("DeBERTa-v3" in n for n in features.notes))
        self.assertIn("max_length 256", features.input)

    def test_errors_and_time(self):
        with self.assertRaises(TrainingPlanError):
            plan_training({"x": 1})
        with self.assertRaises(TrainingPlanError):
            plan_training(item(), gpu_tflops=0)
        unknown = estimate_time(None, "image", 100, 10, "finetune_full", "gpu")
        self.assertIsNone(unknown["hours_total"])
        one = estimate_time(100_000_000, "text", 10_000, 3, "finetune_full", "gpu", gpu_tflops=10)
        # 6 * 1e8 * 256 * 1e4 / 1e13 / 3600 h per epoch
        self.assertAlmostEqual(one["hours_per_epoch"], round(6 * 1e8 * 256 * 1e4 / 1e13 / 3600, 3))
        self.assertAlmostEqual(one["hours_total"], round(one["hours_per_epoch"] * 3, 2), places=2)
        cpu = estimate_time(100_000_000, "text", 10_000, 3, "forward", "cpu", folds=5)
        self.assertGreater(cpu["hours_total"], one["hours_total"])
        with self.assertRaises(TrainingPlanError):
            estimate_time(1, "text", 1, 1, "forward", "cpu", cpu_tflops=-1)
        long = plan_training(item(parameters=3_000_000_000), {"modality": "video", "data_size": "large",
                                                               "num_samples": 100_000})
        self.assertTrue(any("above 24 h" in n for n in long.notes))

    def test_every_baseline_has_a_hint(self):
        self.assertEqual({b.baseline_id for b in BASELINES}, set(BASELINE_HINTS))
        self.assertIsNone(baseline_hint("nothing"))


class RecommendationTrainingTests(unittest.TestCase):
    def test_plans_attached_and_rendered(self):
        data = report([record("google/vit-base-patch16-224", 86_000_000, architectures=["ViTForImageClassification"]),
                       record("google/mobilenet_v2_1.0_224", 3_500_000)])
        result = recommend_from_report(data)
        plan = result.primary.training_plan
        self.assertEqual(plan["phase"], "11.3")
        self.assertEqual(plan["device"], "gpu")
        self.assertIn("5-fold", plan["validation"])
        self.assertTrue(result.baselines[0]["training_hint"])
        text = render_recommendation(result)
        self.assertIn("- Training plan: finetune_full on gpu", text)
        self.assertIn("- Rough time (upper epochs, all folds): about", text)
        self.assertIn("Start: 4-6 conv blocks", text)
        off = recommend_from_report(data, RecommendationConfig(training_plans=False))
        self.assertIsNone(off.primary.training_plan)
        for bad in (dict(gpu_tflops=0), dict(cpu_tflops=True), dict(gpu_tflops=1e9)):
            with self.assertRaises(RecommendationError):
                recommend_from_report(data, RecommendationConfig(**bad))

    def test_cpu_only_and_fallback_mode(self):
        data = report([record("acme/resnet-50", 25_000_000)], hardware=CPU_ONLY)
        plan = recommend_from_report(data).primary.training_plan
        self.assertEqual(plan["device"], "cpu")
        self.assertEqual(plan["precision"], "fp32")
        tiny = HardwareProfile(ram_gb=8.0, gpus=(GpuInfo("small", 4.0),), disk_free_gb=200.0, source="declared")
        big = report([record("big/vit-large", 1_000_000_000)], hardware=tiny)
        result = recommend_from_report(big)
        self.assertEqual(result.primary.suggested_mode, "finetune_head")
        self.assertEqual(result.primary.training_plan["approach"], "finetune_head")
        self.assertEqual(result.primary.training_plan["device"], "cpu")

    def test_provisional_items_get_plans_and_cli(self):
        profile = build_task_profile("text", "classification", num_samples=30_000, language="en")
        data = compile_model_report(records=[record("microsoft/deberta-v3-base", 184_000_000, "text-classification")],
                                    profile=profile, hardware=GPU, modes=("finetune_full",))
        result = recommend_from_report(data)
        self.assertEqual(result.status, "PROVISIONAL_ONLY")
        plan = result.provisional[0].training_plan
        self.assertEqual(plan["learning_rate"], [1e-5, 5e-5])
        self.assertEqual(plan["epochs"], [2, 3])
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            write_model_report(data, tmp / "d")
            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(cli_run(["recommend", "--report", str(tmp / "d"), "--gpu-tflops", "20",
                                          "--output-dir", str(tmp / "r")]), 0)
            saved = load_recommendation(tmp / "r")
            self.assertEqual(saved["phase"], RESULT_PHASE)
            self.assertEqual(saved["provisional"][0]["training_plan"]["time_estimate"]["device_tflops_assumed"], 20)
            self.assertEqual(saved["config"]["gpu_tflops"], 20)
            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(cli_run(["recommend", "--report", str(tmp / "d"), "--no-training-plan", "--json"]), 0)
            self.assertIsNone(json.loads(out.getvalue())["provisional"][0]["training_plan"])
            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(cli_run(["baselines", "--modality", "tabular", "--task", "classification"]), 0)
            self.assertIn("start: learning_rate 0.03-0.1", out.getvalue())


if __name__ == "__main__":
    unittest.main()
