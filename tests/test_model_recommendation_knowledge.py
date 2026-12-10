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
from src.model_discovery.task_profile import ARCHITECTURE_FAMILIES, FAMILY_TOKENS
from src.model_recommendation import (
    BASELINES,
    FAMILY_PROFILES,
    KnowledgeError,
    RecommendationConfig,
    RecommendationError,
    baseline_dicts,
    family_notes,
    knowledge_for,
    list_families,
    load_recommendation,
    match_family,
    pretrained_status_of,
    recommend_baselines,
    recommend_from_report,
    render_recommendation,
)
from src.model_recommendation.__main__ import run as cli_run
from src.model_recommendation.recommender import RESULT_PHASE

SHA = "4" * 40
GPU = HardwareProfile(ram_gb=32.0, gpus=(GpuInfo("RTX", 12.0),), disk_free_gb=200.0, source="declared")


def record(repo_id, params=5_000_000, architectures=None, pipeline_tag="image-classification"):
    data = {"id": repo_id, "sha": SHA, "pipeline_tag": pipeline_tag, "gated": False, "downloads": 1000,
            "lastModified": "2026-06-01T00:00:00Z", "cardData": {"license": "apache-2.0", "datasets": ["imagenet-1k"]},
            "safetensors": {"parameters": {"F32": params}},
            "siblings": [{"rfilename": "README.md"}, {"rfilename": "model.safetensors", "size": params * 4}]}
    if architectures:
        data["config"] = {"architectures": list(architectures)}
    return normalize_hub_model(data)


def policy(pretrained="ALLOWED", verified=True):
    data = policy_template()
    data.update({"verified_by_user": verified, "rules_source": "test",
                 "pretrained_models": {"status": pretrained},
                 "external_data": {"status": "ALLOWED", "applies_to_pretrained_weights": True},
                 "licenses": {"default": "ALLOWED"}})
    return policy_from_dict(data)


def report(records, pol, num_samples=800, modality="image", task="classification"):
    profile = build_task_profile(modality, task, num_samples=num_samples)
    return compile_model_report(records=records, profile=profile, policy=pol, hardware=GPU,
                                modes=("inference", "finetune_full"))


class KnowledgeBaseTests(unittest.TestCase):
    def test_tables_are_consistent(self):
        stage10 = {name for lists in ARCHITECTURE_FAMILIES.values() for group in lists for name in group}
        self.assertEqual(stage10 - set(FAMILY_PROFILES), set(), "every Stage 10 family has a profile")
        self.assertTrue(set(FAMILY_PROFILES) <= set(FAMILY_TOKENS))
        for profile in FAMILY_PROFILES.values():
            self.assertIn(profile.speed, ("fast", "medium", "slow"))
            self.assertTrue(set(profile.data_sizes) <= {"small", "medium", "large"} and profile.data_sizes)
            self.assertLessEqual(profile.params_m[0], profile.params_m[1])
            self.assertTrue(profile.strengths and profile.weaknesses and profile.tasks)
            json.dumps(profile.to_dict())
        ids = [b.baseline_id for b in BASELINES]
        self.assertEqual(len(ids), len(set(ids)))
        for baseline in BASELINES:
            self.assertFalse(baseline.to_dict()["requires_pretrained"])
        for modality, task in ARCHITECTURE_FAMILIES:
            if (modality, task) in (("image", "detection"), ("image", "segmentation"), ("text", "ner"),
                                    ("text", "regression")) or task in ("classification", "regression") \
                    and modality != "multimodal" or (modality, task) == ("multimodal", "classification"):
                self.assertTrue(recommend_baselines(modality, task), (modality, task))

    def test_match_family(self):
        cases = [
            ("google/vit-base-patch16-224", ["ViTForImageClassification"], "vit"),
            ("apple/fastvit-t8", [], None),
            ("indobenchmark/indobert-base-p1", ["BertForPreTraining"], "indobert"),
            ("microsoft/mdeberta-v3-base", ["DebertaV2ForMaskedLM"], "mdeberta"),
            ("facebook/detr-resnet-50", ["DetrForObjectDetection"], "detr"),
            ("facebook/detr-resnet-50", [], "detr"),
            ("PekingU/rtdetr_r50vd", ["RTDetrForObjectDetection"], "rt-detr"),
            ("openai/clip-vit-base-patch32", ["CLIPModel"], "clip"),
            ("microsoft/xclip-base-patch32", [], "x-clip"),
            ("intfloat/multilingual-e5-small", ["BertModel"], "e5"),
            ("sentence-transformers/all-MiniLM-L6-v2", ["BertModel"], "minilm"),
            ("acme/vit-thing", ["ResNetForImageClassification"], "resnet"),
            ("MIT/ast-finetuned-audioset-10-10-0.4593", ["ASTForAudioClassification"], "ast"),
            ("timm/resnet50.a1_in1k", [], "resnet"),
            ("foo/bar", [], None),
        ]
        for repo_id, architectures, expected in cases:
            found = match_family(repo_id, architectures)
            self.assertEqual(found.family if found else None, expected, repo_id)
        with self.assertRaises(KnowledgeError):
            match_family(None)
        self.assertIsNone(knowledge_for("foo/bar"))
        self.assertEqual(knowledge_for("google/vit-base")["family"], "vit")

    def test_family_notes(self):
        vit = FAMILY_PROFILES["vit"]
        notes = family_notes(vit, "image", "classification", "small")
        self.assertEqual(len(notes), 1)
        self.assertIn("this dataset is small", notes[0])
        self.assertEqual(family_notes(vit, "image", "classification", "large"), [])
        self.assertEqual(len(family_notes(vit, "text", "ner", "medium")), 2)
        self.assertIn("not in the Phase 11.2 knowledge base", family_notes(None)[0])

    def test_baselines_and_families(self):
        tab = recommend_baselines("tabular", "classification", "medium")
        self.assertEqual(tab[0].baseline_id, "tab_gbdt")
        text = baseline_dicts("text", "classification", "large", 5)
        self.assertEqual(text[0]["project_module"], "src/nlp/text_baseline.py")
        small_first = recommend_baselines("image", "classification", "large", 5)
        self.assertEqual(small_first[0].baseline_id, "img_small_cnn")
        noted = baseline_dicts("image", "classification", "large", 5)
        self.assertIn("note", noted[1])
        self.assertEqual(recommend_baselines("audio", "asr"), [])
        self.assertEqual(len(recommend_baselines("tabular", "regression", limit=1)), 1)
        for bad in ((None, "classification"), ("image", "classification", None, -1)):
            with self.assertRaises(KnowledgeError):
                recommend_baselines(*bad)
        self.assertTrue(all(p.modality == "audio" for p in list_families("audio")))
        self.assertIn("segformer", [p.family for p in list_families("image", "segmentation")])


class RecommendationIntegrationTests(unittest.TestCase):
    def test_family_annotation_and_small_data_caution(self):
        data = report([record("google/vit-base-patch16-224", 86_000_000, ["ViTForImageClassification"]),
                       record("google/mobilenet_v2_1.0_224", 3_500_000)], policy())
        result = recommend_from_report(data, RecommendationConfig(alternatives=3))
        items = {i.repo_id: i for i in [result.primary] + result.alternatives}
        vit = items["google/vit-base-patch16-224"]
        self.assertEqual(vit.family, "vit")
        self.assertEqual(vit.knowledge["speed"], "medium")
        self.assertTrue(any("this dataset is small" in c for c in vit.cautions))
        mobile = items["google/mobilenet_v2_1.0_224"]
        self.assertEqual(mobile.family, "mobilenet")
        self.assertFalse(any("this dataset is" in c for c in mobile.cautions))
        self.assertEqual(result.pretrained_status, "ALLOWED")
        self.assertEqual([b["baseline_id"] for b in result.baselines], ["img_small_cnn", "img_features_gbdt"])
        out = result.to_dict()
        json.dumps(out)
        self.assertEqual(out["phase"], RESULT_PHASE)
        self.assertEqual(out["summary"]["baselines"], 2)
        text = render_recommendation(result)
        self.assertIn("## Non-pretrained baselines", text)
        self.assertIn("- Family: vit", text)

    def test_pretrained_prohibited_gives_baseline_only(self):
        data = report([record("google/vit-base-patch16-224", 86_000_000)], policy(pretrained="PROHIBITED"))
        self.assertEqual(pretrained_status_of(data), "PROHIBITED")
        result = recommend_from_report(data)
        self.assertEqual(result.status, "BASELINE_ONLY")
        self.assertIsNone(result.primary)
        self.assertEqual(result.provisional, [])
        self.assertIn("PROHIBITS pretrained models", result.headline())
        self.assertTrue(any("PROHIBITS pretrained" in w for w in result.warnings))
        none = recommend_from_report(data, RecommendationConfig(baselines=0))
        self.assertEqual(none.status, "NO_ELIGIBLE_MODEL")
        self.assertEqual(none.baselines, [])

    def test_no_policy_keeps_provisional_and_lists_baselines(self):
        result = recommend_from_report(report([record("google/vit-base-patch16-224")], None))
        self.assertEqual(result.status, "PROVISIONAL_ONLY")
        self.assertEqual(result.pretrained_status, "UNKNOWN")
        self.assertTrue(result.baselines)

    def test_no_profile_warns(self):
        data = compile_model_report(records=[record("google/vit-base")], policy=policy(), hardware=GPU)
        result = recommend_from_report(data)
        self.assertEqual(result.baselines, [])
        self.assertTrue(any("no task profile" in w for w in result.warnings))
        with self.assertRaises(RecommendationError):
            RecommendationConfig(baselines=21).validate()

    def test_reads_phase_11_1_files_and_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            old = {"phase": "11.1", "status": "RECOMMENDED"}
            (tmp / "old").mkdir()
            (tmp / "old" / "model_recommendation.json").write_text(json.dumps(old), encoding="utf-8")
            self.assertEqual(load_recommendation(tmp / "old")["phase"], "11.1")
            write_model_report(report([record("google/vit-base")], policy(pretrained="PROHIBITED")), tmp / "d")
            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(cli_run(["recommend", "--report", str(tmp / "d"), "--output-dir",
                                          str(tmp / "r")]), 0)
            self.assertIn("PROHIBITS pretrained", out.getvalue())
            self.assertEqual(load_recommendation(tmp / "r")["status"], "BASELINE_ONLY")
            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(cli_run(["recommend", "--report", str(tmp / "d"), "--baselines", "0",
                                          "--json"]), 0)
            self.assertEqual(json.loads(out.getvalue())["baselines"], [])
            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(cli_run(["families", "--modality", "text", "--task", "ner"]), 0)
                self.assertEqual(cli_run(["baselines", "--modality", "tabular", "--task", "classification",
                                          "--data-size", "small"]), 0)
                self.assertEqual(cli_run(["baselines", "--modality", "audio", "--task", "asr"]), 0)
                self.assertEqual(cli_run(["families", "--modality", "nothing"]), 0)
            text = out.getvalue()
            self.assertIn("deberta [text]", text)
            self.assertIn("tab_gbdt: Gradient boosting", text)
            self.assertIn("no non-pretrained baseline", text)
            err = io.StringIO()
            with redirect_stderr(err):
                self.assertEqual(cli_run(["baselines", "--modality", "image", "--task", "classification",
                                          "--limit", "-1"]), 2)


if __name__ == "__main__":
    unittest.main()
