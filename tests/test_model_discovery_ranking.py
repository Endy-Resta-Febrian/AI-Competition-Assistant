import io
import json
import tempfile
import unittest
import urllib.parse
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from pathlib import Path

from src.model_discovery import (
    DiscoveryConfig,
    DiscoveryTaskProfile,
    HubDiscoveryClient,
    LocalModelSource,
    RankingError,
    TaskProfileError,
    build_task_profile,
    discover_for_task,
    match_families,
    normalize_hub_model,
    normalize_task_name,
    plan_queries,
    rank_models,
    score_record,
    task_profile_from_mapping,
)
from src.model_discovery.__main__ import run as cli_run

NOW = datetime(2026, 12, 10, tzinfo=timezone.utc)
SHA = "e" * 40


def entry(repo_id, tag="image-classification", downloads=1000, params=None, arch=None,
          modified="2026-06-01T00:00:00.000Z", **extra):
    data = {"id": repo_id, "sha": SHA, "pipeline_tag": tag, "downloads": downloads,
            "lastModified": modified, "tags": ["license:apache-2.0"], "gated": False,
            "siblings": [{"rfilename": "model.safetensors"}]}
    if params is not None:
        data["safetensors"] = {"parameters": {"F32": params}}
    if arch:
        data["config"] = {"architectures": [arch]}
    data.update(extra)
    return data


def record(*args, **kwargs):
    return normalize_hub_model(entry(*args, **kwargs))


class FakeTransport:
    def __init__(self, by_query):
        self.by_query = by_query
        self.calls = []

    def __call__(self, url, headers, timeout):
        self.calls.append(url)
        params = dict(urllib.parse.parse_qsl(urllib.parse.urlparse(url).query))
        key = (params.get("pipeline_tag"), params.get("search"))
        return 200, json.dumps(self.by_query.get(key, [])).encode("utf-8")


class ProfileTests(unittest.TestCase):
    def test_project_task_names(self):
        self.assertEqual(normalize_task_name(None, "text_classification"), ("text", "classification"))
        self.assertEqual(normalize_task_name("vision", "object-detection"), ("image", "detection"))
        self.assertEqual(normalize_task_name("audio", "speech_recognition"), ("audio", "asr"))
        self.assertEqual(normalize_task_name(None, "image-classification"), ("image", "classification"))
        with self.assertRaises(TaskProfileError):
            normalize_task_name(None, "classification")
        with self.assertRaises(TaskProfileError):
            normalize_task_name("audio", "text_classification")
        with self.assertRaises(TaskProfileError):
            normalize_task_name("smell", "classification")

    def test_build_profile_validation(self):
        profile = build_task_profile("image", "classification", num_classes=3, num_samples=1200,
                                     image_size=[224, 224], gpu_vram_mb=6144)
        self.assertEqual(profile.memory_budget_gb, 6.0)
        self.assertEqual(profile.data_size, "small")
        self.assertEqual(profile.preferred_max_parameters, 100_000_000)
        self.assertIn("memory budget taken from GPU VRAM", profile.notes)
        for kwargs in ({"num_classes": 0}, {"num_samples": -5}, {"num_samples": 2.5},
                       {"memory_budget_gb": 0}, {"image_size": [224]}, {"language": "english"},
                       {"num_classes": True}):
            with self.subTest(kwargs=kwargs), self.assertRaises(TaskProfileError):
                build_task_profile("image", "classification", **kwargs)

    def test_profile_from_stage_mapping_ignores_content(self):
        data = {"task_type": "text_classification", "n_rows": 50000, "classes": ["pos", "neg", "neu"],
                "language": "ID", "columns": ["secret_column"], "sample_text": "private text",
                "path": "D:\\data\\train.csv"}
        profile = task_profile_from_mapping(data)
        self.assertEqual((profile.modality, profile.task), ("text", "classification"))
        self.assertEqual(profile.num_classes, 3)
        self.assertEqual(profile.language, "id")
        self.assertEqual(profile.data_size, "large")
        serialized = json.dumps(profile.to_dict())
        for private in ("secret_column", "private text", "train.csv", "pos"):
            self.assertNotIn(private, serialized)
        self.assertEqual(task_profile_from_mapping(
            {"modality": "image", "task": "classification", "label_distribution": {"a": 1, "b": 2}}
        ).num_classes, 2)
        with self.assertRaises(TaskProfileError):
            task_profile_from_mapping(["not", "a", "dict"])


class PlanTests(unittest.TestCase):
    def test_small_image_plan(self):
        plan = plan_queries(build_task_profile("image", "classification", num_samples=800))
        self.assertEqual(plan.expected_pipeline_tags, ("image-classification",))
        self.assertIn("image-feature-extraction", plan.related_pipeline_tags)
        keywords = [q.keywords for q in plan.queries]
        self.assertEqual(keywords, [(), ("mobilenet",), ("efficientnet",), ("resnet",), ()])
        self.assertEqual([q.pipeline_tag for q in plan.queries],
                         ["image-classification"] * 4 + ["image-feature-extraction"])
        self.assertIn("facebook/dinov2-base", plan.backbones)

    def test_large_data_and_family_limit(self):
        plan = plan_queries(build_task_profile("image", "classification", num_samples=100000),
                            max_family_queries=1)
        self.assertEqual([q.keywords for q in plan.queries], [(), ("convnext",), ()])
        with self.assertRaises(TaskProfileError):
            plan_queries(build_task_profile("image", "classification"), max_family_queries=9)

    def test_non_english_text_language_not_sent(self):
        profile = build_task_profile("text", "classification", num_samples=500, language="id")
        plan = plan_queries(profile)
        self.assertEqual(plan.families[:2], ("indobert", "xlm-roberta"))
        for query in plan.queries:
            params = dict(query.to_params())
            self.assertNotIn("language", params)
            self.assertNotEqual(params.get("search"), "id")
        self.assertTrue(any("ranking only" in r for r in plan.rationale))

    def test_regression_and_multimodal_tags(self):
        self.assertEqual(plan_queries(build_task_profile("image", "regression")).expected_pipeline_tags,
                         ("image-classification", "image-feature-extraction"))
        plan = plan_queries(build_task_profile("multimodal", "classification"), max_family_queries=0)
        self.assertEqual(len(plan.queries), 2)

    def test_profile_without_family_table(self):
        plan = plan_queries(build_task_profile("tabular", "forecasting"))
        self.assertEqual([q.keywords for q in plan.queries], [()])


class FamilyTests(unittest.TestCase):
    def test_specific_family_wins(self):
        self.assertEqual(match_families(record("acme/distilbert-base", "text-classification")), ("distilbert",))
        self.assertEqual(match_families(record("FacebookAI/xlm-roberta-base", "fill-mask")), ("xlm-roberta",))
        self.assertEqual(match_families(record("x/model", arch="ConvNextForImageClassification")), ("convnext",))
        self.assertEqual(match_families(record("x/plain-model")), ())


class ScoreTests(unittest.TestCase):
    def setUp(self):
        self.profile = build_task_profile("image", "classification", num_samples=1000, memory_budget_gb=1.0)

    def test_components_and_reasons(self):
        score, components, reasons, flags = score_record(
            record("acme/mobilenet-v3", params=2_000_000, downloads=10 ** 7), self.profile, reference_time=NOW)
        self.assertEqual(components["task"], 1.0)
        self.assertEqual(components["family"], 1.0)
        self.assertEqual(components["size"], 1.0)
        self.assertEqual(components["popularity"], 1.0)
        self.assertEqual(components["recency"], 1.0)
        self.assertEqual(components["local"], 0.0)
        self.assertNotIn("language", components)
        self.assertEqual(components["origin"], 0.2)  # a finished classifier
        self.assertLess(score, 0.8)
        self.assertIn("competition status UNKNOWN (not cleared)", flags)
        self.assertTrue(any("within the 1 GB budget" in r for r in reasons))

    def test_size_budget_and_large_model_for_small_data(self):
        _, components, _, flags = score_record(record("a/vit-huge", params=600_000_000), self.profile,
                                               reference_time=NOW)
        self.assertEqual(components["size"], 0.0)
        self.assertIn("exceeds memory budget", flags)
        profile = build_task_profile("image", "classification", num_samples=1000)
        _, components, reasons, _ = score_record(record("a/vit-big", params=300_000_000), profile,
                                                 reference_time=NOW)
        self.assertEqual(components["size"], 0.5)
        self.assertTrue(any("large for small data" in r for r in reasons))
        _, components, _, flags = score_record(record("a/unknown-size"), profile, reference_time=NOW)
        self.assertEqual(components["size"], 0.4)
        self.assertIn("size unknown", flags)

    def test_related_and_unknown_tags_and_recency(self):
        _, related, _, _ = score_record(record("a/b", "image-feature-extraction"), self.profile)
        self.assertEqual(related["task"], 0.6)
        _, none, _, flags = score_record(normalize_hub_model({"id": "a/c"}), self.profile)
        self.assertEqual(none["task"], 0.1)
        self.assertEqual(none["recency"], 0.3)
        self.assertIn("no license", flags)
        _, old, _, _ = score_record(record("a/d", modified="2020-01-01T00:00:00Z"), self.profile,
                                    reference_time=NOW)
        self.assertEqual(old["recency"], 0.3)

    def test_language_component(self):
        profile = build_task_profile("text", "classification", language="id")
        _, c1, _, _ = score_record(record("a/indobert", "text-classification", cardData={"language": ["id"]}),
                                   profile)
        _, c2, _, _ = score_record(record("a/xlmr", "text-classification", tags=["multilingual"]), profile)
        _, c3, _, _ = score_record(record("a/en", "text-classification", cardData={"language": "en"}), profile)
        self.assertEqual((c1["language"], c2["language"], c3["language"]), (1.0, 0.7, 0.0))

    def test_weights_validation(self):
        with self.assertRaises(RankingError):
            score_record(record("a/b"), self.profile, weights={"magic": 1})
        with self.assertRaises(RankingError):
            score_record(record("a/b"), self.profile, weights={"task": -1})
        with self.assertRaises(RankingError):
            score_record(record("a/b"), self.profile, weights={k: 0 for k in
                         ("task", "family", "size", "popularity", "recency", "metadata", "language", "local", "origin")})
        with self.assertRaises(RankingError):
            score_record(record("a/b"), {"modality": "image"})


class RankTests(unittest.TestCase):
    def setUp(self):
        self.profile = build_task_profile("image", "classification", num_samples=1000, memory_budget_gb=2.0)

    def test_order_exclusions_and_flags(self):
        records = [
            record("z/plain-classifier", downloads=10 ** 6),
            record("a/efficientnet-b0", params=5_000_000, downloads=5000),
            record("b/bert-text", "text-classification", downloads=10 ** 8),
            record("c/disabled-net", disabled=True),
            record("d/mobilenet-gated", params=3_000_000, gated="manual"),
            record("a/efficientnet-b0", params=5_000_000, downloads=5000),  # duplicate
        ]
        result = rank_models(records, self.profile, reference_time=NOW)
        order = [r.record.repo_id for r in result.ranked]
        self.assertEqual(order, ["d/mobilenet-gated", "a/efficientnet-b0", "z/plain-classifier"])
        self.assertEqual([r.rank for r in result.ranked], [1, 2, 3])
        excluded = dict(result.excluded)
        self.assertIn("different modality", excluded["b/bert-text"])
        self.assertEqual(excluded["c/disabled-net"], "disabled on the Hub")
        self.assertIn("gated (manual)", result.ranked[0].flags)
        loose = rank_models(records, self.profile, reference_time=NOW, strict_modality=False, top=2)
        self.assertEqual(len(loose.ranked), 2)
        self.assertNotIn("b/bert-text", dict(loose.excluded))

    def test_deterministic_ties(self):
        records = [record("b/same"), record("a/same")]
        order = [r.record.repo_id for r in rank_models(records, self.profile, reference_time=NOW).ranked]
        self.assertEqual(order, ["a/same", "b/same"])
        with self.assertRaises(RankingError):
            rank_models(records, self.profile, top=0)

    def test_ranking_never_grants_permission(self):
        result = rank_models([record("a/efficientnet-b0", params=5_000_000)], self.profile)
        top = result.ranked[0]
        self.assertEqual(top.record.competition_status, "UNKNOWN")
        self.assertFalse(top.record.is_usable_for_competition)
        self.assertEqual(top.to_dict()["record"]["competition_status"], "UNKNOWN")


class DiscoverForTaskTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.profile = build_task_profile("image", "classification", num_samples=1000)
        self.transport = FakeTransport({
            ("image-classification", None): [entry("google/vit-base", params=86_000_000, downloads=10 ** 6),
                                             entry("acme/mobilenet-small", params=2_500_000)],
            ("image-classification", "mobilenet"): [entry("acme/mobilenet-small", params=2_500_000),
                                                    entry("other/mobilenet-v2", params=3_500_000)],
            ("image-classification", "efficientnet"): [entry("x/efficientnet-b0", params=5_300_000)],
        })

    def tearDown(self):
        self._tmp.cleanup()

    def client(self, online=True, local=None):
        return HubDiscoveryClient(DiscoveryConfig(allow_network=online, cache_dir=self.tmp / "cache"),
                                  transport=self.transport, local_source=local)

    def test_online_then_offline_from_cache(self):
        report = discover_for_task(self.client(), self.profile, reference_time=NOW)
        searches = [url for url in self.transport.calls if "/api/models?" in url]
        self.assertEqual(len(searches), 5)
        self.assertEqual(len(self.transport.calls), 9)  # and the four known models
        ids = [r.record.repo_id for r in report.ranking.ranked]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(set(ids), {"google/vit-base", "acme/mobilenet-small", "other/mobilenet-v2",
                                    "x/efficientnet-b0"})
        self.assertEqual(ids[0], "acme/mobilenet-small")
        self.assertTrue(report.network_used)
        data = report.to_dict()
        self.assertIn("not competition permission", data["disclaimer"])
        self.assertEqual(data["phase"], "10.2")
        for url in self.transport.calls:
            self.assertTrue(url.startswith("https://huggingface.co/api/models"))

        calls = len(self.transport.calls)
        offline = discover_for_task(self.client(online=False), self.profile, reference_time=NOW)
        self.assertEqual(len(self.transport.calls), calls)
        self.assertFalse(offline.network_used)
        self.assertEqual([r.record.repo_id for r in offline.ranking.ranked], ids)

    def test_offline_without_cache_uses_local_models(self):
        folder = self.tmp / "models" / "my-efficientnet"
        folder.mkdir(parents=True)
        (folder / "README.md").write_text("---\npipeline_tag: image-classification\n---\n", encoding="utf-8")
        (folder / "model.onnx").write_bytes(b"\0" * 16)
        report = discover_for_task(self.client(online=False, local=LocalModelSource(self.tmp / "models")),
                                   self.profile)
        self.assertEqual(self.transport.calls, [])
        self.assertEqual([r.record.repo_id for r in report.ranking.ranked], ["my-efficientnet"])
        self.assertEqual(report.ranking.ranked[0].components["local"], 1.0)
        self.assertTrue(all(v == "none" for v in report.origin.values()))
        self.assertTrue(any("network is disabled" in w for w in report.warnings))

    def test_requires_client(self):
        with self.assertRaises(RankingError):
            discover_for_task(object(), self.profile)


class DiscoverCliTests(unittest.TestCase):
    def run_cli(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = cli_run(argv)
        return code, out.getvalue(), err.getvalue()

    def test_plan_only_and_offline_discover(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, out, _ = self.run_cli(["discover", "--modality", "audio", "--task", "classification",
                                         "--plan-only"])
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(out)["expected_pipeline_tags"], ["audio-classification"])
            code, out, _ = self.run_cli(["discover", "--modality", "image", "--task", "classification",
                                         "--cache-dir", str(Path(tmp) / "c")])
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(out)["ranked"], [])

    def test_profile_json_and_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "profile.json"
            path.write_text(json.dumps({"task_type": "text_classification", "n_rows": 300}), encoding="utf-8")
            code, out, _ = self.run_cli(["discover", "--profile-json", str(path), "--plan-only"])
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(out)["profile"]["data_size"], "small")
            code, _, err = self.run_cli(["discover", "--task", "classification", "--plan-only"])
            self.assertEqual(code, 2)
            self.assertIn("needs a modality", err)
            code, _, err = self.run_cli(["discover", "--profile-json", str(Path(tmp) / "missing.json")])
            self.assertEqual(code, 2)

    def test_hub_commands_still_dispatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, out, _ = self.run_cli(["search", "--task", "image-classification",
                                         "--cache-dir", str(Path(tmp) / "c")])
            self.assertEqual(code, 0)
            self.assertEqual(json.loads(out)["phase"], "10.1")


if __name__ == "__main__":
    unittest.main()
