"""General models come before finished classifiers, sizes are filled in, a busy Hub is asked again."""
import json
import tempfile
import unittest
import urllib.parse
from pathlib import Path

from src.model_discovery import (
    DiscoveryConfig,
    HubDiscoveryClient,
    build_task_profile,
    discover_for_task,
    normalize_hub_model,
    rank_models,
)
from src.model_discovery.discovery_report import compile_model_report
from src.model_discovery.hub_client import DiscoveryNetworkError, retry_wait
from src.pretrained.models import MODELS, TEXT_MODELS


def model(name, tag, arch=None, params=86_000_000, downloads=10 ** 6, tags=(), **extra):
    data = {"id": name, "sha": "a" * 40, "pipeline_tag": tag, "downloads": downloads, "gated": False,
            "author": name.split("/")[0], "tags": ["license:apache-2.0", *tags],
            "lastModified": "2026-06-01T00:00:00.000Z", "siblings": [{"rfilename": "model.safetensors"}]}
    if arch:
        data["config"] = {"architectures": [arch]}
    if params:
        data["safetensors"] = {"parameters": {"F32": params}}
    return {**data, **extra}


class Hub:
    """Fake Hub: search results per pipeline tag, models by name, statuses to answer first."""

    def __init__(self, searches=None, models=(), first=()):
        self.searches, self.first = searches or {}, list(first)
        self.models = {m["id"]: m for m in models}
        self.calls = []

    def __call__(self, url, headers, timeout):
        self.calls.append(url)
        if self.first:
            return self.first.pop(0)
        parsed = urllib.parse.urlparse(url)
        if parsed.path != "/api/models":
            found = self.models.get(parsed.path.removeprefix("/api/models/"))
            return (200, json.dumps(found).encode()) if found else (404, b"")
        query = dict(urllib.parse.parse_qsl(parsed.query))
        found = [] if "search" in query else self.searches.get(query.get("pipeline_tag"), [])
        return 200, json.dumps(found).encode()


class Base(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.cache = Path(folder.name)
        self.waits = []

    def client(self, hub, **config):
        return HubDiscoveryClient(DiscoveryConfig(allow_network=True, cache_dir=self.cache, **config),
                                  transport=hub, sleep=self.waits.append)


class StartingPointTests(Base):
    def test_general_model_before_a_popular_finished_classifier(self):
        hub = Hub({"image-classification": [
            model("x/unsafe-image-detector", "image-classification", "ViTForImageClassification", downloads=10 ** 7),
            model("y/face-expression", "image-classification", "ViTForImageClassification",
                  tags=["base_model:finetune:google/vit-base-patch16-224"]),
            model("google/vit-base-patch16-224", "image-classification", "ViTForImageClassification",
                  tags=["dataset:imagenet-1k"])]},
            [model("facebook/dinov2-base", "image-feature-extraction", "Dinov2Model")])
        ranked = discover_for_task(self.client(hub), build_task_profile("image", "classification")).ranking.ranked
        self.assertEqual([r.record.repo_id for r in ranked][:2],
                         ["facebook/dinov2-base", "google/vit-base-patch16-224"])
        flag = "trained for other labels: check the model card"
        self.assertEqual([flag in r.flags for r in ranked], [False, False, True, True])

    def test_indonesian_text(self):
        records = [normalize_hub_model(m) for m in (
            model("z/reranker", "text-classification", "XLMRobertaForSequenceClassification", downloads=10 ** 7),
            model("FacebookAI/xlm-roberta-base", "fill-mask", "XLMRobertaForMaskedLM", downloads=10 ** 7,
                  tags=["multilingual"]),
            model("indobenchmark/indobert-base-p1", "feature-extraction", "BertModel", downloads=10 ** 5,
                  cardData={"language": "id"}))]
        profile = build_task_profile("text", "classification", language="id")
        self.assertEqual([r.record.repo_id for r in rank_models(records, profile).ranked],
                         ["indobenchmark/indobert-base-p1", "FacebookAI/xlm-roberta-base", "z/reranker"])

    def test_other_tasks_keep_their_finished_models(self):
        for modality, task in (("audio", "asr"), ("image", "detection")):
            profile = build_task_profile(modality, task)
            self.assertEqual(profile.backbones(), ())
        ranked = rank_models([normalize_hub_model(model("a/whisper", "automatic-speech-recognition"))],
                             build_task_profile("audio", "asr")).ranked
        self.assertNotIn("origin", ranked[0].components)

    def test_the_models_that_the_repo_can_run_are_known(self):
        image, video = (build_task_profile(m, "classification").backbones() for m in ("image", "video"))
        text = build_task_profile("text", "classification", language="id").backbones()
        self.assertTrue({MODELS["dinov2-base"].repo, MODELS["siglip2-base"].repo} <= set(image))
        self.assertIn(MODELS["vjepa2-large"].repo, video)
        self.assertTrue({TEXT_MODELS[n].repo for n in ("indobert", "indolem", "nusabert")} <= set(text))


class SizeTests(Base):
    def test_search_asks_for_the_size(self):
        hub = Hub()
        self.client(hub).search("image-classification")
        self.assertIn(("expand[]", "safetensors"), urllib.parse.parse_qsl(urllib.parse.urlparse(hub.calls[0]).query))

    def test_missing_size_is_looked_up(self):
        files = [{"rfilename": "pytorch_model.bin", "size": 400_000_000}]
        name = "google/some-vit"
        hub = Hub({"image-classification": [model(name, "image-classification", params=None)]},
                  [model(name, "image-classification", params=None, siblings=files)])
        ranked = discover_for_task(self.client(hub), build_task_profile("image", "classification")).ranking.ranked
        self.assertEqual(ranked[0].record.hardware.weight_bytes, 400_000_000)
        self.assertNotIn("size unknown", ranked[0].flags)


class BusyHubTests(Base):
    def test_waits_as_long_as_the_hub_says(self):
        self.assertEqual(retry_wait({"RateLimit": '"api";r=0;t=48'}, 0), 49)
        self.assertEqual(retry_wait({"Retry-After": "7"}, 0), 8)
        self.assertEqual(retry_wait({"RateLimit": '"api";r=345;t=221'}, 1), 5)
        self.assertEqual(retry_wait(None, 0), 2)

    def test_asked_again_until_it_answers(self):
        hub = Hub({"image-classification": [model("a/b", "image-classification")]},
                  first=[(429, b"", {"ratelimit": '"api";r=0;t=48'}), (503, b"")])
        result = self.client(hub).search("image-classification")
        self.assertEqual([r.repo_id for r in result.records], ["a/b"])
        self.assertEqual(self.waits, [49, 5])

    def test_gives_up_in_the_end_and_never_repeats_a_refusal(self):
        with self.assertRaisesRegex(DiscoveryNetworkError, "429.*too many requests"):
            self.client(Hub(first=[(429, b"")] * 9)).search("image-classification")
        self.assertEqual(self.waits, [2, 5, 15, 30])
        self.waits.clear()
        with self.assertRaises(DiscoveryNetworkError):
            self.client(Hub(first=[(403, b"")])).search("image-classification")
        self.assertEqual(self.waits, [])

    def test_one_failed_search_does_not_lose_the_others(self):
        hub = Hub({"image-classification": [model("a/b", "image-classification")],
                   "image-feature-extraction": []})
        profile = build_task_profile("image", "classification")

        def flaky(url, headers, timeout):
            return (429, b"") if "search=" in url else hub(url, headers, timeout)
        report = discover_for_task(self.client(flaky), profile)
        self.assertEqual([r.record.repo_id for r in report.ranking.ranked], ["a/b"])
        self.assertTrue(any("429" in w for w in report.warnings))
        with self.assertRaises(DiscoveryNetworkError):
            discover_for_task(HubDiscoveryClient(
                DiscoveryConfig(allow_network=True, use_cache=False), transport=lambda *a: (429, b""),
                sleep=self.waits.append), profile)


class BaseModelTests(Base):
    def test_relation_is_not_part_of_the_name(self):
        record = normalize_hub_model(model("a/b", "text-classification", tags=[
            "base_model:indolem/indobert-base-uncased", "base_model:finetune:indolem/indobert-base-uncased"]))
        self.assertEqual(record.base_models, ("indolem/indobert-base-uncased",))
        self.assertEqual(record.base_model_relation, "finetune")
        self.assertEqual(type(record).from_dict(record.to_dict()), record)
        plain = normalize_hub_model(model("a/c", "text-classification", cardData={"base_model": ["x/y"]}))
        self.assertEqual((plain.base_models, plain.base_model_relation), (("x/y",), None))

    def test_licence_of_the_base_model_reaches_the_report(self):
        records = [normalize_hub_model(model(f"a/tuned{i}", "text-classification",
                                             tags=["base_model:finetune:meta/base"])) for i in range(2)]
        hub = Hub(models=[model("meta/base", "fill-mask", tags=["license:cc-by-nc-4.0"])])
        hub.models["meta/base"]["tags"].remove("license:apache-2.0")
        report = compile_model_report(records=records, client=self.client(hub))
        self.assertEqual(len(hub.calls), 1)
        for entry in report["models"]:
            self.assertEqual(entry["metadata"]["lineage"][0]["license"], "cc-by-nc-4.0")
            self.assertTrue(any("more restrictive license" in f for f in entry["flags"]))


if __name__ == "__main__":
    unittest.main()
