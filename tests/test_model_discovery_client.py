import io
import json
import tempfile
import unittest
import urllib.parse
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from src.model_discovery import (
    DiscoveryCache,
    DiscoveryConfig,
    DiscoveryError,
    DiscoveryNetworkError,
    DiscoveryOfflineError,
    DiscoveryQueryError,
    HubDiscoveryClient,
    LocalModelSource,
    ModelNotFoundError,
    build_queries,
    resolve_pipeline_tags,
)
from src.model_discovery import hub_client

SHA = "c" * 40


def hub_entry(repo_id, tag="image-classification", **extra):
    entry = {"id": repo_id, "sha": SHA, "pipeline_tag": tag, "downloads": 10,
             "tags": ["license:mit"], "gated": False}
    entry.update(extra)
    return entry


class FakeTransport:
    """Records every request; answers from a dict of path -> (status, payload)."""

    def __init__(self, routes=None, default=(200, [])):
        self.routes = routes or {}
        self.default = default
        self.calls = []

    def __call__(self, url, headers, timeout):
        self.calls.append((url, dict(headers), timeout))
        parsed = urllib.parse.urlparse(url)
        status, payload = self.routes.get(parsed.path, self.default)
        if isinstance(payload, Exception):
            raise payload
        body = payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8")
        return status, body

    def params(self, index=0):
        return dict(urllib.parse.parse_qsl(urllib.parse.urlparse(self.calls[index][0]).query))


class ClientTestCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.cache_dir = self.tmp / "cache"

    def tearDown(self):
        self._tmp.cleanup()

    def client(self, transport, online=True, **config):
        return HubDiscoveryClient(
            DiscoveryConfig(allow_network=online, cache_dir=self.cache_dir, **config),
            transport=transport, sleep=lambda seconds: None)


class QueryTests(unittest.TestCase):
    def test_project_task_aliases(self):
        self.assertEqual(resolve_pipeline_tags("classification", "image"), ("image-classification",))
        self.assertEqual(resolve_pipeline_tags("asr", "audio"), ("automatic-speech-recognition",))
        self.assertEqual(resolve_pipeline_tags("video-classification"), ("video-classification",))
        self.assertEqual(resolve_pipeline_tags(None), ())

    def test_task_errors(self):
        with self.assertRaises(DiscoveryQueryError):
            resolve_pipeline_tags("classification")  # needs a modality
        with self.assertRaises(DiscoveryQueryError):
            resolve_pipeline_tags("text-classification", "audio")
        with self.assertRaises(DiscoveryQueryError):
            resolve_pipeline_tags("juggling", "image")

    def test_privacy_guard_refuses_paths_urls_emails_and_free_text(self):
        refused = ["D:\\data\\train.csv", "/home/user/data", "https://example.com", "someone@example.com",
                   "user: please find", "x" * 80, "one two three four", "Label=rusak;", "../secret"]
        for keyword in refused:
            with self.subTest(keyword=keyword), self.assertRaises(DiscoveryQueryError):
                build_queries("image-classification", keywords=[keyword])

    def test_allowed_keywords_and_params(self):
        (query,) = build_queries("classification", "image", ["ViT", "efficientnet b0"], library="timm",
                                 sort="likes", limit=5)
        params = dict(query.to_params())
        self.assertEqual(params["search"], "vit efficientnet b0")
        self.assertEqual(params["pipeline_tag"], "image-classification")
        self.assertEqual(params["filter"], "timm")
        self.assertEqual(params["sort"], "likes")
        self.assertEqual(params["limit"], "5")
        self.assertEqual(query.modality, "image")

    def test_other_validation(self):
        for kwargs in ({"limit": 0}, {"limit": 1000}, {"limit": True}, {"sort": "random"},
                       {"library": "mystery"}, {"author": "bad author"}, {"modality": "smell"},
                       {"keywords": ["a", "b", "c", "d", "e", "f"]}):
            with self.subTest(kwargs=kwargs), self.assertRaises(DiscoveryQueryError):
                build_queries(task="image-classification", **kwargs)
        with self.assertRaises(DiscoveryQueryError):
            build_queries()

    def test_multimodal_alias_gives_several_queries(self):
        queries = build_queries("classification", "multimodal")
        self.assertEqual([q.pipeline_tag for q in queries],
                         ["zero-shot-image-classification", "image-text-to-text"])


class ConfigTests(unittest.TestCase):
    def test_defaults_are_offline_and_no_weights(self):
        config = DiscoveryConfig()
        self.assertFalse(config.allow_network)
        self.assertFalse(config.download_weights)

    def test_refuses_weight_download_and_unsafe_endpoints(self):
        with self.assertRaises(DiscoveryError):
            DiscoveryConfig(download_weights=True)
        for endpoint in ("http://huggingface.co", "ftp://x", "https://hf.co/api", "https://u:p@hf.co"):
            with self.subTest(endpoint=endpoint), self.assertRaises(DiscoveryError):
                DiscoveryConfig(endpoint=endpoint)
        DiscoveryConfig(endpoint="http://localhost:8080")


class SearchTests(ClientTestCase):
    def test_online_search_normalises_and_caches(self):
        transport = FakeTransport({"/api/models": (200, [hub_entry("a/one"), hub_entry("b/two"),
                                                         {"no": "id"}])})
        client = self.client(transport)
        result = client.search("classification", "image", ["vit"], limit=10)
        self.assertEqual([r.repo_id for r in result.records], ["a/one", "b/two"])
        self.assertTrue(result.network_used)
        self.assertEqual(result.origin, {"image-classification": "network"})
        self.assertTrue(any("skipped malformed" in w for w in result.warnings))
        self.assertEqual(len(transport.calls), 1)
        url, headers, _ = transport.calls[0]
        self.assertTrue(url.startswith("https://huggingface.co/api/models?"))
        self.assertNotIn("Authorization", headers)
        self.assertTrue(headers["User-Agent"].startswith("ai-competition-assistant-model-discovery/"))
        self.assertEqual(transport.params()["search"], "vit")
        self.assertTrue(all(r.competition_status == "UNKNOWN" for r in result.records))

        again = client.search("classification", "image", ["vit"], limit=10)
        self.assertEqual(len(transport.calls), 1)  # answered from cache
        self.assertEqual(again.origin, {"image-classification": "cache"})
        self.assertTrue(all(r.from_cache for r in again.records))

    def test_offline_uses_cache_only(self):
        transport = FakeTransport({"/api/models": (200, [hub_entry("a/one")])})
        self.client(transport).search("image-classification")
        offline_transport = FakeTransport()
        result = self.client(offline_transport, online=False).search("image-classification")
        self.assertEqual([r.repo_id for r in result.records], ["a/one"])
        self.assertEqual(offline_transport.calls, [])
        self.assertFalse(result.network_used)

    def test_offline_without_cache_returns_empty_with_warning(self):
        transport = FakeTransport()
        result = self.client(transport, online=False).search("text-classification")
        self.assertEqual(result.records, [])
        self.assertEqual(result.origin, {"text-classification": "none"})
        self.assertIn("network is disabled", result.warnings[0])
        self.assertEqual(transport.calls, [])

    def test_default_client_never_opens_a_connection(self):
        with mock.patch("urllib.request.urlopen", side_effect=AssertionError("network used")):
            client = HubDiscoveryClient(DiscoveryConfig(cache_dir=self.cache_dir))
            result = client.search("image-classification")
            self.assertEqual(result.records, [])
            with self.assertRaises(DiscoveryOfflineError):
                client.get_model("acme/model")

    def test_refused_query_never_reaches_transport_or_cache(self):
        transport = FakeTransport()
        with self.assertRaises(DiscoveryQueryError):
            self.client(transport).search("image-classification", keywords=["C:\\Users\\me\\train.csv"])
        self.assertEqual(transport.calls, [])
        self.assertFalse(self.cache_dir.exists())

    def test_stale_cache_used_on_network_error(self):
        clock = [1000.0]
        cache = DiscoveryCache(self.cache_dir, ttl_seconds=10, clock=lambda: clock[0])
        ok = FakeTransport({"/api/models": (200, [hub_entry("a/one")])})
        HubDiscoveryClient(DiscoveryConfig(allow_network=True, cache_dir=self.cache_dir),
                           transport=ok, cache=cache).search("image-classification")
        clock[0] += 100
        failing = FakeTransport({"/api/models": (503, {})})  # an old answer exists: no waiting
        result = HubDiscoveryClient(DiscoveryConfig(allow_network=True, cache_dir=self.cache_dir),
                                    transport=failing, cache=cache).search("image-classification")
        self.assertEqual(len(failing.calls), 1)
        self.assertEqual(result.origin, {"image-classification": "stale_cache"})
        self.assertEqual([r.repo_id for r in result.records], ["a/one"])

    def test_network_errors_without_cache_raise(self):
        for routes in ({"/api/models": (500, {})}, {"/api/models": (403, {})},
                       {"/api/models": (200, b"<html>")},
                       {"/api/models": (200, DiscoveryNetworkError("down"))}):
            with self.subTest(routes=str(routes)):
                client = self.client(FakeTransport(routes), use_cache=False)
                with self.assertRaises(DiscoveryNetworkError):
                    client.search("image-classification")

    def test_request_limit(self):
        client = self.client(FakeTransport(), use_cache=False, max_requests=1)
        client.search("image-classification")
        with self.assertRaises(DiscoveryError):
            client.search("text-classification")

    def test_non_list_response(self):
        result = self.client(FakeTransport({"/api/models": (200, {"error": "x"})})).search("image-classification")
        self.assertEqual(result.records, [])
        self.assertIn("not a list", " ".join(result.warnings))

    def test_local_models_are_merged_and_marked(self):
        snapshot = self.tmp / "hf" / "models--a--one" / "snapshots" / SHA
        snapshot.mkdir(parents=True)
        (snapshot / "README.md").write_text("---\npipeline_tag: image-classification\n---\n", encoding="utf-8")
        (snapshot / "model.onnx").write_bytes(b"\0" * 8)
        extra = self.tmp / "hf" / "my-local-vit"
        extra.mkdir(parents=True)
        (extra / "README.md").write_text("---\npipeline_tag: image-classification\n---\n", encoding="utf-8")
        (extra / "model.pt").write_bytes(b"\0" * 8)
        text_model = self.tmp / "hf" / "my-text"
        text_model.mkdir(parents=True)
        (text_model / "README.md").write_text("---\npipeline_tag: text-classification\n---\n", encoding="utf-8")
        (text_model / "model.pt").write_bytes(b"\0" * 8)
        transport = FakeTransport({"/api/models": (200, [hub_entry("a/one"), hub_entry("b/two")])})
        client = HubDiscoveryClient(DiscoveryConfig(allow_network=True, cache_dir=self.cache_dir),
                                    transport=transport, local_source=LocalModelSource(self.tmp / "hf"))
        result = client.search("image-classification")
        by_id = {r.repo_id: r for r in result.records}
        self.assertEqual(set(by_id), {"a/one", "b/two", "my-local-vit"})
        self.assertTrue(by_id["a/one"].weights_available_locally)
        self.assertFalse(by_id["b/two"].weights_available_locally)
        self.assertEqual(by_id["my-local-vit"].source, "local")


class ModelInfoTests(ClientTestCase):
    def test_get_model_with_revision_and_files(self):
        entry = hub_entry("acme/model", siblings=[{"rfilename": "model.safetensors", "size": 4000}],
                          safetensors={"parameters": {"BF16": 2000}})
        path = "/api/models/acme/model/revision/" + SHA
        transport = FakeTransport({path: (200, entry)})
        record = self.client(transport).get_model("acme/model", SHA)
        self.assertEqual(record.revision, SHA)
        self.assertEqual(record.requested_revision, SHA)
        self.assertEqual(record.hardware.parameter_count, 2000)
        self.assertEqual(record.files[0].size_bytes, 4000)
        self.assertEqual(transport.params(), {"blobs": "true"})
        self.assertEqual(record.warnings, ())

    def test_revision_mismatch_and_rename_warn(self):
        entry = hub_entry("acme/renamed")
        transport = FakeTransport({"/api/models/acme/model/revision/" + "d" * 40: (200, entry)})
        record = self.client(transport).get_model("acme/model", "d" * 40)
        joined = " ".join(record.warnings)
        self.assertIn("renamed or redirected", joined)
        self.assertIn("requested commit", joined)

    def test_branch_revision_is_url_encoded(self):
        transport = FakeTransport(default=(200, hub_entry("acme/model")))
        self.client(transport).get_model("acme/model", "refs/pr/1")
        self.assertIn("/revision/refs%2Fpr%2F1?", transport.calls[0][0])

    def test_not_found(self):
        with self.assertRaises(ModelNotFoundError):
            self.client(FakeTransport(default=(404, {}))).get_model("acme/missing")

    def test_invalid_repo_ids_and_revisions(self):
        client = self.client(FakeTransport())
        for repo_id in ("../etc/passwd", "a/b/c", "a--b/c", "", "a b", "https://x.y/z"):
            with self.subTest(repo_id=repo_id), self.assertRaises(DiscoveryQueryError):
                client.get_model(repo_id)
        for revision in ("../main", "a b", "x" * 200):
            with self.subTest(revision=revision), self.assertRaises(DiscoveryQueryError):
                client.get_model("acme/model", revision)
        self.assertEqual(client.transport.calls, [])

    def test_only_metadata_paths(self):
        client = self.client(FakeTransport())
        with self.assertRaises(DiscoveryError):
            client._url("/acme/model/resolve/main/model.safetensors", [])


class CacheTests(unittest.TestCase):
    def test_ttl_corrupt_entries_and_clear(self):
        with tempfile.TemporaryDirectory() as tmp:
            clock = [0.0]
            cache = DiscoveryCache(tmp, ttl_seconds=5, clock=lambda: clock[0])
            key = DiscoveryCache.key_for("https://huggingface.co", "/api/models", [("a", "1")])
            self.assertIsNone(cache.get(key))
            cache.put(key, [1, 2], "/api/models", [("a", "1")])
            self.assertEqual(cache.get(key)[0], [1, 2])
            clock[0] = 10
            self.assertIsNone(cache.get(key))
            self.assertTrue(cache.get(key, allow_stale=True)[2])
            other = DiscoveryCache.key_for("https://huggingface.co", "/api/models", [("a", "2")])
            self.assertNotEqual(key, other)
            (Path(tmp) / f"{other}.json").write_text("{broken", encoding="utf-8")
            self.assertIsNone(cache.get(other, allow_stale=True))
            (Path(tmp) / "keep.txt").write_text("x", encoding="utf-8")
            self.assertEqual(cache.clear(), 2)
            self.assertTrue((Path(tmp) / "keep.txt").exists())
            with self.assertRaises(ValueError):
                cache.get("../x")


class CliTests(ClientTestCase):
    def run_cli(self, argv, transport=None):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = hub_client.main(argv, transport=transport)
        return code, out.getvalue(), err.getvalue()

    def test_search_offline_by_default(self):
        transport = FakeTransport()
        code, out, _ = self.run_cli(["search", "--task", "image-classification",
                                     "--cache-dir", str(self.cache_dir)], transport)
        self.assertEqual(code, 0)
        self.assertEqual(transport.calls, [])
        self.assertEqual(json.loads(out)["record_count"], 0)

    def test_search_online_writes_new_file_only(self):
        transport = FakeTransport({"/api/models": (200, [hub_entry("a/one")])})
        output = self.tmp / "out" / "search.json"
        argv = ["search", "--task", "classification", "--modality", "image", "--online",
                "--cache-dir", str(self.cache_dir), "--output", str(output)]
        code, _, _ = self.run_cli(argv, transport)
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(output.read_text(encoding="utf-8"))["records"][0]["repo_id"], "a/one")
        with self.assertRaises(SystemExit):
            self.run_cli(argv, transport)

    def test_info_offline_error_code(self):
        code, _, err = self.run_cli(["info", "acme/model", "--cache-dir", str(self.cache_dir)], FakeTransport())
        self.assertEqual(code, 2)
        self.assertIn("network is disabled", err)

    def test_local_command(self):
        folder = self.tmp / "models" / "m1"
        folder.mkdir(parents=True)
        (folder / "model.onnx").write_bytes(b"\0" * 4)
        code, out, _ = self.run_cli(["local", "--local-root", str(self.tmp / "models")])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["records"][0]["repo_id"], "m1")


if __name__ == "__main__":
    unittest.main()
