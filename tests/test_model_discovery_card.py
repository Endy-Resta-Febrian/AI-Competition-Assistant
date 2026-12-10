import json
import struct
import tempfile
import unittest
from pathlib import Path

from src.model_discovery import (
    POLICY_UNKNOWN,
    LocalModelSource,
    ModelCardError,
    ModelCardRecord,
    ModelFile,
    estimate_hardware,
    mark_local_availability,
    modality_for_pipeline_tag,
    normalize_hub_model,
    parse_front_matter,
    read_safetensors_parameter_counts,
)

SHA = "a" * 40

HUB_MODEL = {
    "id": "acme/vit-tiny-demo",
    "author": "acme",
    "sha": SHA,
    "pipeline_tag": "image-classification",
    "library_name": "transformers",
    "tags": ["transformers", "safetensors", "vit", "license:apache-2.0", "dataset:imagenet-1k"],
    "cardData": {"license": "apache-2.0", "datasets": ["imagenet-1k"], "language": "en",
                 "base_model": "acme/vit-base"},
    "config": {"architectures": ["ViTForImageClassification"], "model_type": "vit"},
    "gated": False,
    "private": False,
    "downloads": 1234,
    "likes": 5,
    "createdAt": "2025-01-01T00:00:00.000Z",
    "lastModified": "2025-06-01T00:00:00.000Z",
    "siblings": [
        {"rfilename": "config.json", "size": 700},
        {"rfilename": "model.safetensors", "size": 22_000_000},
        {"rfilename": "pytorch_model.bin", "size": 22_100_000},
        {"rfilename": "README.md", "size": 1200},
    ],
    "safetensors": {"parameters": {"F32": 5_700_000}, "total": 5_700_000},
}


def write_safetensors(path, tensors):
    header = {"__metadata__": {"format": "pt"}}
    offset = 0
    for name, (dtype, shape) in tensors.items():
        count = 1
        for dim in shape:
            count *= dim
        size = count * {"F32": 4, "F16": 2, "BF16": 2}[dtype]
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + size]}
        offset += size
    raw = json.dumps(header).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\0" * offset)


def write_card(folder, front):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "README.md").write_text("---\n" + front + "\n---\n# Model\n", encoding="utf-8")


class NormalizeHubModelTests(unittest.TestCase):
    def test_full_record(self):
        record = normalize_hub_model(HUB_MODEL)
        self.assertEqual(record.repo_id, "acme/vit-tiny-demo")
        self.assertEqual(record.revision, SHA)
        self.assertEqual(record.pipeline_tag, "image-classification")
        self.assertEqual(record.modality, "image")
        self.assertEqual(record.architectures, ("ViTForImageClassification",))
        self.assertEqual(record.model_type, "vit")
        self.assertEqual(record.license, "apache-2.0")
        self.assertEqual(record.license_source, "card_data")
        self.assertEqual(record.datasets, ("imagenet-1k",))
        self.assertEqual(record.base_models, ("acme/vit-base",))
        self.assertEqual(record.gated, "none")
        self.assertEqual(record.downloads, 1234)
        self.assertEqual(record.weight_formats, ("pytorch_bin", "safetensors"))
        self.assertTrue(record.has_safetensors)
        self.assertEqual(record.url, "https://huggingface.co/acme/vit-tiny-demo")
        self.assertEqual(record.warnings, ())

    def test_competition_status_is_unknown_and_not_permission(self):
        record = normalize_hub_model(HUB_MODEL)
        self.assertEqual(record.competition_status, POLICY_UNKNOWN)
        self.assertFalse(record.is_usable_for_competition)
        self.assertIn("not permission", record.competition_note)

    def test_hardware_from_parameter_count(self):
        hardware = normalize_hub_model(HUB_MODEL).hardware
        self.assertEqual(hardware.parameter_count, 5_700_000)
        self.assertEqual(hardware.weight_bytes, 22_800_000)
        self.assertAlmostEqual(hardware.estimated_memory_gb, 0.027, places=3)
        self.assertFalse(hardware.gpu_recommended)
        self.assertEqual(hardware.confidence, "low")

    def test_hardware_from_file_sizes_prefers_one_format(self):
        files = (ModelFile("a.safetensors", 3_000_000_000, "safetensors"),
                 ModelFile("b.bin", 3_000_000_000, "pytorch_bin"))
        hardware = estimate_hardware(None, files)
        self.assertEqual(hardware.weight_bytes, 3_000_000_000)
        self.assertEqual(hardware.weight_bytes_source, "file_sizes:safetensors")
        self.assertTrue(hardware.gpu_recommended)
        self.assertIsNone(hardware.parameter_count)

    def test_hardware_unknown_without_data(self):
        self.assertEqual(estimate_hardware(None, ()).confidence, "none")
        self.assertIsNone(estimate_hardware({"F32": "x"}, ()).estimated_memory_gb)

    def test_minimal_entry_gets_warnings_not_guesses(self):
        record = normalize_hub_model({"id": "solo-model"})
        self.assertIsNone(record.license)
        self.assertIsNone(record.pipeline_tag)
        self.assertIsNone(record.modality)
        self.assertIsNone(record.author)
        self.assertEqual(record.gated, "unknown")
        joined = " | ".join(record.warnings)
        for text in ("no license", "no pipeline_tag", "no commit sha", "file list not available"):
            self.assertIn(text, joined)

    def test_license_from_tags_and_other_name(self):
        record = normalize_hub_model({"id": "a/b", "tags": ["license:mit"]})
        self.assertEqual((record.license, record.license_source), ("mit", "tags"))
        record = normalize_hub_model({"id": "a/b", "cardData": {"license": "other", "license_name": "Custom-1"}})
        self.assertEqual(record.license, "other:custom-1")

    def test_gated_values(self):
        self.assertEqual(normalize_hub_model({"id": "a/b", "gated": "manual"}).gated, "manual")
        self.assertEqual(normalize_hub_model({"id": "a/b", "gated": "auto"}).gated, "auto")
        self.assertIn("gated model", " ".join(normalize_hub_model({"id": "a/b", "gated": "manual"}).warnings))

    def test_malformed_fields_are_ignored(self):
        raw = {"id": "a/b", "tags": "not-a-list", "cardData": [], "config": "x", "downloads": -3,
               "likes": True, "siblings": [None, {"rfilename": 5}, {"rfilename": "w.bin", "lfs": {"size": 10}}]}
        record = normalize_hub_model(raw)
        self.assertIsNone(record.downloads)
        self.assertIsNone(record.likes)
        self.assertEqual(record.files, (ModelFile("w.bin", 10, "pytorch_bin"),))

    def test_missing_id_raises(self):
        with self.assertRaises(ModelCardError):
            normalize_hub_model({"pipeline_tag": "text-classification"})
        with self.assertRaises(ModelCardError):
            normalize_hub_model(["not", "a", "dict"])

    def test_round_trip_dict(self):
        record = normalize_hub_model(HUB_MODEL)
        data = json.loads(json.dumps(record.to_dict()))
        self.assertEqual(ModelCardRecord.from_dict(data), record)

    def test_invalid_status_rejected(self):
        with self.assertRaises(ModelCardError):
            ModelCardRecord(source="huggingface", repo_id="a/b", competition_status="MAYBE")
        with self.assertRaises(ModelCardError):
            ModelCardRecord(source="somewhere", repo_id="a/b")

    def test_modality_mapping(self):
        self.assertEqual(modality_for_pipeline_tag("audio-classification"), "audio")
        self.assertEqual(modality_for_pipeline_tag("video-classification"), "video")
        self.assertEqual(modality_for_pipeline_tag("brand-new-task"), "other")
        self.assertIsNone(modality_for_pipeline_tag(None))


class FrontMatterTests(unittest.TestCase):
    def test_subset(self):
        text = ("---\nlicense: mit\npipeline_tag: text-classification\ntags:\n- bert\n- 'nlp'\n"
                "datasets: [glue, sst2]\nmodel-index:\n  - name: x\n    results: []\n---\nbody")
        data = parse_front_matter(text)
        self.assertEqual(data["license"], "mit")
        self.assertEqual(data["tags"], ["bert", "nlp"])
        self.assertEqual(data["datasets"], ["glue", "sst2"])

    def test_no_front_matter(self):
        self.assertEqual(parse_front_matter("# Title\nlicense: mit"), {})
        self.assertEqual(parse_front_matter("---\nlicense: mit\n"), {})
        self.assertEqual(parse_front_matter(None), {})


class SafetensorsHeaderTests(unittest.TestCase):
    def test_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.safetensors"
            write_safetensors(path, {"w": ("F32", [10, 20]), "b": ("F32", [20]), "h": ("F16", [3, 3])})
            self.assertEqual(read_safetensors_parameter_counts(path), {"F32": 220, "F16": 9})

    def test_bad_headers(self):
        with tempfile.TemporaryDirectory() as tmp:
            short = Path(tmp) / "short.safetensors"
            short.write_bytes(b"\x01\x02")
            huge = Path(tmp) / "huge.safetensors"
            huge.write_bytes(struct.pack("<Q", 2 ** 40) + b"{}")
            junk = Path(tmp) / "junk.safetensors"
            junk.write_bytes(struct.pack("<Q", 4) + b"nope")
            for path in (short, huge, junk, Path(tmp) / "missing.safetensors"):
                self.assertIsNone(read_safetensors_parameter_counts(path))


class LocalModelSourceTests(unittest.TestCase):
    def build_tree(self, root):
        snapshot = root / "hub" / "models--acme--vit-tiny-demo" / "snapshots" / SHA
        write_card(snapshot, "license: apache-2.0\npipeline_tag: image-classification\ntags:\n- vit")
        (snapshot / "config.json").write_text(json.dumps({"architectures": ["ViTForImageClassification"],
                                                          "model_type": "vit"}), encoding="utf-8")
        write_safetensors(snapshot / "model.safetensors", {"w": ("F32", [100, 10])})
        refs = root / "hub" / "models--acme--vit-tiny-demo" / "refs"
        refs.mkdir(parents=True)
        (refs / "main").write_text(SHA, encoding="utf-8")
        plain = root / "custom" / "my-bert"
        write_card(plain, "pipeline_tag: text-classification")
        (plain / "pytorch_model.bin").write_bytes(b"\0" * 64)
        (root / "custom" / "notes").mkdir(parents=True)
        (root / "custom" / "notes" / "readme.txt").write_text("not a model", encoding="utf-8")

    def snapshot_bytes(self, root):
        return {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}

    def test_scan_finds_hf_cache_and_plain_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.build_tree(root)
            before = self.snapshot_bytes(root)
            records, warnings = LocalModelSource(root).scan()
            self.assertEqual(warnings, [])
            by_id = {r.repo_id: r for r in records}
            self.assertEqual(set(by_id), {"acme/vit-tiny-demo", "custom/my-bert"})
            hf = by_id["acme/vit-tiny-demo"]
            self.assertEqual(hf.source, "local")
            self.assertEqual(hf.revision, SHA)
            self.assertIn("local_ref:main", hf.tags)
            self.assertTrue(hf.weights_available_locally)
            self.assertEqual(hf.license, "apache-2.0")
            self.assertEqual(hf.hardware.parameter_count, 1000)
            self.assertEqual(hf.hardware.parameter_source, "safetensors_header")
            self.assertEqual(hf.competition_status, "UNKNOWN")
            plain = by_id["custom/my-bert"]
            self.assertIsNone(plain.revision)
            self.assertEqual(plain.hardware.weight_bytes, 64)
            self.assertIn("no license in model card", plain.warnings)
            self.assertEqual(self.snapshot_bytes(root), before)  # read-only

    def test_missing_root_and_limits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.build_tree(root)
            records, warnings = LocalModelSource([root / "nope", root], max_models=1).scan()
            self.assertEqual(len(records), 1)
            self.assertTrue(any("not found" in w for w in warnings))
            self.assertTrue(any("stopped after 1" in w for w in warnings))
            records, _ = LocalModelSource(root, max_depth=0).scan()
            self.assertEqual(records, [])

    def test_mark_local_availability(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.build_tree(root)
            local, _ = LocalModelSource(root).scan()
            hub = normalize_hub_model(HUB_MODEL)
            other_revision = normalize_hub_model({**HUB_MODEL, "sha": "b" * 40})
            unknown = normalize_hub_model({"id": "acme/other"})
            marked = mark_local_availability([hub, other_revision, unknown], local)
            self.assertTrue(marked[0].weights_available_locally)
            self.assertTrue(marked[0].local_path.endswith(SHA))
            self.assertFalse(marked[1].weights_available_locally)
            self.assertFalse(marked[2].weights_available_locally)


if __name__ == "__main__":
    unittest.main()
