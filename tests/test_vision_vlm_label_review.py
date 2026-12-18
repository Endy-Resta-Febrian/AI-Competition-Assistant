import base64
import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from src.vision import vlm_label_review as vlr

PNG = base64.b64decode(vlr._PROBE_PNG)


class FakeClient:
    def __init__(self, answers):
        self.answers = list(answers)
        self.calls = []

    def complete(self, messages, json_schema=None):
        self.calls.append((messages, json_schema))
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    def list_models(self):
        return ["qwen3-vl-8b-instruct", "google/gemma-4-e2b"]


def make_dataset(root, rows):
    images = root / "images"
    images.mkdir()
    for name, _ in rows:
        if name.endswith(".png") and not name.startswith("missing"):
            (images / name).write_bytes(PNG)
    labels = root / "labels.csv"
    with labels.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image", "label"])
        writer.writerows(rows)
    return labels, images


def config(**extra):
    base = dict(vlr.DEFAULT_CONFIG)
    base.update(extra)
    return vlr.load_vision_labeling_config(path=Path("does-not-exist.json"), overrides=base)


class ConfigTests(unittest.TestCase):
    def test_defaults_use_qwen3_vl(self):
        cfg = config()
        self.assertEqual(cfg["model"], "qwen3-vl-8b-instruct")
        self.assertEqual(cfg["base_url"], "http://localhost:1235/v1")

    def test_rejects_cloud_endpoint(self):
        with self.assertRaises(ValueError):
            config(base_url="https://api.example.com/v1")

    def test_rejects_bad_numbers(self):
        with self.assertRaises(ValueError):
            config(batch_size=0)
        with self.assertRaises(ValueError):
            config(min_confidence=1.5)

    def test_repo_config_file_is_valid(self):
        path = Path(vlr.CONFIG_PATH)
        if path.exists():
            cfg = vlr.load_vision_labeling_config(path)
            self.assertTrue(cfg["model"])


class ParseTests(unittest.TestCase):
    def test_parses_json_and_normalises_case(self):
        out = vlr.parse_vlm_answer('{"label": "CAT", "confidence": 0.9, "reason": "ears"}', ["cat", "dog"])
        self.assertEqual(out["label"], "cat")
        self.assertTrue(out["parse_ok"])

    def test_strips_think_and_clamps(self):
        out = vlr.parse_vlm_answer('<think>hmm {x}</think> {"label":"dog","confidence":7,"reason":"r"}', ["cat", "dog"])
        self.assertEqual((out["label"], out["confidence"]), ("dog", 1.0))

    def test_unknown_label_becomes_uncertain(self):
        out = vlr.parse_vlm_answer('{"label":"horse","confidence":0.9,"reason":""}', ["cat", "dog"])
        self.assertEqual(out["label"], vlr.UNCERTAIN)

    def test_garbage_is_not_parse_ok(self):
        self.assertFalse(vlr.parse_vlm_answer("no json here", ["cat", "dog"])["parse_ok"])

    def test_status(self):
        ans = {"label": "dog", "confidence": 0.9}
        self.assertEqual(vlr.classify_status("dog", ans, 0.7), "agree")
        self.assertEqual(vlr.classify_status("cat", ans, 0.7), "suggest_fix")
        self.assertEqual(vlr.classify_status("cat", {"label": "dog", "confidence": 0.3}, 0.7),
                         "disagree_low_confidence")

    def test_messages_carry_image_and_classes(self):
        messages = vlr.build_messages(["cat", "dog"], "data:image/png;base64,AAAA")
        content = messages[1]["content"]
        self.assertIn("cat, dog", content[0]["text"])
        self.assertEqual(content[1]["type"], "image_url")
        schema = vlr.answer_schema(["cat", "dog"])
        self.assertEqual(schema["properties"]["label"]["enum"], ["cat", "dog", vlr.UNCERTAIN])


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_suggest_only_and_original_unchanged(self):
        labels, images = make_dataset(self.root, [("a.png", "cat"), ("b.png", "cat"),
                                                  ("missing.png", "dog"), ("c.png", "dog")])
        before = hashlib.sha256(labels.read_bytes()).hexdigest()
        image_before = hashlib.sha256((images / "a.png").read_bytes()).hexdigest()
        client = FakeClient([
            '{"label":"cat","confidence":0.95,"reason":"ok"}',
            '{"label":"dog","confidence":0.9,"reason":"looks like a dog"}',
            '{"label":"uncertain","confidence":0.2,"reason":"blurry"}',
        ])
        out = self.root / "out"
        summary = vlr.review_labels(labels, images, out, config=config(batch_size=2), client=client)
        self.assertEqual(hashlib.sha256(labels.read_bytes()).hexdigest(), before)
        self.assertEqual(hashlib.sha256((images / "a.png").read_bytes()).hexdigest(), image_before)
        self.assertTrue(summary["labels_csv_unchanged"])
        with (out / vlr.SUGGESTIONS_FILE).open(encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual([r["status"] for r in rows], ["agree", "suggest_fix", "error", "uncertain"])
        self.assertEqual([r["needs_human_review"] for r in rows], ["no", "yes", "yes", "yes"])
        audit = [json.loads(line) for line in (out / vlr.AUDIT_FILE).read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(audit), 4)
        self.assertIn("raw_response", audit[1])
        self.assertIn("error", audit[2])
        self.assertEqual(len(client.calls), 3)

    def test_refuses_to_overwrite_results_and_labels(self):
        labels, images = make_dataset(self.root, [("a.png", "cat"), ("b.png", "dog")])
        out = self.root / "out"
        vlr.review_labels(labels, images, out, config=config(),
                          client=FakeClient(['{"label":"cat","confidence":1,"reason":""}'] * 2))
        with self.assertRaises(FileExistsError):
            vlr.review_labels(labels, images, out, config=config(), client=FakeClient([]))
        fake = self.root / "out2"
        fake.mkdir()
        target = fake / vlr.SUGGESTIONS_FILE
        target.write_text("image,label\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            vlr.review_labels(target, images, fake, config=config(), client=FakeClient([]),
                              resume=True)

    def test_resume_and_limit(self):
        labels, images = make_dataset(self.root, [("a.png", "cat"), ("b.png", "dog"), ("c.png", "dog")])
        out = self.root / "out"
        ok = '{"label":"dog","confidence":0.9,"reason":""}'
        first = vlr.review_labels(labels, images, out, config=config(), client=FakeClient([ok]), limit=1)
        self.assertEqual(first["rows_reviewed_this_run"], 1)
        second = vlr.review_labels(labels, images, out, config=config(), client=FakeClient([ok, ok]),
                                   resume=True)
        self.assertEqual(second["rows_reviewed_this_run"], 2)
        self.assertEqual(second["rows_reviewed_total"], 3)
        with (out / vlr.SUGGESTIONS_FILE).open(encoding="utf-8") as handle:
            self.assertEqual([r["row_index"] for r in csv.DictReader(handle)], ["0", "1", "2"])

    def test_path_escape_is_rejected(self):
        labels, images = make_dataset(self.root, [("../labels.csv", "cat"), ("a.png", "dog")])
        out = self.root / "out"
        vlr.review_labels(labels, images, out, config=config(),
                          client=FakeClient(['{"label":"dog","confidence":1,"reason":""}']))
        with (out / vlr.SUGGESTIONS_FILE).open(encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(rows[0]["status"], "error")
        self.assertIn("escapes", rows[0]["reason"])

    def test_connection_error_stops_run(self):
        labels, images = make_dataset(self.root, [("a.png", "cat"), ("b.png", "dog")])
        with self.assertRaises(ConnectionError):
            vlr.review_labels(labels, images, self.root / "out", config=config(),
                              client=FakeClient([ConnectionError("down")]))

    def test_check_model_probe(self):
        client = FakeClient(["Red"])
        report = vlr.check_model(config(), client=client, probe=True)
        self.assertTrue(report["model_found"])
        self.assertTrue(report["vision_ok"])


if __name__ == "__main__":
    unittest.main()
