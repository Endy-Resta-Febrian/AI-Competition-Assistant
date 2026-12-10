import io
import json
import tempfile
import unittest
import urllib.parse
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from src.model_discovery import (
    LICENSE_CATEGORIES,
    LICENSE_TABLE,
    DiscoveryConfig,
    HubDiscoveryClient,
    ModelCardError,
    build_review_report,
    card_completeness,
    classify_license,
    normalize_hub_model,
    records_from_report,
    review_record,
    review_records,
)
from src.model_discovery.__main__ import run as cli_run
from src.model_discovery.license_review import DISCLAIMER, split_license_text

SHA = "f" * 40


def hub(repo_id, license_value=None, **extra):
    data = {"id": repo_id, "sha": SHA, "pipeline_tag": "image-classification", "library_name": "timm",
            "config": {"architectures": ["ResNet"]},
            "siblings": [{"rfilename": "README.md"}, {"rfilename": "model.safetensors"}]}
    if license_value is not None:
        data["cardData"] = {"license": license_value}
    for key, value in extra.items():
        if key == "card":
            data.setdefault("cardData", {}).update(value)
        else:
            data[key] = value
    return data


def record(*args, **kwargs):
    return normalize_hub_model(hub(*args, **kwargs))


class FakeTransport:
    def __init__(self, models):
        self.models = models
        self.calls = []

    def __call__(self, url, headers, timeout):
        self.calls.append(url)
        path = urllib.parse.urlparse(url).path
        repo_id = path[len("/api/models/"):].split("/revision/")[0]
        if repo_id in self.models:
            return 200, json.dumps(self.models[repo_id]).encode("utf-8")
        return 404, b""


class ClassifyLicenseTests(unittest.TestCase):
    def test_table_categories(self):
        expected = {
            "apache-2.0": ("permissive", "allowed"), "mit": ("permissive", "allowed"),
            "cc-by-4.0": ("permissive", "allowed"), "lgpl-3.0": ("weak_copyleft", "allowed"),
            "gpl-3.0": ("copyleft", "allowed"), "cc-by-sa-4.0": ("copyleft", "allowed"),
            "cc-by-nc-4.0": ("non_commercial", "not_allowed"),
            "creativeml-openrail-m": ("use_restricted", "conditional"),
            "llama3.1": ("use_restricted", "conditional"), "gemma": ("use_restricted", "conditional"),
            "other": ("custom", "unknown"), "unknown": ("unknown", "unknown"),
        }
        for license_id, (category, commercial) in expected.items():
            with self.subTest(license_id=license_id):
                result = classify_license(license_id)
                self.assertEqual((result.category, result.commercial_use), (category, commercial))

    def test_permissive_table_license_needs_no_review_others_do(self):
        self.assertFalse(classify_license("mit").review_required)
        self.assertTrue(classify_license("gpl-3.0").review_required)
        self.assertTrue(classify_license("other:custom-x").review_required)

    def test_missing_license(self):
        result = classify_license(None)
        self.assertEqual(result.category, "unknown")
        self.assertEqual(result.source, "none")
        self.assertIn("all rights reserved", result.notes[0])
        self.assertTrue(result.review_required)

    def test_several_licenses_most_restrictive(self):
        result = classify_license("apache-2.0 OR cc-by-nc-4.0")
        self.assertEqual(result.license_ids, ("apache-2.0", "cc-by-nc-4.0"))
        self.assertEqual(result.category, "non_commercial")
        self.assertEqual(result.commercial_use, "not_allowed")
        self.assertEqual(len(result.per_license), 2)
        self.assertTrue(any("most restrictive" in n for n in result.notes))

    def test_custom_names_and_hints(self):
        self.assertEqual(classify_license("other:acme-noncommercial-v1").category, "non_commercial")
        self.assertEqual(classify_license("other:llama-derivative").category, "use_restricted")
        result = classify_license("other:acme-license")
        self.assertEqual((result.category, result.source), ("custom", "custom"))
        unlisted = classify_license("brand-new-license-2027")
        self.assertEqual(unlisted.category, "custom")
        self.assertTrue(any("not in the table" in n for n in unlisted.notes))

    def test_split_and_flags(self):
        self.assertEqual(split_license_text("MIT, Apache-2.0 OR mit"), ["mit", "apache-2.0"])
        self.assertEqual(split_license_text(""), [])
        self.assertTrue(classify_license("cc-by-sa-4.0").share_alike)
        self.assertFalse(classify_license("cc0-1.0").attribution_required)
        self.assertTrue(classify_license("bigscience-openrail-m").use_restrictions)

    def test_table_is_consistent(self):
        for license_id, info in LICENSE_TABLE.items():
            with self.subTest(license_id=license_id):
                self.assertIn(info.category, LICENSE_CATEGORIES)
                self.assertIn(info.commercial_use, ("allowed", "conditional", "not_allowed", "unknown"))
                self.assertEqual(license_id, license_id.lower())
        self.assertIn("not legal advice", DISCLAIMER)


class ReviewRecordTests(unittest.TestCase):
    def test_full_review(self):
        rec = record("acme/model", "mit", gated="manual", card={"datasets": ["imagenet-1k"]})
        review = review_record(rec)
        self.assertEqual(review.license.category, "permissive")
        self.assertEqual(review.competition_status, "UNKNOWN")
        self.assertTrue(any("gated (manual)" in f for f in review.flags))
        self.assertTrue(any("external-data rules" in f for f in review.flags))
        self.assertEqual(review.datasets, ("imagenet-1k",))
        self.assertEqual(review.card_completeness, 1.0)
        data = json.loads(json.dumps(review.to_dict()))
        self.assertEqual(data["license"]["category"], "permissive")

    def test_flags_by_category(self):
        cases = {None: "no license", "cc-by-nc-4.0": "non-commercial license",
                 "openrail": "license with use restrictions", "other": "custom license: read the text",
                 "gpl-3.0": "copyleft license"}
        for license_value, flag in cases.items():
            with self.subTest(license_value=license_value):
                self.assertIn(flag, review_record(record("a/b", license_value)).flags)

    def test_lineage_more_restrictive_base(self):
        base = record("meta/base-llm", "llama3.1")
        derived = record("someone/fine-tune", "apache-2.0", card={"base_model": "meta/base-llm"})
        review = review_record(derived, {"meta/base-llm": base})
        self.assertEqual(review.lineage, [{"base_model": "meta/base-llm", "known": True,
                                           "license": "llama3.1", "category": "use_restricted"}])
        self.assertTrue(any("more restrictive license" in f for f in review.flags))
        unknown = review_record(derived)
        self.assertFalse(unknown.lineage[0]["known"])
        self.assertTrue(any("license not checked" in f for f in unknown.flags))

    def test_card_completeness(self):
        score, missing = card_completeness(normalize_hub_model({"id": "bare"}))
        self.assertEqual(score, 0.0)
        self.assertIn("license", missing)
        text = normalize_hub_model({"id": "t/x", "pipeline_tag": "text-classification",
                                    "cardData": {"license": "mit"}})
        _, missing = card_completeness(text)
        self.assertIn("languages", missing)
        self.assertIn("sparse model card", review_record(normalize_hub_model({"id": "bare"})).flags)

    def test_rejects_non_records(self):
        with self.assertRaises(ModelCardError):
            review_record({"repo_id": "x"})


class ReviewRecordsTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.cache = Path(self._tmp.name) / "cache"

    def tearDown(self):
        self._tmp.cleanup()

    def test_base_lookup_with_client_and_limits(self):
        transport = FakeTransport({"meta/base": hub("meta/base", "llama3")})
        client = HubDiscoveryClient(DiscoveryConfig(allow_network=True, cache_dir=self.cache), transport=transport)
        derived = record("x/derived", "mit", card={"base_model": ["meta/base", "missing/base"]})
        reviews, warnings = review_records([derived], client)
        self.assertEqual(len(transport.calls), 2)
        self.assertTrue(reviews[0].lineage[0]["known"])
        self.assertFalse(reviews[0].lineage[1]["known"])
        self.assertTrue(any("missing/base" in w for w in warnings))
        _, warnings = review_records([derived], client, max_base_lookups=0)
        self.assertTrue(any("stopped after 0" in w for w in warnings))

    def test_offline_client_sends_nothing(self):
        transport = FakeTransport({})
        client = HubDiscoveryClient(DiscoveryConfig(cache_dir=self.cache), transport=transport)
        reviews, warnings = review_records([record("x/d", "mit", card={"base_model": "meta/base"})], client)
        self.assertEqual(transport.calls, [])
        self.assertTrue(any("network is disabled" in w for w in warnings))
        self.assertFalse(reviews[0].lineage[0]["known"])

    def test_base_in_same_list_needs_no_lookup(self):
        transport = FakeTransport({})
        client = HubDiscoveryClient(DiscoveryConfig(allow_network=True, cache_dir=self.cache), transport=transport)
        records = [record("meta/base", "gemma"), record("x/d", "mit", card={"base_model": "Meta/Base"})]
        reviews, _ = review_records(records, client)
        self.assertEqual(transport.calls, [])
        self.assertTrue(reviews[1].lineage[0]["known"])

    def test_report_summary(self):
        reviews, _ = review_records([record("a/1", "mit"), record("a/2", "cc-by-nc-4.0"),
                                     record("a/3", None, gated="auto")])
        report = build_review_report(reviews)
        self.assertEqual(report["phase"], "10.3")
        self.assertEqual(report["summary"]["by_category"]["permissive"], 1)
        self.assertEqual(report["summary"]["by_category"]["non_commercial"], 1)
        self.assertEqual(report["summary"]["by_category"]["unknown"], 1)
        self.assertEqual(report["summary"]["review_required"], 2)
        self.assertEqual(report["summary"]["gated"], 1)
        self.assertTrue(all(r["competition_status"] == "UNKNOWN" for r in report["reviews"]))


class ReportInputTests(unittest.TestCase):
    def test_records_from_search_info_and_discover_reports(self):
        rec = record("a/1", "mit").to_dict()
        self.assertEqual(len(records_from_report({"records": [rec]})), 1)
        self.assertEqual(len(records_from_report({"record": rec})), 1)
        self.assertEqual(len(records_from_report({"ranked": [{"rank": 1, "record": rec}]})), 1)
        with self.assertRaises(ModelCardError):
            records_from_report({"ranked": []})
        with self.assertRaises(ModelCardError):
            records_from_report([rec])


class AssessCliTests(unittest.TestCase):
    def run_cli(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = cli_run(argv)
        return code, out.getvalue(), err.getvalue()

    def test_assess_report_offline(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "discover.json"
            path.write_text(json.dumps({"ranked": [{"record": record("a/1", "gpl-3.0").to_dict()}]}),
                            encoding="utf-8")
            code, out, _ = self.run_cli(["assess", "--report", str(path), "--cache-dir", str(Path(tmp) / "c")])
            self.assertEqual(code, 0)
            data = json.loads(out)
            self.assertEqual(data["reviews"][0]["license"]["category"], "copyleft")
            self.assertIn("not legal advice", data["disclaimer"])

    def test_assess_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, _, err = self.run_cli(["assess", "--cache-dir", str(Path(tmp) / "c")])
            self.assertEqual(code, 2)
            self.assertIn("give repo ids", err)
            code, _, err = self.run_cli(["assess", "acme/model", "--cache-dir", str(Path(tmp) / "c")])
            self.assertEqual(code, 2)
            self.assertIn("network is disabled", err)


if __name__ == "__main__":
    unittest.main()
