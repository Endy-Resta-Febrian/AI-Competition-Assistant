"""Phase 17.1: deterministic synthetic fixtures for every scenario.

The tests never change the current folder and remove their temp folders
with ignore_errors, so Windows can always clean up.
"""

import contextlib
import csv
import io
import json
import shutil
import struct
import tempfile
import unittest
import wave
from pathlib import Path

from src.cross_testing import catalog as cat
from src.cross_testing import fixtures as fx
from src.cross_testing.cli import main


# fixtures_sha256 of the default build (all scenarios, seed 17). The same on
# every machine and Python version; a change here means the generator changed.
EXPECTED_DEFAULT_SHA256 = "25853642101df1fed4b59ab8d42f26f2be503ce46e2de2993e58f56bda6111ec"


def run_cli(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(list(argv))
    return code, out.getvalue(), err.getvalue()


def read_csv(path):
    with open(path, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


class FixtureBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.mkdtemp(prefix="aica_p171_")
        cls.root = Path(cls._tmp) / "fixtures"
        cls.manifest = fx.make_fixtures(cls.root)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls._tmp, ignore_errors=True)

    def new_dir(self):
        path = tempfile.mkdtemp(prefix="aica_p171_")
        self.addCleanup(shutil.rmtree, path, True)
        return Path(path)


class WriteAndCheckTests(FixtureBase):
    def test_all_scenarios_written_and_check_passes(self):
        self.assertEqual(self.manifest["scenarios"], [s["id"] for s in cat.SCENARIOS])
        report = fx.check_fixtures(self.root, deep=True)
        self.assertEqual(report["verdict"], "PASS", report["problems"])
        self.assertEqual(report["files"], self.manifest["totals"]["files"])

    def test_same_seed_same_bytes_other_seed_differs(self):
        again, _ = fx.plan_fixtures(seed=fx.DEFAULT_SEED)
        self.assertEqual(again["fixtures_sha256"], self.manifest["fixtures_sha256"])
        self.assertEqual(self.manifest["fixtures_sha256"], EXPECTED_DEFAULT_SHA256)
        other, _ = fx.plan_fixtures(seed=fx.DEFAULT_SEED + 1)
        self.assertNotEqual(other["fixtures_sha256"], self.manifest["fixtures_sha256"])

    def test_existing_output_folder_is_refused(self):
        target = self.new_dir()
        (target / "keep.txt").write_text("mine", encoding="utf-8")
        with self.assertRaises(fx.FixtureError):
            fx.make_fixtures(target)
        self.assertEqual(sorted(p.name for p in target.iterdir()), ["keep.txt"])

    def test_subset_of_scenarios(self):
        target = self.new_dir() / "two"
        manifest = fx.make_fixtures(target, ["text-binary-sentiment", "audio-binary-tones", "text-binary-sentiment"])
        self.assertEqual(manifest["scenarios"], ["text-binary-sentiment", "audio-binary-tones"])
        self.assertEqual(sorted(p.name for p in target.iterdir() if p.is_dir()), ["audio-binary-tones", "text-binary-sentiment"])
        self.assertFalse((target.parent / ".two.partial").exists())
        with self.assertRaises(cat.CatalogError):
            fx.make_fixtures(self.new_dir() / "bad", ["nope"])

    def test_tampered_missing_and_extra_files_fail(self):
        target = self.new_dir() / "fx"
        fx.make_fixtures(target, ["tab-binary-basic"])
        (target / "tab-binary-basic" / "train.csv").write_text("id,x\n1,2\n", encoding="utf-8")
        (target / "tab-binary-basic" / "sample_submission.csv").unlink()
        (target / "tab-binary-basic" / "extra.txt").write_text("x", encoding="utf-8")
        report = fx.check_fixtures(target)
        self.assertEqual(report["verdict"], "FAIL")
        text = " ".join(report["problems"])
        self.assertIn("changed: tab-binary-basic/train.csv", text)
        self.assertIn("missing: tab-binary-basic/sample_submission.csv", text)
        self.assertIn("not in manifest: tab-binary-basic/extra.txt", text)

    def test_edited_manifest_fails(self):
        target = self.new_dir() / "fx"
        fx.make_fixtures(target, ["tab-binary-basic"])
        path = target / fx.MANIFEST_FILE
        data = json.loads(path.read_text(encoding="utf-8"))
        data["seed"] = 99
        path.write_text(json.dumps(data), encoding="utf-8")
        report = fx.check_fixtures(target)
        self.assertEqual(report["verdict"], "FAIL")
        self.assertIn("fixtures_sha256", " ".join(report["problems"]))
        self.assertEqual(fx.check_fixtures(self.new_dir())["verdict"], "FAIL")

    def test_no_absolute_paths_and_truth_kept_apart(self):
        for entry in self.manifest["files"]:
            self.assertFalse(entry["path"].startswith("/"))
            self.assertNotIn("\\", entry["path"])
            if entry["role"] == "truth":
                self.assertTrue(entry["path"].endswith("/scoring/test_truth.csv"))
        for path in self.root.rglob("*.csv"):
            self.assertIsNone(fx.ABSOLUTE.search(path.read_text(encoding="utf-8")), path)


class ContentTests(FixtureBase):
    def scenario_files(self, sid):
        base = self.root / sid
        return (read_csv(base / "train.csv"), read_csv(base / "test.csv"),
                read_csv(base / "sample_submission.csv"), read_csv(base / "scoring" / "test_truth.csv"))

    def test_split_contract_for_every_scenario(self):
        for s in cat.SCENARIOS:
            with self.subTest(s["id"]):
                train, test, sub, truth = self.scenario_files(s["id"])
                self.assertEqual(len(train), s["train_rows"])
                self.assertEqual(len(test), s["test_rows"])
                self.assertIn(s["target"], train[0])
                self.assertNotIn(s["target"], test[0])
                ids = [r["id"] for r in test]
                self.assertEqual([r["id"] for r in sub], ids)
                self.assertEqual([r["id"] for r in truth], ids)
                self.assertFalse(set(ids) & {r["id"] for r in train})
                if s["classes"]:
                    self.assertEqual({r[s["target"]] for r in train} - set(s["classes"]), set())
                    self.assertGreaterEqual(len({r[s["target"]] for r in train}), 2)
                else:
                    [float(r[s["target"]]) for r in train]
                info = json.loads((self.root / s["id"] / "scenario.json").read_text(encoding="utf-8"))
                self.assertEqual(info["scenario"]["id"], s["id"])
                self.assertEqual(info["files"]["scoring/test_truth.csv"], "truth")

    def test_edge_cases_are_present(self):
        train, _, _, _ = self.scenario_files("tab-binary-missing")
        self.assertTrue(any(r["monthly"] == "" or r["plan"] == "" for r in train))
        train, test, _, truth = self.scenario_files("tab-multiclass-imbalanced")
        labels = [r["grade"] for r in train] + [r["grade"] for r in truth]
        self.assertLess(labels.count("3") / len(labels), 0.10)
        self.assertGreater(labels.count("3"), 0)
        train, _, _, _ = self.scenario_files("tab-regression-messy")
        self.assertEqual({r["constant"] for r in train}, {"same"})
        rows = [tuple(v for k, v in r.items() if k != "id") for r in train]
        self.assertLess(len(set(rows)), len(rows))
        self.assertGreater(len({r["code"] for r in train}), len(train) * 0.8)
        train, _, _, _ = self.scenario_files("text-multiclass-unicode")
        self.assertTrue(any(any(ord(ch) > 127 for ch in r["text"]) for r in train))

    def test_media_files_are_valid(self):
        train, _, _, _ = self.scenario_files("image-multiclass-shapes")
        png = (self.root / "image-multiclass-shapes" / train[0]["image_path"]).read_bytes()
        self.assertEqual(png[:8], b"\x89PNG\r\n\x1a\n")
        self.assertEqual(struct.unpack(">II", png[16:24]), (16, 16))
        train, _, _, _ = self.scenario_files("audio-binary-tones")
        with wave.open(str(self.root / "audio-binary-tones" / train[0]["audio_path"]), "rb") as handle:
            self.assertEqual((handle.getnchannels(), handle.getsampwidth(), handle.getframerate(), handle.getnframes()),
                             (1, 2, 8000, 2000))
        train, _, _, _ = self.scenario_files("video-binary-motion")
        avi = (self.root / "video-binary-motion" / train[0]["video_path"]).read_bytes()
        self.assertEqual((avi[:4], avi[8:12]), (b"RIFF", b"AVI "))
        self.assertEqual(struct.unpack("<I", avi[4:8])[0], len(avi) - 8)
        self.assertEqual(avi.count(b"00dc") - 8, 8)   # 8 frame chunks + 8 index entries
        train, _, _, _ = self.scenario_files("multimodal-binary")
        for row in train:
            self.assertTrue((self.root / "multimodal-binary" / row["image_path"]).is_file())


class CliAndSafetyTests(FixtureBase):
    def test_cli_make_and_check(self):
        target = self.new_dir() / "cli"
        code, out, _ = run_cli("make", "--output-dir", str(target), "--scenario", "tab-regression-basic")
        self.assertEqual(code, 0)
        self.assertIn("fixtures_sha256", out)
        code, out, _ = run_cli("check", "--fixtures", str(target), "--deep")
        self.assertEqual(code, 0)
        self.assertIn("PASS", out)
        code, _, err = run_cli("make", "--output-dir", str(target))
        self.assertEqual(code, 2)
        self.assertIn("already exists", err)
        (target / "tab-regression-basic" / "test.csv").write_text("x\n", encoding="utf-8")
        code, out, _ = run_cli("check", "--fixtures", str(target), "--json")
        self.assertEqual(code, 3)
        self.assertEqual(json.loads(out)["verdict"], "FAIL")

    def test_sources_use_no_network_or_subprocess(self):
        import src.cross_testing.catalog as c1
        import src.cross_testing.cli as c2
        for module in (fx, c1, c2):
            source = Path(module.__file__).read_text(encoding="utf-8")
            for word in ("subprocess", "socket", "urllib", "requests", "http.client", "os.system"):
                self.assertNotIn(word, source, f"{module.__name__} mentions {word}")


if __name__ == "__main__":
    unittest.main()
