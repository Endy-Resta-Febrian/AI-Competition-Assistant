"""Phase 17.5: compatibility sweep over your own datasets.

Every dataset here is written into a temp folder by the test itself; temp
folders are removed with ignore_errors and the current folder is never changed.
"""

import contextlib
import io
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

from src.cross_testing import sweep as sw
from src.cross_testing.cli import main

SECRET_CELL = "SENTINEL_CELL_VALUE_XYZ"


def run_cli(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(list(argv))
    return code, out.getvalue(), err.getvalue()


def table(rows):
    return "\n".join(rows) + "\n"


class SweepBase(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="aica_p175_"))
        self.addCleanup(shutil.rmtree, str(self.root), True)
        self.data = self.root / "data"
        self.data.mkdir()

    def write(self, rel, text, encoding="utf-8"):
        path = self.data / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text.encode(encoding))
        return path

    def wine_like(self, name="wine.csv", rows=60):
        lines = ["acid;sugar;quality"] + [f"{7 + i % 5};{i * 0.5 + 1};{5 + i % 3}" for i in range(rows)]
        self.write(name, table(lines))

    def by_check(self, record):
        return {c["check"]: c for c in record["checks"]}


class TableTests(SweepBase):
    def test_semicolon_file_target_and_spec(self):
        self.wine_like()
        report = sw.sweep_datasets(self.data)
        rec = report["datasets"][0]
        self.assertEqual((rec["delimiter"], rec["rows"], rec["columns"], rec["modality"]), ("semicolon", 60, 3, "tabular"))
        checks = self.by_check(rec)
        self.assertEqual(checks["target"]["status"], "WARN")
        self.assertIn("ambiguous", checks["target"]["detail"])
        spec = {"wine.csv": {"target": "quality", "task": "regression"}}
        rec = sw.sweep_datasets(self.data, spec)["datasets"][0]
        self.assertEqual(self.by_check(rec)["target"]["status"], "PASS")
        self.assertEqual(rec["target"]["task"], "regression")
        rec = sw.sweep_datasets(self.data, {"wine.csv": {"target": "nope"}})["datasets"][0]
        self.assertEqual(self.by_check(rec)["target"]["status"], "FAIL")

    def test_problem_files(self):
        self.write("empty.csv", "a,b\n")
        self.write("broken.csv", "a,b\n\x00\x00\n1,2,3,4,5\n" + "x" * 10, encoding="utf-8")
        self.write("dups.csv", table(["id,x,k,y"] + ["1,1,c,1"] * 6 + ["2,2,c,0"]))
        self.write("latin.csv", table(["name,score", "caf\u00e9,1", "na\u00efve,2", "z,3"]), encoding="latin-1")
        report = sw.sweep_datasets(self.data)
        by = {r["path"]: r for r in report["datasets"]}
        self.assertEqual(by["empty.csv"]["status"], "FAIL")
        self.assertEqual(self.by_check(by["dups.csv"])["duplicates"]["status"], "WARN")
        self.assertEqual(self.by_check(by["dups.csv"])["constant"]["status"], "WARN")
        self.assertEqual(by["latin.csv"]["status"], "FAIL")      # not utf-8: reported, never a crash
        self.assertEqual(report["verdict"], "FAIL")

    def test_modality_and_media_files(self):
        (self.data / "img").mkdir()
        (self.data / "img" / "a.png").write_bytes(b"x")
        rows = ["path,label"] + [f"img/a.png,c{i % 2}" for i in range(4)] + ["img/missing.png,c0"]
        self.write("images.csv", table(rows))
        rec = sw.sweep_datasets(self.data)["datasets"][0]
        self.assertEqual(rec["modality"], "image")
        self.assertEqual(self.by_check(rec)["media_files"]["status"], "FAIL")
        self.assertIn("1 of 5", self.by_check(rec)["media_files"]["detail"])
        rows = ["path,label"] + [f"../../outside{i}.wav,x" for i in range(4)]
        self.write("audio.csv", table(rows))
        rec = {r["path"]: r for r in sw.sweep_datasets(self.data)["datasets"]}["audio.csv"]
        self.assertEqual(rec["modality"], "audio")
        self.assertEqual(self.by_check(rec)["media_files"]["status"], "FAIL")      # ".." is never followed

    def test_text_and_label_names(self):
        long = "this is a long free text sentence number %d about nothing in particular"
        self.write("reviews.csv", table(["text,label"] + [f'"{long % i}",{i % 2}' for i in range(30)]))
        self.write("test_labels.csv", table(["id,y_true"] + [f"{i},{i % 2}" for i in range(10)]))
        by = {r["path"]: r for r in sw.sweep_datasets(self.data)["datasets"]}
        self.assertEqual(by["reviews.csv"]["modality"], "text")
        self.assertEqual(self.by_check(by["test_labels.csv"])["label_names"]["status"], "WARN")
        self.assertEqual(self.by_check(by["reviews.csv"])["label_names"]["status"], "PASS")


class PairTests(SweepBase):
    def test_good_pair_and_bad_pairs(self):
        self.write("c/train.csv", table(["id,a,b,target"] + [f"{i},{i},{i % 3},{i % 2}" for i in range(20)]))
        self.write("c/test.csv", table(["id,a,b"] + [f"{100 + i},{i},{i % 3}" for i in range(8)]))
        spec = {"c/train.csv": {"target": "target", "task": "classification"}}
        pair = sw.sweep_datasets(self.data, spec)["pairs"][0]
        self.assertEqual((pair["train"], pair["test"], pair["status"]), ("c/train.csv", "c/test.csv", "PASS"))
        self.write("c/test.csv", table(["id,a,target"] + [f"{i},{i},1" for i in range(8)]))
        pair = sw.sweep_datasets(self.data, spec)["pairs"][0]
        checks = {c["check"]: c["status"] for c in pair["checks"]}
        self.assertEqual((checks["columns"], checks["test_target"], checks["id_overlap"]), ("FAIL", "FAIL", "FAIL"))
        self.assertEqual(pair["status"], "FAIL")

    def test_unreadable_partner_is_skipped(self):
        self.write("d/train.csv", table(["id,a,target"] + [f"{i},{i},{i % 2}" for i in range(10)]))
        self.write("d/test.csv", "id\n")
        pair = sw.sweep_datasets(self.data)["pairs"][0]
        self.assertEqual(pair["status"], "SKIP")


class SafetyTests(SweepBase):
    def test_no_cell_value_in_output(self):
        self.write("s.csv", table(["a,b,c"] + [f"{SECRET_CELL}{i},{i},{i % 2}" for i in range(10)]))
        report = sw.sweep_datasets(self.data)
        self.assertNotIn(SECRET_CELL, json.dumps(report))
        self.assertNotIn(SECRET_CELL, sw.render_sweep(report))
        self.assertNotIn(str(self.root), json.dumps(report))

    def test_reads_only_and_stays_inside(self):
        self.wine_like()
        before = sorted(p.relative_to(self.root).as_posix() for p in self.root.rglob("*"))
        sw.sweep_datasets(self.data)
        self.assertEqual(sorted(p.relative_to(self.root).as_posix() for p in self.root.rglob("*")), before)
        outside = self.root / "outside.csv"
        outside.write_text("a,b\n1,2\n3,4\n", encoding="utf-8")
        try:
            os.symlink(outside, self.data / "link.csv")
        except (OSError, NotImplementedError):
            self.skipTest("symbolic links are not available here")
        report = sw.sweep_datasets(self.data)
        self.assertEqual(report["skipped_links"], ["link.csv"])
        self.assertEqual([r["path"] for r in report["datasets"]], ["wine.csv"])

    def test_spec_validation(self):
        self.wine_like()
        bad = self.root / "spec.json"
        bad.write_text(json.dumps({"datasets": {"wine.csv": {"targt": "x"}}}), encoding="utf-8")
        with self.assertRaises(sw.SweepError):
            sw.load_spec(bad)
        bad.write_text(json.dumps({"datasets": {"wine.csv": {"task": "ranking"}}}), encoding="utf-8")
        with self.assertRaises(sw.SweepError):
            sw.load_spec(bad)
        with self.assertRaises(sw.SweepError):
            sw.sweep_datasets(self.data, {"other.csv": {}})
        with self.assertRaises(sw.SweepError):
            sw.sweep_datasets(self.root / "nowhere")

    def test_report_written_once(self):
        self.wine_like()
        report = sw.sweep_datasets(self.data)
        target = self.root / "out" / "sweep.json"
        sw.write_sweep_report(report, target)
        self.assertEqual(json.loads(target.read_text(encoding="utf-8"))["schema"], sw.SWEEP_SCHEMA)
        with self.assertRaises(sw.SweepError):
            sw.write_sweep_report(report, target)
        with self.assertRaises(sw.SweepError):
            sw.write_sweep_report(dict(report, note="see C:\\Users\\x"), self.root / "other.json")
        self.assertFalse((self.root / "other.json").exists())


class CliTests(SweepBase):
    def test_cli(self):
        self.wine_like()
        spec = self.root / "spec.json"
        spec.write_text(json.dumps({"datasets": {"wine.csv": {"target": "quality", "task": "regression"}}}), encoding="utf-8")
        code, text, err = run_cli("sweep", "--data", str(self.data), "--spec", str(spec),
                                  "--report", str(self.root / "r.json"))
        self.assertEqual(code, 0, err)
        self.assertIn("Dataset sweep", text)
        self.assertTrue((self.root / "r.json").is_file())
        code, text, _ = run_cli("sweep", "--data", str(self.data), "--json")
        self.assertEqual(json.loads(text)["datasets"][0]["path"], "wine.csv")
        self.write("bad.csv", "a,b\n")
        code, _, _ = run_cli("sweep", "--data", str(self.data))
        self.assertEqual(code, 3)
        code, _, err = run_cli("sweep", "--data", str(self.root / "nowhere"))
        self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
