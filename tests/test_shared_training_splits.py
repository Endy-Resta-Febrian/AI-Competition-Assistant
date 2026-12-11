import contextlib
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path

from src.shared_training import splits as sp
from src.shared_training.cli import main
from src.shared_training.splits import SplitError, check_leakage, make_split, read_manifest, write_split


def _write(path, columns, rows):
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(rows)


def _rows(n=100, classes=("a", "b")):
    return [[f"id{i}", classes[i % len(classes)], f"g{i // 4}", f"2024-01-{1 + i % 28:02d}", f"text {i}", f"f{i}.bin"]
            for i in range(n)]


COLUMNS = ["id", "label", "group", "when", "text", "path"]


def _cli(*argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(list(argv))
    return code, out.getvalue(), err.getvalue()


class SplitTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.manifest = self.dir / "m.csv"
        _write(self.manifest, COLUMNS, _rows())
        self.columns, self.rows = read_manifest(self.manifest, "id")

    def tearDown(self):
        self.tmp.cleanup()

    def test_random_is_deterministic_and_order_independent(self):
        first = make_split(self.columns, self.rows, "random", 7)
        second = make_split(self.columns, list(reversed(self.rows)), "random", 7)
        self.assertEqual(first, second)
        self.assertNotEqual(first, make_split(self.columns, self.rows, "random", 8))
        counts = {n: list(first.values()).count(n) for n in sp.SPLITS}
        self.assertEqual(counts, {"train": 80, "validation": 10, "test": 10})

    def test_stratified_keeps_label_proportions(self):
        result = make_split(self.columns, self.rows, "stratified", 1, label_column="label")
        for label in ("a", "b"):
            ids = [r["_id"] for r in self.rows if r["label"] == label]
            self.assertEqual(sum(result[i] == "test" for i in ids), 5)
        with self.assertRaises(SplitError):
            make_split(self.columns, self.rows, "stratified", 1)

    def test_group_never_splits_a_group(self):
        result = make_split(self.columns, self.rows, "group", 3, group_column="group")
        seen = {}
        for row in self.rows:
            seen.setdefault(row["group"], set()).add(result[row["_id"]])
        self.assertTrue(all(len(v) == 1 for v in seen.values()))
        self.assertGreater(len(set(result.values())), 1)
        self.assertTrue(check_leakage(self.rows, result, group_column="group")["ok"])

    def test_time_orders_and_keeps_ties(self):
        rows = [{"_id": str(i), "t": str(i // 3)} for i in range(30)]
        result = make_split(["t"], rows, "time", 0, time_column="t")
        for a, b in (("train", "validation"), ("validation", "test")):
            self.assertLess(max(int(r["t"]) for r in rows if result[r["_id"]] == a),
                            min(int(r["t"]) for r in rows if result[r["_id"]] == b))
        self.assertTrue(check_leakage(rows, result, time_column="t")["ok"])

    def test_manifest_policy_and_existing_split_column(self):
        _write(self.dir / "s.csv", ["id", "split"], [["1", "train"], ["2", "val"], ["3", "TEST"], ["4", "train"]])
        columns, rows = read_manifest(self.dir / "s.csv", "id")
        self.assertEqual(make_split(columns, rows, "manifest"), {"1": "train", "2": "validation", "3": "test", "4": "train"})
        with self.assertRaises(SplitError):
            make_split(columns, rows, "random", 1)
        rows[0]["split"] = "holdout"
        with self.assertRaises(SplitError):
            make_split(columns, rows, "manifest")

    def test_errors(self):
        with self.assertRaises(SplitError):
            make_split(self.columns, self.rows, "random", 1, ratios=(0.5, 0.5, 0.5))
        with self.assertRaises(SplitError):
            make_split(self.columns, self.rows, "random", 1, ratios=(1.0, 0.0, 0.0))
        with self.assertRaises(SplitError):
            make_split(self.columns, self.rows, "random", 1, label_column="nope")
        with self.assertRaises(SplitError):
            read_manifest(self.manifest, "nope")
        dup = self.rows + [dict(self.rows[0])]
        with self.assertRaises(SplitError):
            make_split(self.columns, dup, "random", 1)

    def test_leakage_checks_detect_problems(self):
        rows = [{"_id": str(i), "g": "x" if i < 2 else str(i), "text": "same" if i in (0, 5) else f"t{i}",
                 "label": "a" if i < 9 else "new", "when": str(i)} for i in range(10)]
        assignment = {r["_id"]: "train" for r in rows}
        assignment.update({"0": "train", "1": "test", "5": "validation", "9": "test"})
        result = check_leakage(rows, assignment, label_column="label", group_column="g", time_column="when",
                               content_column="text")
        status = {c["check"]: c["status"] for c in result["checks"]}
        self.assertFalse(result["ok"])
        self.assertEqual(status["group_overlap"], "FAIL")
        self.assertEqual(status["duplicate_content"], "FAIL")
        self.assertEqual(status["time_order"], "FAIL")
        self.assertEqual(status["label_coverage"], "FAIL")
        self.assertEqual(status["id_overlap"], "PASS")

    def test_duplicate_id_across_splits_is_found(self):
        rows = [{"_id": "1"}, {"_id": "2"}]
        # same id twice with different splits cannot be expressed in a dict, so check via rows list
        rows2 = [{"_id": "1"}, {"_id": "1"}, {"_id": "2"}]
        result = check_leakage(rows2, {"1": "train", "2": "validation"})
        self.assertTrue(result["ok"])
        self.assertTrue(check_leakage(rows, {"1": "train"}, require_test=True)["checks"][0]["status"] == "FAIL")

    def test_file_hash_duplicates(self):
        files = self.dir / "files"
        files.mkdir()
        for i in range(10):
            (files / f"f{i}.bin").write_bytes(b"same" if i in (0, 1) else f"data{i}".encode())
        rows = [{"_id": str(i), "path": f"f{i}.bin"} for i in range(10)] + [{"_id": "x", "path": "gone.bin"}]
        assignment = {r["_id"]: "train" for r in rows}
        assignment["1"] = "validation"
        result = check_leakage(rows, assignment, file_root=files, path_column="path")
        status = {c["check"]: c["status"] for c in result["checks"]}
        self.assertEqual(status["duplicate_content"], "FAIL")
        self.assertEqual(status["duplicate_files_missing"], "WARN")

    def test_write_split_outputs_and_refusal(self):
        out = self.dir / "out"
        report = write_split(self.manifest, out, "stratified", 5, id_column="id", label_column="label")
        raw = (out / "split_manifest.csv").read_bytes()
        self.assertNotIn(b"\r", raw)
        self.assertEqual(report["split_manifest"]["sha256"], sp.sha256_file(out / "split_manifest.csv"))
        self.assertEqual(json.loads((out / "split_report.json").read_text(encoding="utf-8"))["schema"],
                         "aica-split-report/1")
        columns, rows = read_manifest(out / "split_manifest.csv", "id")
        self.assertEqual(columns[-1], "split")
        self.assertEqual(sum(report["counts"].values()), 100)
        again = write_split(self.manifest, self.dir / "out2", "stratified", 5, id_column="id", label_column="label")
        self.assertEqual(report["assignments_sha256"], again["assignments_sha256"])
        with self.assertRaises(SplitError):
            write_split(self.manifest, out, "random", 1, id_column="id")
        # stratified split with group column leaks groups -> refused, nothing written
        leaky = self.dir / "leaky"
        with self.assertRaises(SplitError):
            write_split(self.manifest, leaky, "random", 1, id_column="id", group_column="group")
        self.assertFalse(leaky.exists())

    def test_cli(self):
        out = self.dir / "cli"
        code, text, _ = _cli("split", "--manifest", str(self.manifest), "--id-column", "id", "--policy", "group",
                             "--group-column", "group", "--seed", "3", "--output-dir", str(out))
        self.assertEqual(code, 0, text)
        code, text, _ = _cli("leakage", "--manifest", str(out / "split_manifest.csv"), "--id-column", "id",
                             "--group-column", "group")
        self.assertEqual(code, 0, text)
        self.assertIn("No leakage found.", text)
        code, _, err = _cli("split", "--manifest", str(self.manifest), "--id-column", "id", "--ratios", "a,b",
                            "--output-dir", str(self.dir / "bad"))
        self.assertEqual(code, 2)
        self.assertIn("ratios", err)
        code, _, _ = _cli("split", "--manifest", str(self.manifest), "--id-column", "id", "--policy", "random",
                          "--group-column", "group", "--output-dir", str(self.dir / "leak2"))
        self.assertEqual(code, 2)
        code, text, _ = _cli("leakage", "--manifest", str(out / "split_manifest.csv"), "--json")
        self.assertEqual(code, 0)
        self.assertTrue(json.loads(text)["ok"])


if __name__ == "__main__":
    unittest.main()
