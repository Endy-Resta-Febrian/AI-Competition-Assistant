import contextlib
import io
import json
import os
import shutil
import unittest

from src.experiment_management import (
    build_manifest,
    build_report,
    generate_notebook,
    read_registry,
    run_stage15_report,
    write_manifest,
)
from src.experiment_management import pipeline as pipe
from src.experiment_management.cli import main
from tests.test_experiment_management_lineage import World
from tests.test_experiment_management_notebook_guard import FAKE_TOKEN
from tests.test_experiment_management_registry import FAKE_ENV


class PipelineBase(World):
    def report(self, **kw):
        kw.setdefault("base_dir", self.dir)
        return build_report(self.reg, **kw)

    def add_manifests(self, folder):
        for item_id, item in self.items().items():
            manifest = build_manifest(item["kind"], self.dir / item["path"], self.dir, env=FAKE_ENV)
            write_manifest(manifest, folder / f"{item_id}.json")

    def add_notebooks(self, folder):
        for item_id, item in self.items().items():
            generate_notebook(item["kind"], self.dir / item["path"], folder / f"{item_id}.ipynb", self.dir, env=FAKE_ENV)

    def items(self):
        from src.experiment_management import registry as reg
        return reg.current_items(read_registry(self.reg)[0])


class StatusTests(PipelineBase):
    def test_no_items(self):
        self.assertEqual(self.report()["status"], pipe.NO_ITEMS)

    def test_new_things_on_disk_need_a_sync(self):
        report = self.report(predictions_root=self.dir / "preds", runs_root=self.dir / "runs")
        self.assertEqual(report["status"], pipe.NEEDS_SYNC, report["unsynced"])
        self.assertIn("sync --registry", report["next_steps"][0])
        self.build()
        report = self.report(predictions_root=self.dir / "preds")
        self.assertEqual(report["status"], pipe.UP_TO_DATE)

    def test_registered_items_are_up_to_date(self):
        self.build()
        report = self.report()
        self.assertEqual(report["status"], pipe.UP_TO_DATE)
        self.assertEqual(report["items"]["total"], 3)
        self.assertEqual(report["items"]["by_kind"], {"prediction": 1, "run": 1, "submission": 1})
        self.assertEqual(report["lineage"]["unresolved"], [])
        self.assertEqual(report["stale"]["items"], [])

    def test_manifests_and_notebooks_are_asked_for_in_order(self):
        self.build()
        manifests, notebooks = self.dir / "manifests", self.dir / "notebooks"
        manifests.mkdir()
        notebooks.mkdir()
        report = self.report(manifests=manifests, notebooks=notebooks)
        self.assertEqual(report["status"], pipe.NEEDS_MANIFESTS)
        self.assertEqual(len(report["items_without_manifest"]), 3)
        self.assertIn("manifest --kind", report["next_steps"][0])
        self.add_manifests(manifests)
        report = self.report(manifests=manifests, notebooks=notebooks)
        self.assertEqual(report["status"], pipe.NEEDS_NOTEBOOKS)
        self.assertEqual(len(report["manifests"]), 3)
        self.assertIn("notebook --kind", report["next_steps"][0])
        self.add_notebooks(notebooks)
        report = self.report(manifests=manifests, notebooks=notebooks)
        self.assertEqual(report["status"], pipe.UP_TO_DATE, report["next_steps"])
        self.assertEqual({r["verdict"] for r in report["notebooks"]}, {"PASS"})
        self.assertEqual(report["items_without_notebook"], [])

    def test_a_changed_folder_makes_the_records_stale(self):
        self.build()
        shutil.rmtree(self.sub_dir)
        report = self.report()
        self.assertEqual(report["status"], pipe.STALE_RECORDS)
        self.assertEqual(report["stale"]["counts"]["MISSING"], 1)
        self.assertIn("stale --registry", report["next_steps"][0])

    def test_a_changed_input_file_makes_a_manifest_stale(self):
        self.build()
        manifests = self.dir / "manifests"
        self.add_manifests(manifests)
        # change a recorded file that is not part of the registry state
        sample = self.dir / "sample_submission.csv"
        sample.write_bytes(sample.read_bytes() + b"t99,0\n")
        report = self.report(manifests=manifests)
        self.assertIn("INPUTS_CHANGED", {r["verdict"] for r in report["manifests"]})
        self.assertEqual(report["status"], pipe.STALE_RECORDS)

    def test_a_failing_notebook_or_broken_registry_is_a_problem(self):
        self.build()
        notebooks = self.dir / "notebooks"
        notebooks.mkdir()
        bad = {"nbformat": 4, "nbformat_minor": 5, "metadata": {}, "cells": [
            {"cell_type": "markdown", "id": "a", "metadata": {}, "source": [f"token = '{FAKE_TOKEN}'"]}]}
        (notebooks / "bad.ipynb").write_text(json.dumps(bad), encoding="utf-8")
        report = self.report(notebooks=notebooks)
        self.assertEqual(report["status"], pipe.PROBLEMS)
        self.assertIn("fails the guard", report["next_steps"][0])
        self.assertNotIn(FAKE_TOKEN, json.dumps(report))
        (self.reg / "registry.jsonl").write_bytes(b"junk\n")
        report = self.report()
        self.assertEqual(report["status"], pipe.PROBLEMS)
        self.assertFalse(report["registry_ok"])

    def test_missing_folders_are_refused(self):
        self.build()
        with self.assertRaises(pipe.ReportError):
            self.report(manifests=self.dir / "nope")
        with self.assertRaises(pipe.ReportError):
            self.report(notebooks=self.dir / "nope")


class WriteTests(PipelineBase):
    def test_report_files_and_nothing_else_changes(self):
        self.build()
        before = sorted((str(p), p.stat().st_size) for p in self.dir.rglob("*") if p.is_file())
        out = self.dir / "report15"
        report = run_stage15_report(self.reg, out, base_dir=self.dir)
        self.assertEqual(sorted(p.name for p in out.iterdir()), ["stage15_report.json", "stage15_summary.md"])
        after = sorted((str(p), p.stat().st_size) for p in self.dir.rglob("*") if p.is_file() and out not in p.parents)
        self.assertEqual(after, before)
        data = json.loads((out / "stage15_report.json").read_text(encoding="utf-8"))
        self.assertEqual(data["schema"], pipe.REPORT_SCHEMA)
        self.assertEqual(data["status"], report["status"])
        text = (out / "stage15_summary.md").read_text(encoding="utf-8")
        self.assertIn("Status: **UP_TO_DATE**", text)
        self.assertNotIn(b"\r", (out / "stage15_summary.md").read_bytes())
        with self.assertRaises(pipe.ReportError):
            run_stage15_report(self.reg, out, base_dir=self.dir)

    def test_summary_lists_problems(self):
        self.build()
        shutil.rmtree(self.sub_dir)
        text = pipe.render_summary(self.report())
        self.assertIn("STALE_RECORDS", text)
        self.assertIn("MISSING", text)


class CliTests(PipelineBase):
    def test_report_command(self):
        self.build()
        out, err = io.StringIO(), io.StringIO()
        cwd = os.getcwd()
        os.chdir(self.dir)
        try:
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = main(["report", "--registry", str(self.reg), "--output-dir", str(self.dir / "r15")])
                again = main(["report", "--registry", str(self.reg), "--output-dir", str(self.dir / "r15")])
        finally:
            os.chdir(cwd)
        self.assertEqual(code, 0, err.getvalue())
        self.assertIn("status: UP_TO_DATE", out.getvalue())
        self.assertEqual(again, 2)


if __name__ == "__main__":
    unittest.main()
