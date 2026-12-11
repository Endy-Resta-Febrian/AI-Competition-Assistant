import copy
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from pathlib import Path

from src.model_installation import install_model
from src.model_installation.registry import update_entry
from src.model_recommendation import scan_run_folders
from src.shared_training import (
    ContractError,
    check_run_folder,
    example_spec,
    init_run,
    read_metadata,
    spec_from_decision,
    update_run,
    validate_spec,
)
from src.shared_training.__main__ import run as cli_run
from src.shared_training.contract import file_sha256
from tests.test_model_installation_download import FREE, PRESENT, SHA, FakeApi, FakeDownloader, make_decision, make_info
from tests.test_model_installation_pipeline import VALID

KEY = "acme/efficientnet-b0@" + SHA


def statuses(result):
    return {c["check"]: c["status"] for c in result["checks"]}


class Fixture:
    def __init__(self, tmp):
        self.tmp = Path(tmp)
        self.decision = make_decision(tmp)
        self.models = self.tmp / "models"
        install_model(self.decision, self.models, online=True, execute=True, api=FakeApi(make_info(VALID)),
                      downloader=FakeDownloader(VALID), environ={}, find_spec=PRESENT, free_bytes=FREE)
        self.manifest = self.tmp / "split_manifest.csv"
        self.manifest.write_text("path,label,split\na.jpg,x,train\n", encoding="utf-8")

    def spec(self, **changes):
        spec = example_spec()
        spec["model"] = {"kind": "registered", "key": KEY, "initialization": "pretrained",
                         "decision": str(self.decision)}
        spec["dataset"] = {"name": "demo", "manifest": str(self.manifest),
                           "manifest_sha256": file_sha256(self.manifest)}
        for key, value in changes.items():
            spec[key] = value
        return spec

    def scratch(self):
        spec = self.spec()
        spec["model"] = {"kind": "scratch", "name": "mobilenet_v3_small", "initialization": "scratch"}
        return spec


class ContractTests(unittest.TestCase):
    def test_valid_specs(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Fixture(tmp)
            result = validate_spec(f.spec(), f.models)
            self.assertTrue(result["ok"], result["checks"])
            self.assertEqual(statuses(result)["compliance"], "PASS")
            self.assertEqual(statuses(result)["model_source"], "WARN")            # never verified
            self.assertTrue(validate_spec(f.scratch())["ok"])
            baseline = f.scratch()
            baseline["model"] = {"kind": "baseline", "baseline_id": "logreg", "initialization": "scratch"}
            self.assertTrue(validate_spec(baseline)["ok"])
            self.assertEqual(result["spec_sha256"], validate_spec(f.spec(), f.models)["spec_sha256"])

    def test_model_and_compliance_failures(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Fixture(tmp)
            no_decision = f.spec()
            del no_decision["model"]["decision"]
            self.assertEqual(statuses(validate_spec(no_decision, f.models))["compliance"], "FAIL")
            wrong = f.spec()
            wrong["model"]["key"] = "acme/efficientnet-b0@" + "8" * 40
            self.assertEqual(statuses(validate_spec(wrong, f.models))["model_source"], "FAIL")
            self.assertEqual(statuses(validate_spec(f.spec()))["model_source"], "FAIL")      # no models_dir
            other = Path(tmp) / "other_decision"
            other.mkdir()
            bad = f.spec()
            bad["model"]["decision"] = str(other)
            self.assertEqual(statuses(validate_spec(bad, f.models))["compliance"], "FAIL")
            tampered = f.spec()
            manifest = f.decision / "install_manifest.json"
            manifest.write_bytes(manifest.read_bytes() + b" ")
            self.assertEqual(statuses(validate_spec(tampered, f.models))["compliance"], "FAIL")

    def test_registered_files_and_last_verification(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Fixture(tmp)
            update_entry(f.models, KEY, {"last_verified": {"overall": "FAILED"}})
            self.assertEqual(statuses(validate_spec(f.spec(), f.models))["model_source"], "FAIL")
            update_entry(f.models, KEY, {"last_verified": {"overall": "VERIFIED"}})
            self.assertEqual(statuses(validate_spec(f.spec(), f.models))["model_source"], "PASS")
            weights = f.models / "acme--efficientnet-b0" / SHA / "model.safetensors"
            weights.write_bytes(weights.read_bytes() + b"x")
            self.assertEqual(statuses(validate_spec(f.spec(), f.models))["model_source"], "FAIL")
            self.assertEqual(statuses(validate_spec(f.spec(), f.models, check_files=False))["model_source"], "PASS")

    def test_dataset_splits_training_and_metric_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Fixture(tmp)
            base = f.scratch()

            def failed(mutate, check):
                spec = copy.deepcopy(base)
                mutate(spec)
                result = validate_spec(spec)
                self.assertEqual(statuses(result).get(check), "FAIL", (check, result["checks"]))
                self.assertFalse(result["ok"])

            failed(lambda s: s["dataset"].pop("manifest_sha256"), "dataset")
            failed(lambda s: s["dataset"].update(manifest_sha256="0" * 64), "dataset")
            failed(lambda s: s["dataset"].update(manifest=str(Path(tmp) / "none.csv")), "dataset")
            failed(lambda s: s["dataset"].update(name="bad name!"), "dataset")
            failed(lambda s: s["splits"].update(use_test=True), "splits")
            failed(lambda s: s["splits"].update(policy="shuffle"), "splits")
            failed(lambda s: s["splits"].update(seed="x"), "splits")
            failed(lambda s: s["training"].update(batch_size=0), "training")
            failed(lambda s: s["training"].update(learning_rate=True), "training")
            failed(lambda s: s["training"].update(precision="fp64"), "training")
            failed(lambda s: s["metrics"].update(primary="rmse"), "task_metric")
            failed(lambda s: s.update(task_type="telepathy"), "task_metric")
            failed(lambda s: s.update(run_name="../x"), "schema")
            failed(lambda s: s.update(modality="smell"), "schema")
            ack = copy.deepcopy(base)
            ack["splits"].update(use_test=True, final_test_acknowledged=True)
            self.assertEqual(statuses(validate_spec(ack))["splits"], "WARN")
            self.assertFalse(validate_spec({"schema": "other"})["ok"])
            self.assertFalse(validate_spec([1])["ok"])
            self.assertEqual(example_spec("regression", "tabular")["metrics"]["primary"], "rmse")

    def test_init_run_layout_status_and_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Fixture(tmp)
            runs = Path(tmp) / "runs"
            moment = datetime(2026, 12, 11, 10, 0, 0, tzinfo=timezone.utc)
            created = init_run(f.spec(), runs, f.models, now=moment)
            folder = Path(created["folder"])
            self.assertEqual(folder.relative_to(runs).as_posix(), "image/demo/efficientnet-b0_baseline1_20261211_100000")
            for name in ("run_spec.json", "run_metadata.json"):
                self.assertNotIn(b"\r", (folder / name).read_bytes())
            meta = read_metadata(folder)
            self.assertEqual((meta["status"], meta["pretrained"], meta["test_split_used"]), ("PLANNED", True, False))
            self.assertEqual(meta["model_id"], "efficientnet-b0")
            self.assertEqual(check_run_folder(folder), [])
            self.assertEqual(scan_run_folders([runs])[0], [])                     # no metrics yet: not evidence
            with self.assertRaises(ContractError):
                init_run(f.spec(), runs, f.models, now=moment)                    # same second: folder exists
            with self.assertRaises(ContractError):
                update_run(folder, "COMPLETED")                                    # PLANNED cannot jump
            update_run(folder, "RUNNING", device="cuda:0")
            with self.assertRaises(ContractError):
                update_run(folder, "RUNNING", spec_sha256="x")
            with self.assertRaises(ContractError):
                update_run(folder, "DONE")
            update_run(folder, "COMPLETED", best_epoch=3, training_seconds=12.5)
            self.assertEqual([h["status"] for h in read_metadata(folder)["history"]],
                             ["PLANNED", "RUNNING", "COMPLETED"])
            self.assertFalse((folder / "run_metadata.json.tmp").exists())
            (folder / "validation_summary.json").write_text(json.dumps({"evaluation_split": "validation",
                                                                         "macro_f1": 0.71}), encoding="utf-8")
            runs_found, _ = scan_run_folders([runs])
            self.assertEqual((runs_found[0].model, runs_found[0].pretrained, runs_found[0].metrics["macro_f1"]),
                             ("efficientnet-b0", True, 0.71))
            # a changed spec or a mismatching metadata is reported
            spec_file = folder / "run_spec.json"
            wrapper = json.loads(spec_file.read_text("utf-8"))
            wrapper["spec"]["training"]["max_epochs"] = 99
            spec_file.write_text(json.dumps(wrapper), encoding="utf-8")
            self.assertIn("run_spec.json was changed after the run was created", check_run_folder(folder))
            with self.assertRaises(ContractError):
                init_run(dict(f.scratch(), run_name="bad name"), runs)

    def test_spec_from_decision_and_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Fixture(tmp)
            dataset = {"name": "demo", "manifest": str(f.manifest), "manifest_sha256": file_sha256(f.manifest)}
            spec = spec_from_decision(f.decision, f.models, "multiclass_classification", "image", dataset, "r1")
            self.assertEqual(spec["model"]["key"], KEY)
            self.assertEqual(spec["model"]["decision"], str(f.decision))
            self.assertTrue(validate_spec(spec, f.models)["ok"])
            with self.assertRaises(ContractError):
                spec_from_decision(f.decision, f.models, "telepathy", "image", dataset)
            out = io.StringIO()
            spec_file = Path(tmp) / "specs" / "run1.json"
            with redirect_stdout(out):
                self.assertEqual(cli_run(["template", "--task", "regression", "--modality", "tabular"]), 0)
                json.loads(out.getvalue())
                self.assertEqual(cli_run(["from-decision", "--decision", str(f.decision), "--task",
                                          "multiclass_classification", "--modality", "image", "--dataset-name", "demo",
                                          "--manifest", str(f.manifest), "--output", str(spec_file)]), 0)
                self.assertEqual(cli_run(["validate", "--spec", str(spec_file), "--models-dir", str(f.models)]), 0)
                self.assertEqual(cli_run(["init", "--spec", str(spec_file), "--runs-root", str(Path(tmp) / "runs"),
                                          "--models-dir", str(f.models)]), 0)
            self.assertIn("PLANNED", out.getvalue())
            folder = next((Path(tmp) / "runs").rglob("run_spec.json")).parent
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                self.assertEqual(cli_run(["check", "--run", str(folder)]), 0)
                self.assertEqual(cli_run(["from-decision", "--decision", str(f.decision), "--task",
                                          "multiclass_classification", "--modality", "image", "--dataset-name", "demo",
                                          "--manifest", str(f.manifest), "--output", str(spec_file)]), 2)   # exists
                self.assertEqual(cli_run(["validate", "--spec", str(spec_file)]), 2)                       # no models-dir
                self.assertEqual(cli_run(["validate", "--spec", str(Path(tmp) / "none.json")]), 2)
                self.assertEqual(cli_run(["check", "--run", str(Path(tmp) / "none")]), 2)
                self.assertEqual(cli_run([]), 2)


if __name__ == "__main__":
    unittest.main()
