import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from src.model_installation import InstallationError, load_registry, run_install_report
from src.model_installation.__main__ import run as cli_run
from tests.test_model_installation_download import FREE, PRESENT, FakeApi, FakeDownloader, make_decision, make_info
from tests.test_model_installation_verify import CONFIG, GOOD
from tests.test_model_installation_registry import make_local_decision


VALID = {"model.safetensors": GOOD, "config.json": CONFIG, "README.md": b"# hi\n"}


def injected(**extra):
    return dict(environ={}, find_spec=PRESENT, free_bytes=FREE, **extra)


class InstallReportTests(unittest.TestCase):
    def test_offline_report_then_online_plan_then_install(self):
        with tempfile.TemporaryDirectory() as tmp:
            dec = make_decision(tmp)
            models = Path(tmp) / "models"
            with mock.patch("urllib.request.urlopen", side_effect=AssertionError("network used")):
                first = run_install_report(dec, models, Path(tmp) / "r1", **injected())
            self.assertEqual(first["status"], "READY_TO_DOWNLOAD")
            self.assertIn("--online", " ".join(first["next_steps"]))
            self.assertFalse(models.exists())
            api, dl = FakeApi(make_info(VALID)), FakeDownloader(VALID)
            second = run_install_report(dec, models, Path(tmp) / "r2", online=True, **injected(api=api, downloader=dl))
            self.assertEqual(second["status"], "READY_TO_DOWNLOAD")
            self.assertEqual(dl.calls, [])
            self.assertIn("--online --execute", second["next_steps"][0])
            third = run_install_report(dec, models, Path(tmp) / "r3", online=True, execute=True, smoke=True,
                                       **injected(api=api, downloader=dl))
            self.assertEqual(third["status"], "INSTALLED")
            self.assertEqual(third["verification"]["overall"], "VERIFIED")
            for name in ("stage12_report.json", "stage12_summary.md"):
                raw = (Path(tmp) / "r3" / name).read_bytes()
                self.assertNotIn(b"\r", raw)
            self.assertEqual(json.loads((Path(tmp) / "r3" / "stage12_report.json").read_bytes())["status"],
                             "INSTALLED")
            self.assertEqual(len(load_registry(models)["models"]), 1)
            self.assertIn("Stage 13", (Path(tmp) / "r3" / "stage12_summary.md").read_text("utf-8"))

    def test_refusals(self):
        with tempfile.TemporaryDirectory() as tmp:
            dec = make_decision(tmp)
            with self.assertRaises(InstallationError):
                run_install_report(dec, Path(tmp) / "m", Path(tmp) / "r", execute=True, **injected())
            (Path(tmp) / "full").mkdir()
            (Path(tmp) / "full" / "x").write_text("x", encoding="utf-8")
            with self.assertRaises(InstallationError):
                run_install_report(dec, Path(tmp) / "m", Path(tmp) / "full", **injected())
            manifest = dec / "install_manifest.json"
            manifest.write_bytes(manifest.read_bytes() + b" ")
            blocked = run_install_report(dec, Path(tmp) / "m", Path(tmp) / "rb", **injected())
            self.assertEqual(blocked["status"], "BLOCKED")
            self.assertFalse((Path(tmp) / "m").exists())

    def test_local_weights_need_the_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            dec, weights = make_local_decision(tmp, {"model.safetensors": GOOD, "config.json": CONFIG})
            models = Path(tmp) / "models"
            plain = run_install_report(dec, models, Path(tmp) / "r1", **injected())
            self.assertEqual(plain["status"], "REUSE_LOCAL")
            self.assertFalse(models.exists())
            done = run_install_report(dec, models, Path(tmp) / "r2", register_local_weights=True, **injected())
            self.assertEqual(done["status"], "REGISTERED_LOCAL")
            self.assertIsNotNone(done["verification"])
            self.assertTrue((weights / "model.safetensors").is_file())
            again = run_install_report(dec, models, Path(tmp) / "r3", **injected())     # already registered
            self.assertIsNotNone(again["verification"])

    def test_cli_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            dec = make_decision(tmp)
            out = io.StringIO()
            with redirect_stdout(out), mock.patch("src.model_installation.preflight._free_bytes", return_value=10 ** 12), \
                    mock.patch("src.model_installation.preflight.importlib.util.find_spec", side_effect=PRESENT):
                self.assertEqual(cli_run(["report", "--decision", str(dec), "--models-dir", str(Path(tmp) / "m"),
                                          "--output-dir", str(Path(tmp) / "r")]), 0)
            self.assertIn("Status: READY_TO_DOWNLOAD", out.getvalue())
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                self.assertEqual(cli_run(["report", "--decision", str(Path(tmp) / "nope"), "--output-dir",
                                          str(Path(tmp) / "r9")]), 2)
                self.assertEqual(cli_run(["report", "--decision", str(dec), "--execute", "--output-dir",
                                          str(Path(tmp) / "r8")]), 2)


if __name__ == "__main__":
    unittest.main()
