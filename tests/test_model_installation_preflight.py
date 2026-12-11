import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from src.model_installation import (
    BLOCKED,
    NOTHING,
    READY,
    REUSE,
    InstallationError,
    evaluate,
    preflight,
    safe_destination,
    write_preflight,
)
from src.model_installation.__main__ import run as cli_run
from src.model_recommendation import decide
from tests.test_model_recommendation_decision import Setup

SHA = "7" * 40
GB = 1024 ** 3
PRESENT = lambda name: object()  # noqa: E731
ABSENT = lambda name: None  # noqa: E731


def checks(result):
    return {c["check"]: c for c in result["checks"]}


def make_decision(tmp, repo_id="acme/efficientnet-b0", **kwargs):
    s = Setup(tmp)
    decide(s.tmp / "rec", s.tmp / "dec", repo_id=repo_id, accept_conditions=True, **kwargs)
    return s.tmp / "dec"


class PreflightTests(unittest.TestCase):
    def test_hub_model_is_ready_to_download(self):
        with tempfile.TemporaryDirectory() as tmp:
            dec = make_decision(tmp)
            with mock.patch("urllib.request.urlopen", side_effect=AssertionError("network used")):
                result = preflight(dec, Path(tmp) / "models", environ={}, find_spec=PRESENT,
                                   free_bytes=lambda p: 500 * GB)
            self.assertEqual(result["overall"], READY, result["checks"])
            c = checks(result)
            self.assertEqual(c["decision_verified"]["status"], "PASS")
            self.assertEqual(c["revision_pinned"]["status"], "PASS")
            self.assertEqual(c["downloader"]["status"], "PASS")
            self.assertTrue(result["destination"].endswith("acme--efficientnet-b0" + "/" + SHA)
                            or result["destination"].endswith("acme--efficientnet-b0\\" + SHA))
            self.assertTrue(result["download_needed"])
            self.assertFalse((Path(tmp) / "models").exists())

    def test_missing_downloader_is_only_a_warning(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = preflight(make_decision(tmp), Path(tmp) / "m", environ={}, find_spec=ABSENT,
                               free_bytes=lambda p: 500 * GB)
            self.assertEqual(result["overall"], READY)
            self.assertEqual(checks(result)["downloader"]["status"], "WARN")

    def test_tampered_manifest_is_blocked(self):
        with tempfile.TemporaryDirectory() as tmp:
            dec = make_decision(tmp)
            manifest = dec / "install_manifest.json"
            manifest.write_bytes(manifest.read_bytes().replace(b"PENDING_STAGE_12", b"PENDING_STAGE_13"))
            result = preflight(dec, Path(tmp) / "m", environ={}, find_spec=PRESENT)
            self.assertEqual(result["overall"], BLOCKED)
            self.assertEqual(checks(result)["decision_verified"]["status"], "FAIL")
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                self.assertEqual(cli_run(["preflight", "--decision", str(dec)]), 2)

    def test_disk_space_blocks_and_unknown_warns(self):
        manifest = {"schema": "aica-install-manifest/1", "status": "PENDING_STAGE_12", "repo_id": "a/b",
                    "revision": SHA, "weights_available_locally": False, "estimated_download_gb": 10,
                    "gated": None}
        decision = {"choice": {"kind": "model", "repo_id": "a/b", "revision": SHA}}
        with tempfile.TemporaryDirectory() as tmp:
            small = evaluate(decision, manifest, tmp, 1.25, {}, PRESENT, lambda p: 5 * GB)
            self.assertEqual(small["overall"], BLOCKED)
            self.assertEqual(checks(small)["disk_space"]["status"], "FAIL")
            big = evaluate(decision, manifest, tmp, 1.25, {}, PRESENT, lambda p: 20 * GB)
            self.assertEqual(big["overall"], READY)
            unknown = evaluate(decision, dict(manifest, estimated_download_gb=None), tmp, 1.25, {}, PRESENT,
                               lambda p: 20 * GB)
            self.assertEqual(checks(unknown)["disk_space"]["status"], "WARN")
            self.assertEqual(unknown["overall"], READY)

    def test_gated_needs_token_and_value_is_not_reported(self):
        manifest = {"schema": "aica-install-manifest/1", "status": "PENDING_STAGE_12", "repo_id": "a/b",
                    "revision": SHA, "weights_available_locally": False, "estimated_download_gb": 1,
                    "gated": "manual"}
        decision = {"choice": {"kind": "model", "repo_id": "a/b", "revision": SHA}}
        with tempfile.TemporaryDirectory() as tmp:
            no_token = evaluate(decision, manifest, tmp, 1.25, {}, PRESENT, lambda p: 50 * GB)
            self.assertEqual(no_token["overall"], BLOCKED)
            with_token = evaluate(decision, manifest, tmp, 1.25, {"HF_TOKEN": "hf_SECRET123"}, PRESENT,
                                  lambda p: 50 * GB)
            self.assertEqual(with_token["overall"], READY)
            self.assertNotIn("SECRET123", json.dumps(with_token))

    def test_local_weights_reuse_and_pickle_warning(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "w"
            folder.mkdir()
            (folder / "model.safetensors").write_bytes(b"x")
            manifest = {"schema": "aica-install-manifest/1", "status": "PENDING_STAGE_12", "repo_id": "a/b",
                        "revision": None, "weights_available_locally": True, "local_path": str(folder)}
            decision = {"choice": {"kind": "model", "repo_id": "a/b", "revision": None}}
            result = evaluate(decision, manifest, tmp, 1.25, {}, PRESENT)
            self.assertEqual(result["overall"], REUSE, result["checks"])
            self.assertFalse(result["download_needed"])
            (folder / "model.safetensors").unlink()
            (folder / "pytorch_model.bin").write_bytes(b"x")
            result = evaluate(decision, manifest, tmp, 1.25, {}, PRESENT)
            self.assertEqual(result["overall"], REUSE)
            self.assertEqual(checks(result)["local_weights"]["status"], "WARN")
            (folder / "pytorch_model.bin").unlink()
            self.assertEqual(evaluate(decision, manifest, tmp, 1.25, {}, PRESENT)["overall"], BLOCKED)
            gone = dict(manifest, local_path=str(Path(tmp) / "missing"))
            self.assertEqual(evaluate(decision, gone, tmp, 1.25, {}, PRESENT)["overall"], BLOCKED)

    def test_baseline_dependencies(self):
        manifest = {"schema": "aica-install-manifest/1", "status": "NOTHING_TO_DOWNLOAD", "baseline_id": "bl",
                    "dependencies": ["scikit-learn", "torch"], "repo_id": None, "revision": None}
        decision = {"choice": {"kind": "baseline", "baseline_id": "bl"}}
        ok = evaluate(decision, manifest, ".", 1.25, {}, PRESENT)
        self.assertEqual(ok["overall"], NOTHING)
        self.assertEqual(checks(ok)["dependencies"]["status"], "PASS")
        seen = []
        missing = evaluate(decision, manifest, ".", 1.25, {}, lambda n: seen.append(n) or None)
        self.assertEqual(missing["overall"], NOTHING)
        self.assertEqual(checks(missing)["dependencies"]["status"], "WARN")
        self.assertEqual(seen, ["sklearn", "torch"])

    def test_destination_and_path_safety(self):
        with tempfile.TemporaryDirectory() as tmp:
            for bad in ("../x/y", "a/../b", "/abs/path", "a/b/c", "a b/c", ""):
                with self.assertRaises(InstallationError):
                    safe_destination(tmp, bad, SHA)
            with self.assertRaises(InstallationError):
                safe_destination(tmp, "a/b", "main")
            target = safe_destination(tmp, "a/b", SHA)
            self.assertEqual(target.parent.name, "a--b")
            target.mkdir(parents=True)
            (target / "keep.txt").write_text("x", encoding="utf-8")
            manifest = {"schema": "aica-install-manifest/1", "status": "PENDING_STAGE_12", "repo_id": "a/b",
                        "revision": SHA, "weights_available_locally": False, "estimated_download_gb": 1}
            decision = {"choice": {"kind": "model", "repo_id": "a/b", "revision": SHA}}
            result = evaluate(decision, manifest, tmp, 1.25, {}, PRESENT, lambda p: 50 * GB)
            self.assertEqual(result["overall"], BLOCKED)
            self.assertEqual(checks(result)["destination"]["status"], "FAIL")

    def test_manifest_mismatch_and_cli_output(self):
        decision = {"choice": {"kind": "model", "repo_id": "a/b", "revision": SHA}}
        manifest = {"schema": "aica-install-manifest/1", "status": "PENDING_STAGE_12", "repo_id": "a/other",
                    "revision": SHA, "weights_available_locally": False}
        self.assertEqual(evaluate(decision, manifest, ".", 1.25, {}, PRESENT)["overall"], BLOCKED)
        with tempfile.TemporaryDirectory() as tmp:
            dec = make_decision(tmp)
            out = Path(tmp) / "out"
            buffer = io.StringIO()
            with redirect_stdout(buffer), mock.patch("src.model_installation.preflight._free_bytes",
                                                     return_value=500 * GB):
                code = cli_run(["preflight", "--decision", str(dec), "--models-dir", str(Path(tmp) / "m"),
                                "--output-dir", str(out)])
            self.assertIn(code, (0,))
            data = (out / "install_preflight.json").read_bytes()
            self.assertNotIn(b"\r", data)
            self.assertNotIn(b"\r", (out / "install_preflight.md").read_bytes())
            self.assertEqual(json.loads(data)["overall"], READY)
            with self.assertRaises(InstallationError):
                write_preflight(json.loads(data), out)
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                self.assertEqual(cli_run(["preflight", "--decision", str(Path(tmp) / "nope")]), 2)
                self.assertEqual(cli_run([]), 2)


if __name__ == "__main__":
    unittest.main()
