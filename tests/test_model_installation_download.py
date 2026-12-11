import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from src.model_installation import InstallationError, check_registry, install_model, load_registry, select_files
from src.model_installation.__main__ import run as cli_run
from src.model_installation.download import git_blob_sha1, safe_name
from src.model_recommendation import decide
from tests.test_model_recommendation_decision import Setup

SHA = "7" * 40
GB = 1024 ** 3
PRESENT = lambda name: object()  # noqa: E731
FREE = lambda path: 500 * GB  # noqa: E731
CONTENT = {"model.safetensors": b"weights" * 50, "config.json": b'{"a": 1}', "README.md": b"# hi\n",
           "pytorch_model.bin": b"pickle" * 10}


def blob(data):
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def sibling(name, data, lfs=False):
    return SimpleNamespace(rfilename=name, size=len(data), blob_id=blob(data),
                           lfs={"sha256": hashlib.sha256(data).hexdigest()} if lfs else None)


def make_info(content=CONTENT, sha=SHA):
    return SimpleNamespace(sha=sha, siblings=[sibling(n, d, lfs=n.endswith((".safetensors", ".bin")))
                                              for n, d in content.items()])


class FakeApi:
    def __init__(self, info=None, error=None):
        self.info, self.error, self.calls = info or make_info(), error, []

    def model_info(self, repo_id, **kwargs):
        self.calls.append((repo_id, kwargs))
        if self.error:
            raise self.error
        return self.info


class FakeDownloader:
    def __init__(self, content=CONTENT, tamper=None, extra=None, error=None):
        self.content, self.tamper, self.extra, self.error, self.calls = content, tamper or {}, extra, error, []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        target = Path(kwargs["local_dir"])
        for name in kwargs["allow_patterns"]:
            (target / name).parent.mkdir(parents=True, exist_ok=True)
            (target / name).write_bytes(self.tamper.get(name, self.content[name]))
        (target / ".cache" / "huggingface").mkdir(parents=True)
        (target / ".cache" / "huggingface" / "x.metadata").write_text("m", encoding="utf-8")
        if self.extra:
            (target / self.extra).write_bytes(b"x")


def make_decision(tmp):
    s = Setup(tmp)
    decide(s.tmp / "rec", s.tmp / "dec", repo_id="acme/efficientnet-b0")
    return s.tmp / "dec"


def run(dec, tmp, **kw):
    kw.setdefault("environ", {})
    kw.setdefault("find_spec", PRESENT)
    kw.setdefault("free_bytes", FREE)
    return install_model(dec, Path(tmp) / "models", **kw)


class DownloadTests(unittest.TestCase):
    def test_offline_plan_uses_no_network_and_writes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            dec = make_decision(tmp)
            api, dl = FakeApi(), FakeDownloader()
            with mock.patch("urllib.request.urlopen", side_effect=AssertionError("network used")):
                result = run(dec, tmp, api=api, downloader=dl)
            self.assertEqual(result["mode"], "offline_plan")
            self.assertEqual((api.calls, dl.calls), ([], []))
            self.assertFalse((Path(tmp) / "models").exists())
            with self.assertRaises(InstallationError):
                run(dec, tmp, execute=True)                                   # --execute needs --online

    def test_online_plan_lists_files_but_downloads_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            dec = make_decision(tmp)
            api, dl = FakeApi(), FakeDownloader()
            result = run(dec, tmp, online=True, api=api, downloader=dl, environ={"HF_TOKEN": "hf_SECRET9"})
            self.assertEqual(result["mode"], "online_plan")
            self.assertEqual(sorted(f["path"] for f in result["files"]),
                             ["README.md", "config.json", "model.safetensors"])      # no pickle .bin
            self.assertEqual(api.calls[0][1]["revision"], SHA)
            self.assertEqual(api.calls[0][1]["token"], "hf_SECRET9")
            self.assertNotIn("SECRET9", json.dumps(result))
            self.assertEqual(dl.calls, [])
            self.assertFalse((Path(tmp) / "models").exists())

    def test_execute_downloads_verifies_and_registers(self):
        with tempfile.TemporaryDirectory() as tmp:
            dec = make_decision(tmp)
            dl = FakeDownloader()
            result = run(dec, tmp, online=True, execute=True, api=FakeApi(), downloader=dl,
                         environ={"HF_TOKEN": "hf_SECRET9"})
            self.assertTrue(result["downloaded"])
            self.assertEqual(dl.calls[0]["revision"], SHA)
            self.assertEqual(sorted(dl.calls[0]["allow_patterns"]), ["README.md", "config.json", "model.safetensors"])
            dest = Path(tmp) / "models" / "acme--efficientnet-b0" / SHA
            self.assertEqual(sorted(p.name for p in dest.iterdir()), ["README.md", "config.json", "model.safetensors"])
            self.assertFalse(dest.with_name(SHA + ".partial").exists())
            entry = load_registry(Path(tmp) / "models")["models"][0]
            self.assertEqual((entry["source"], entry["format"]), ("hub", "safetensors"))
            self.assertEqual(check_registry(Path(tmp) / "models"), {entry["key"]: []})
            self.assertNotIn("SECRET9", (Path(tmp) / "models" / "registry.json").read_text("utf-8"))
            with self.assertRaises(InstallationError):                          # second run
                run(dec, tmp, online=True, execute=True, api=FakeApi(), downloader=dl)

    def test_failed_verification_leaves_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            dec = make_decision(tmp)
            for dl in (FakeDownloader(tamper={"model.safetensors": b"w" * 350}),      # same size, other bytes
                       FakeDownloader(tamper={"config.json": b'{"a": 2}'}),            # git blob id differs
                       FakeDownloader(tamper={"README.md": b"short"}),                 # size differs
                       FakeDownloader(extra="surprise.bin"),
                       FakeDownloader(error=RuntimeError("boom hf_SECRET9"))):
                with self.assertRaises(InstallationError) as raised:
                    run(dec, tmp, online=True, execute=True, api=FakeApi(), downloader=dl,
                        environ={"HF_TOKEN": "hf_SECRET9"})
                self.assertNotIn("SECRET9", str(raised.exception))
                models = Path(tmp) / "models"
                self.assertFalse((models / "registry.json").exists())
                self.assertEqual([p for p in models.rglob("*") if p.is_file()], [])
                self.assertFalse(any(p.name.endswith(".partial") for p in models.rglob("*")))

    def test_refusals(self):
        with tempfile.TemporaryDirectory() as tmp:
            dec = make_decision(tmp)
            dl = FakeDownloader()
            bad = [dict(api=FakeApi(make_info(sha="8" * 40))),
                   dict(api=FakeApi(error=OSError("no route"))),
                   dict(api=FakeApi(), max_gb=0.0000001),
                   dict(api=FakeApi(), free_bytes=lambda p: 100),
                   dict(api=FakeApi(), environ={"HF_HUB_OFFLINE": "1"}),
                   dict(api=FakeApi(make_info({"a/../../evil.safetensors": b"x"})))]
            for kw in bad:
                with self.assertRaises(InstallationError, msg=kw):
                    run(dec, tmp, online=True, execute=True, downloader=dl, **kw)
            self.assertEqual(dl.calls, [])
            models = Path(tmp) / "models"
            (models / "acme--efficientnet-b0").mkdir(parents=True)
            (models / "acme--efficientnet-b0" / (SHA + ".partial")).mkdir()
            with self.assertRaises(InstallationError) as raised:
                run(dec, tmp, online=True, execute=True, api=FakeApi(), downloader=dl)
            self.assertIn("leftover", str(raised.exception))

    def test_pickle_only_needs_permission(self):
        content = {"pytorch_model.bin": b"pickle" * 10, "config.json": b"{}"}
        with tempfile.TemporaryDirectory() as tmp:
            dec = make_decision(tmp)
            with self.assertRaises(InstallationError):
                run(dec, tmp, online=True, api=FakeApi(make_info(content)))
            result = run(dec, tmp, online=True, execute=True, allow_pickle=True, api=FakeApi(make_info(content)),
                         downloader=FakeDownloader(content))
            self.assertEqual(result["format"], "pickle")
            self.assertTrue(any("pickle" in w for w in result["warnings"]))

    def test_helpers(self):
        for name in ("a.json", "sub/model.safetensors"):
            self.assertTrue(safe_name(name))
        for name in ("", "../x", "a/../b", "/abs", "a\\b", "c:x", "a//b", None):
            self.assertFalse(safe_name(name))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "f"
            path.write_bytes(b"hello\n")
            self.assertEqual(git_blob_sha1(path), "ce013625030ba8dba906f756967f9e9ca394464a")
        with self.assertRaises(InstallationError):
            select_files([sibling("readme.md", b"x")], ["*.safetensors"], ["*.bin"])

    def test_cli_default_is_offline(self):
        with tempfile.TemporaryDirectory() as tmp:
            dec = make_decision(tmp)
            out = io.StringIO()
            with redirect_stdout(out), mock.patch("src.model_installation.download.default_api",
                                                  side_effect=AssertionError("network used")), \
                    mock.patch("src.model_installation.preflight.importlib.util.find_spec", side_effect=PRESENT), \
                    mock.patch("src.model_installation.preflight._free_bytes", return_value=500 * GB):
                self.assertEqual(cli_run(["download", "--decision", str(dec), "--models-dir",
                                          str(Path(tmp) / "m")]), 0)
            self.assertIn("offline_plan", out.getvalue())
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                self.assertEqual(cli_run(["download", "--decision", str(dec), "--execute"]), 2)
                self.assertEqual(cli_run(["download", "--decision", str(Path(tmp) / "nope")]), 2)


if __name__ == "__main__":
    unittest.main()
