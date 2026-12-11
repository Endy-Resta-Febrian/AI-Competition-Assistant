import io
import json
import struct
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from src.model_installation import InstallationError, read_safetensors_header, register_local, verify_model
from src.model_installation.__main__ import run as cli_run
from src.model_installation.registry import load_registry
from src.model_installation.verify import write_verification
from tests.test_model_installation_registry import make_local_decision


def safetensors(tensors, extra_header=None, truncate=0):
    """tensors: {name: (dtype, shape, bytes)} -> file bytes."""
    header, data, offset = {}, b"", 0
    for name, (dtype, shape, raw) in tensors.items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + len(raw)]}
        data += raw
        offset += len(raw)
    header.update(extra_header or {})
    blob = json.dumps(header).encode("utf-8")
    out = struct.pack("<Q", len(blob)) + blob + data
    return out[:len(out) - truncate] if truncate else out


GOOD = safetensors({"a.weight": ("F32", [2, 3], b"\0" * 24), "b.bias": ("F16", [4], b"\0" * 8)},
                   {"__metadata__": {"format": "pt"}})
CONFIG = b'{"model_type": "convnext", "architectures": ["ConvNextModel"]}'
PRESENT = lambda name: object()  # noqa: E731


class FakeHandle:
    def __init__(self, names, fail=False):
        self.names, self.fail = names, fail

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def keys(self):
        return list(self.names)

    def get_slice(self, name):
        return mock.Mock(get_shape=lambda: [1])

    def get_tensor(self, name):
        if self.fail:
            raise RuntimeError("cannot read")
        return mock.Mock(shape=[1])


def registered(tmp, files):
    dec, weights = make_local_decision(tmp, files)
    models = Path(tmp) / "models"
    register_local(dec, models, allow_pickle=True, environ={})
    return models, weights, load_registry(models)["models"][0]["key"]


def statuses(result):
    return {c["check"]: c["status"] for c in result["checks"]}


class VerifyTests(unittest.TestCase):
    def test_header_parser(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.safetensors"
            path.write_bytes(GOOD)
            header = read_safetensors_header(path)
            self.assertEqual((header["tensors"], header["parameters"]), (2, 10))
            self.assertEqual(header["dtypes"], {"F32": 1, "F16": 1})
            bad = {
                "truncated": safetensors({"a": ("F32", [2, 3], b"\0" * 24)}, truncate=5),
                "short": b"abc",
                "huge header": struct.pack("<Q", 10 ** 12) + b"{}",
                "not json": struct.pack("<Q", 4) + b"nope" + b"",
                "wrong size": safetensors({"a": ("F32", [2, 3], b"\0" * 20)}),
                "negative": safetensors({"a": ("F32", [-1], b"")}),
                "overlap": safetensors({"a": ("U8", [4], b"\0" * 4)}, {"b": {"dtype": "U8", "shape": [4],
                                                                              "data_offsets": [2, 6]}}),
                "no info": safetensors({}, {"a": {"dtype": "F32"}}),
            }
            for name, data in bad.items():
                path.write_bytes(data)
                with self.assertRaises(InstallationError, msg=name):
                    read_safetensors_header(path)
            path.write_bytes(safetensors({"a": ("F4_X", [2], b"\0" * 3)}))
            self.assertEqual(read_safetensors_header(path)["unknown_dtypes"], ["F4_X"])

    def test_verified_model_and_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            models, weights, key = registered(tmp, {"model.safetensors": GOOD, "config.json": CONFIG})
            with mock.patch("urllib.request.urlopen", side_effect=AssertionError("network used")):
                result = verify_model(models, key)
            self.assertEqual(result["overall"], "VERIFIED", result["checks"])
            self.assertEqual(statuses(result)["safetensors_header"], "PASS")
            self.assertNotIn("last_verified", load_registry(models)["models"][0])
            verify_model(models, key, record=True)
            self.assertEqual(load_registry(models)["models"][0]["last_verified"]["overall"], "VERIFIED")
            self.assertEqual(statuses(verify_model(models, key, smoke=True, find_spec=lambda n: None))["smoke_load"],
                             "SKIP")
            ok = verify_model(models, key, smoke=True, safe_open_factory=lambda p: FakeHandle(["a.weight", "b.bias"]))
            self.assertEqual(statuses(ok)["smoke_load"], "PASS")
            wrong = verify_model(models, key, smoke=True, safe_open_factory=lambda p: FakeHandle(["a.weight"]))
            self.assertEqual((wrong["overall"], statuses(wrong)["smoke_load"]), ("FAILED", "FAIL"))
            broken = verify_model(models, key, smoke=True,
                                  safe_open_factory=lambda p: FakeHandle(["a.weight", "b.bias"], fail=True))
            self.assertEqual(statuses(broken)["smoke_load"], "FAIL")
            with self.assertRaises(InstallationError):
                verify_model(models, "nope")

    def test_changed_and_truncated_files_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            models, weights, key = registered(tmp, {"model.safetensors": GOOD, "config.json": CONFIG})
            (weights / "config.json").write_bytes(b"{}  ")
            result = verify_model(models, key, smoke=True, safe_open_factory=lambda p: FakeHandle([]))
            self.assertEqual(result["overall"], "FAILED")
            self.assertEqual(statuses(result)["files_unchanged"], "FAIL")
            self.assertEqual(statuses(result)["smoke_load"], "SKIP")
        with tempfile.TemporaryDirectory() as tmp:        # registered already truncated: hashes match, header fails
            truncated = safetensors({"a": ("F32", [2, 3], b"\0" * 24)}, truncate=7)
            models, _, key = registered(tmp, {"model.safetensors": truncated})
            result = verify_model(models, key)
            self.assertEqual(statuses(result)["safetensors_header"], "FAIL")
            self.assertEqual(result["overall"], "FAILED")

    def test_warnings(self):
        with tempfile.TemporaryDirectory() as tmp:
            models, _, key = registered(tmp, {"model.safetensors": GOOD, "modeling_x.py": b"print(1)\n",
                                              "pytorch_model.bin": b"x", "config.json": b"[1]"})
            result = verify_model(models, key)
            self.assertEqual(statuses(result)["code_files"], "WARN")
            self.assertEqual(statuses(result)["pickle_weights"], "WARN")
            self.assertEqual(statuses(result)["config"], "FAIL")           # not an object
        with tempfile.TemporaryDirectory() as tmp:
            models, _, key = registered(tmp, {"model.safetensors": GOOD})
            result = verify_model(models, key)
            self.assertEqual((result["overall"], statuses(result)["config"]), ("VERIFIED_WITH_WARNINGS", "WARN"))

    def test_cli_and_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            models, weights, key = registered(tmp, {"model.safetensors": GOOD, "config.json": CONFIG})
            out = Path(tmp) / "out"
            buffer = io.StringIO()
            with redirect_stdout(buffer):
                self.assertEqual(cli_run(["verify", "--models-dir", str(models), "--model", key, "--record",
                                          "--output-dir", str(out)]), 0)
            self.assertIn("VERIFIED", buffer.getvalue())
            raw = (out / "model_verification.json").read_bytes()
            self.assertNotIn(b"\r", raw)
            with self.assertRaises(InstallationError):
                write_verification(json.loads(raw), out)
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                self.assertEqual(cli_run(["verify", "--models-dir", str(models), "--output-dir", str(Path(tmp) / "o2"),
                                          "--json"]), 0)                    # one model registered: allowed
                self.assertEqual(cli_run(["verify", "--models-dir", str(models), "--model", "nope"]), 2)
                (weights / "config.json").write_bytes(b"{}")
                self.assertEqual(cli_run(["verify", "--models-dir", str(models)]), 2)
                self.assertEqual(cli_run(["verify", "--models-dir", str(Path(tmp) / "empty")]), 0)


if __name__ == "__main__":
    unittest.main()
