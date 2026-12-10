import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from src.model_discovery import (
    GpuInfo,
    HardwareError,
    HardwareProfile,
    ModelCardError,
    assess_fit,
    assess_fits,
    build_fit_report,
    detect_hardware,
    estimate_requirement,
    hardware_from_mapping,
    merge_hardware,
    normalize_hub_model,
)
from src.model_discovery import hardware_fit
from src.model_discovery.__main__ import run as cli_run


def model(params=None, size=None, repo_id="acme/model", dtype="F32"):
    data = {"id": repo_id, "sha": "1" * 40}
    if params is not None:
        data["safetensors"] = {"parameters": {dtype: params}}
    if size is not None:
        data["siblings"] = [{"rfilename": "model.safetensors", "size": size}]
    return normalize_hub_model(data)


GPU_12 = HardwareProfile(cpu_logical_cores=8, ram_gb=32.0, gpus=(GpuInfo("RTX", 12.0),), disk_free_gb=100.0)
CPU_16 = HardwareProfile(cpu_logical_cores=8, ram_gb=16.0, disk_free_gb=100.0)


class HardwareProfileTests(unittest.TestCase):
    def test_declared_mapping(self):
        hw = hardware_from_mapping({"ram_gb": 16, "cpu_cores": 8, "gpu_vram_mb": 6144, "gpu_name": "RTX 3060",
                                    "disk_free_gb": 50})
        self.assertEqual(hw.best_gpu_gb, 6.0)
        self.assertEqual(hw.gpus[0].name, "RTX 3060")
        self.assertEqual(hw.source, "declared")
        hw = hardware_from_mapping({"gpus": [{"name": "A", "memory_gb": 8}, {"name": "B", "memory_gb": 24}]})
        self.assertEqual(hw.best_gpu_gb, 24.0)
        for bad in ({"ram_gb": -1}, {"ram_gb": "lots"}, {"cpu_cores": 2.5}, {"vram": 8}, {"gpus": ["x"]},
                    {"ram_gb": True}):
            with self.subTest(bad=bad), self.assertRaises(HardwareError):
                hardware_from_mapping(bad)
        with self.assertRaises(HardwareError):
            hardware_from_mapping([1])

    def test_detect_with_mocks(self):
        with tempfile.TemporaryDirectory() as tmp:
            meminfo = Path(tmp) / "meminfo"
            meminfo.write_text("MemTotal:       16000000 kB\nMemFree: 1 kB\n", encoding="utf-8")
            hw = detect_hardware(tmp, system="Linux", meminfo_path=str(meminfo),
                                 gpu_runner=lambda cmd: "NVIDIA GeForce RTX 3060, 12288\nbad line\n")
        self.assertAlmostEqual(hw.ram_gb, 16.384, places=3)
        self.assertEqual(hw.gpus[0].name, "NVIDIA GeForce RTX 3060")
        self.assertAlmostEqual(hw.best_gpu_gb, 12.885, places=3)
        self.assertEqual(hw.source, "detected")
        self.assertIsNotNone(hw.disk_free_gb)

    def test_detect_without_gpu_and_unknown_os(self):
        with mock.patch.object(hardware_fit.shutil, "which", return_value=None):
            hw = detect_hardware(".", system="Plan9")
        self.assertEqual(hw.gpus, ())
        self.assertIsNone(hw.ram_gb)
        self.assertTrue(any("nvidia-smi not found" in n for n in hw.notes))
        self.assertTrue(any("declare ram_gb" in n for n in hw.notes))

    def test_gpu_runner_failure(self):
        def broken(cmd):
            raise OSError("boom")
        gpus, note = hardware_fit.detect_nvidia_gpus(broken)
        self.assertEqual(gpus, ())
        self.assertIn("could not run", note)

    def test_merge(self):
        detected = HardwareProfile(cpu_logical_cores=4, ram_gb=8.0, disk_free_gb=10.0, source="detected")
        merged = merge_hardware(detected, hardware_from_mapping({"ram_gb": 32, "gpu_vram_gb": 8}))
        self.assertEqual((merged.ram_gb, merged.cpu_logical_cores, merged.best_gpu_gb), (32.0, 4, 8.0))
        self.assertEqual(merged.source, "detected+declared")
        self.assertIs(merge_hardware(None, detected), detected)
        self.assertIs(merge_hardware(detected, None), detected)


class EstimateTests(unittest.TestCase):
    def test_formulas(self):
        record = model(params=100_000_000)  # W = 0.4 GB at fp32
        inference = estimate_requirement(record, "inference")
        self.assertAlmostEqual(inference.accelerator_gb, 0.4 * 1.2 + 0.5, places=3)
        head = estimate_requirement(record, "finetune_head")
        self.assertAlmostEqual(head.accelerator_gb, 0.4 * 1.7 + 0.5, places=3)
        full = estimate_requirement(record, "finetune_full")
        self.assertAlmostEqual(full.accelerator_gb, 1.6 + 0.4 + 0.5, places=3)
        self.assertAlmostEqual(inference.ram_gb, 2.4, places=3)
        half = estimate_requirement(record, "inference", "fp16")
        self.assertAlmostEqual(half.accelerator_gb, 0.2 * 1.2 + 0.5, places=3)
        self.assertIn("W x 1.2", inference.formula)

    def test_size_from_files_and_unknown(self):
        record = model(size=400_000_000)
        need = estimate_requirement(record)
        self.assertEqual(need.parameters, 100_000_000)
        self.assertIn("assumed", need.parameter_source)
        self.assertAlmostEqual(need.disk_gb, 0.44, places=3)
        unknown = estimate_requirement(model())
        self.assertIsNone(unknown.accelerator_gb)
        with self.assertRaises(HardwareError):
            estimate_requirement(model(), "pretraining")
        with self.assertRaises(HardwareError):
            estimate_requirement(model(), "inference", "fp8")


class FitTests(unittest.TestCase):
    def test_gpu_fit_and_tight_and_cpu_fallback(self):
        small = assess_fit(model(params=100_000_000), GPU_12)
        self.assertEqual((small.verdict, small.device), ("FIT", "gpu"))
        # finetune_full of 600M params: 9.6 + 2.4 + 0.5 = 12.5 GB > 12 GB GPU -> CPU RAM 32 GB
        big = assess_fit(model(params=600_000_000), GPU_12, "finetune_full")
        self.assertEqual(big.device, "cpu")
        self.assertEqual(big.verdict, "FIT")
        self.assertTrue(any("largest GPU has only" in r for r in big.reasons))
        self.assertTrue(any("will be slow" in w for w in big.warnings))
        # 10.6 GB on 12 GB with 15 % margin -> TIGHT
        tight = assess_fit(model(params=2_500_000_000, dtype="F16"), GPU_12, "inference", "fp16")
        self.assertAlmostEqual(tight.required["accelerator_gb"], 6.5, places=3)
        tight2 = assess_fit(model(params=4_200_000_000), GPU_12, "inference", "fp16")
        self.assertEqual((tight2.verdict, tight2.device), ("TIGHT", "gpu"))

    def test_no_fit_and_unknown(self):
        huge = assess_fit(model(params=7_000_000_000), CPU_16, "inference")
        self.assertEqual(huge.verdict, "NO_FIT")
        self.assertIsNone(huge.device)
        self.assertTrue(any("no GPU" in r for r in huge.reasons))
        unknown = assess_fit(model(), GPU_12)
        self.assertEqual(unknown.verdict, "UNKNOWN")
        no_ram = assess_fit(model(params=10_000_000), HardwareProfile())
        self.assertEqual(no_ram.verdict, "UNKNOWN")

    def test_ram_and_disk_checks(self):
        low_ram = HardwareProfile(ram_gb=3.0, gpus=(GpuInfo("g", 24.0),), disk_free_gb=100.0)
        result = assess_fit(model(params=1_000_000_000), low_ram)  # W = 4 GB, loading needs 6 GB RAM
        self.assertEqual(result.verdict, "NO_FIT")
        self.assertTrue(any("loading needs" in r for r in result.reasons))
        no_disk = HardwareProfile(ram_gb=64.0, gpus=(GpuInfo("g", 24.0),), disk_free_gb=0.1)
        result = assess_fit(model(params=100_000_000, size=400_000_000), no_disk)
        self.assertEqual(result.verdict, "NO_FIT")
        self.assertTrue(any("free on disk" in r for r in result.reasons))
        local = assess_fit(model(params=100_000_000).with_local_weights("D:/models/x"), GPU_12)
        self.assertTrue(any("already on this machine" in r for r in local.reasons))

    def test_margin_and_validation(self):
        record = model(params=2_000_000_000)  # inference fp32: 9.6 + 0.5 = 10.1 GB on 12 GB
        self.assertEqual(assess_fit(record, GPU_12, margin=0.0).verdict, "FIT")
        self.assertEqual(assess_fit(record, GPU_12, margin=0.2).verdict, "TIGHT")
        for margin in (-0.1, 1.0, True):
            with self.subTest(margin=margin), self.assertRaises(HardwareError):
                assess_fit(record, GPU_12, margin=margin)
        with self.assertRaises(ModelCardError):
            assess_fit({"id": "x"}, GPU_12)
        with self.assertRaises(HardwareError):
            assess_fit(record, {"ram_gb": 8})

    def test_report(self):
        results = assess_fits([model(params=10_000_000), model()], CPU_16)
        self.assertEqual(len(results), 6)
        report = build_fit_report(results, CPU_16)
        self.assertEqual(report["phase"], "10.5")
        self.assertEqual(report["summary"]["inference"]["FIT"], 1)
        self.assertEqual(report["summary"]["inference"]["UNKNOWN"], 1)
        self.assertIn("stays on this machine", report["disclaimer"])
        json.dumps(report)


class HardwareCliTests(unittest.TestCase):
    def run_cli(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = cli_run(argv)
        return code, out.getvalue(), err.getvalue()

    def test_detect_declared_only(self):
        code, out, _ = self.run_cli(["hardware", "detect", "--no-detect", "--ram-gb", "16", "--gpu-vram-gb", "8"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["hardware"]["best_gpu_gb"], 8.0)
        code, _, err = self.run_cli(["hardware", "detect", "--no-detect"])
        self.assertEqual(code, 2)
        self.assertIn("needs declared values", err)

    def test_fit_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = Path(tmp) / "discover.json"
            report.write_text(json.dumps({"ranked": [{"record": model(params=50_000_000).to_dict()}]}),
                              encoding="utf-8")
            hw = Path(tmp) / "hw.json"
            hw.write_text(json.dumps({"ram_gb": 16, "gpu_vram_gb": 6, "disk_free_gb": 40}), encoding="utf-8")
            code, out, _ = self.run_cli(["hardware", "fit", "--report", str(report), "--hardware-json", str(hw),
                                         "--no-detect", "--mode", "inference", "--mode", "finetune_full"])
            self.assertEqual(code, 0)
            data = json.loads(out)
            self.assertEqual([r["mode"] for r in data["results"]], ["inference", "finetune_full"])
            self.assertTrue(all(r["verdict"] == "FIT" for r in data["results"]))
            code, _, err = self.run_cli(["hardware", "fit", "--no-detect", "--ram-gb", "8"])
            self.assertEqual(code, 2)
            self.assertIn("give repo ids", err)


if __name__ == "__main__":
    unittest.main()
