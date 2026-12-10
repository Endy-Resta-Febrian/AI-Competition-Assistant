"""Hardware fit check for discovered models (Stage 10, Phase 10.5).

Compares a rough memory estimate per model with the local hardware and
returns FIT / TIGHT / NO_FIT / UNKNOWN with the numbers and reasons.

Hardware profile
----------------
``detect_hardware`` reads this machine only: logical CPU cores
(``os.cpu_count``), RAM (Windows ``GlobalMemoryStatusEx`` or Linux
``/proc/meminfo``), NVIDIA GPUs (``nvidia-smi`` if it is on PATH, a
local command with a timeout), and free disk space. Nothing is imported
from ML frameworks and nothing is sent anywhere. ``hardware_from_mapping``
builds a declared profile (for example "16 GB RAM, RTX 3060 12 GB");
``merge_hardware`` lets declared values override detected ones.

Estimates (transparent rules of thumb, confidence low)
------------------------------------------------------
P = parameter count (safetensors metadata or header; else weight bytes /
bytes per parameter of the assumed dtype). W = P x bytes per parameter of
the run dtype (default fp32 = 4; fp16 / bf16 = 2).

* inference:      W x 1.2 + 0.5 GB runtime overhead
* finetune_head:  W x 1.2 + activations W x 0.5 + 0.5 GB (frozen backbone,
                  small trainable head)
* finetune_full:  P x 16 bytes (fp32 weights, gradients, two AdamW
                  states) + activations W x 1.0 + 0.5 GB

Activations depend on batch size, input size, and sequence length, which
are not modelled; the factors assume a small batch. Device choice: GPU
when the largest GPU has enough memory, otherwise CPU RAM (with a speed
warning). RAM must also hold the weights while loading (W + 2 GB). Disk
needs the download size + 10 %.

Verdict with a safety margin m (default 15 %): FIT if required <=
available x (1 - m), TIGHT if required <= available, else NO_FIT;
UNKNOWN when the model size or the needed hardware value is unknown.
"""

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

from src.model_discovery.model_card import (
    BYTES_PER_PARAMETER,
    WEIGHT_FORMAT_PREFERENCE,
    ModelCardError,
    ModelCardRecord,
    utc_now_iso,
)

PHASE_10_5 = "10.5"
MODES = ("inference", "finetune_head", "finetune_full")
FIT = "FIT"
TIGHT = "TIGHT"
NO_FIT = "NO_FIT"
UNKNOWN = "UNKNOWN"
VERDICTS = (FIT, TIGHT, NO_FIT, UNKNOWN)
RUN_DTYPES = {"fp32": 4, "fp16": 2, "bf16": 2, "int8": 1}
GB = 1e9
RUNTIME_OVERHEAD_GB = 0.5
LOAD_RAM_EXTRA_GB = 2.0
DISK_EXTRA = 1.1
FULL_FINETUNE_BYTES_PER_PARAM = 16
CPU_SLOW_INFERENCE_PARAMS = 300_000_000
CPU_SLOW_FINETUNE_PARAMS = 50_000_000
DEFAULT_MARGIN = 0.15
DISCLAIMER = (
    "Rough rule-of-thumb estimate (confidence low). Batch size, input size, "
    "sequence length, and framework details are not modelled; measure before "
    "relying on a TIGHT result. Hardware data stays on this machine."
)


class HardwareError(ValueError):
    """Invalid hardware values or fit options."""


@dataclass(frozen=True)
class GpuInfo:
    name: str
    memory_gb: float


@dataclass(frozen=True)
class HardwareProfile:
    cpu_logical_cores: int | None = None
    ram_gb: float | None = None
    gpus: tuple = ()
    disk_free_gb: float | None = None
    source: str = "declared"
    notes: tuple = ()

    @property
    def best_gpu_gb(self):
        return max((g.memory_gb for g in self.gpus), default=None)

    def to_dict(self):
        data = asdict(self)
        data["gpus"] = [asdict(g) for g in self.gpus]
        data["notes"] = list(self.notes)
        data["best_gpu_gb"] = self.best_gpu_gb
        return data


def _positive(value, name, integer=False):
    if value is None:
        return None
    if isinstance(value, bool):
        raise HardwareError(f"{name} must be a positive number")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise HardwareError(f"{name} must be a positive number") from error
    if not number > 0 or number == float("inf"):
        raise HardwareError(f"{name} must be a positive number")
    if integer:
        if int(number) != number:
            raise HardwareError(f"{name} must be a whole number")
        return int(number)
    return round(number, 3)


def hardware_from_mapping(data):
    """Declared hardware: ram_gb, cpu_cores, disk_free_gb, gpu_vram_gb or gpus=[{name, memory_gb}]."""
    if not isinstance(data, dict):
        raise HardwareError("hardware must be a JSON object")
    allowed = {"ram_gb", "cpu_cores", "cpu_logical_cores", "disk_free_gb", "gpu_vram_gb",
               "gpu_vram_mb", "gpu_name", "gpus", "notes"}
    unknown = sorted(set(data) - allowed)
    if unknown:
        raise HardwareError(f"unknown hardware fields: {unknown}")
    gpus = []
    for index, item in enumerate(data.get("gpus") or []):
        if not isinstance(item, dict):
            raise HardwareError(f"gpus[{index}] must be an object with name and memory_gb")
        gpus.append(GpuInfo(str(item.get("name") or f"GPU {index}"),
                            _positive(item.get("memory_gb"), f"gpus[{index}].memory_gb")))
    vram = _positive(data.get("gpu_vram_gb"), "gpu_vram_gb")
    if vram is None and data.get("gpu_vram_mb") is not None:
        vram = round(_positive(data["gpu_vram_mb"], "gpu_vram_mb") / 1024, 3)
    if vram is not None:
        gpus.append(GpuInfo(str(data.get("gpu_name") or "declared GPU"), vram))
    notes = data.get("notes")
    return HardwareProfile(
        cpu_logical_cores=_positive(data.get("cpu_cores", data.get("cpu_logical_cores")), "cpu_cores", True),
        ram_gb=_positive(data.get("ram_gb"), "ram_gb"),
        gpus=tuple(gpus),
        disk_free_gb=_positive(data.get("disk_free_gb"), "disk_free_gb"),
        source="declared",
        notes=(str(notes),) if notes else (),
    )


def _ram_windows():
    import ctypes

    class MemoryStatus(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

    status = MemoryStatus()
    status.dwLength = ctypes.sizeof(MemoryStatus)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return None
    return status.ullTotalPhys / GB


def _ram_linux(meminfo_path="/proc/meminfo"):
    with open(meminfo_path, encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("MemTotal:"):
                return int(line.split()[1]) * 1024 / GB
    return None


def detect_ram_gb(system=None, meminfo_path="/proc/meminfo"):
    system = system or platform.system()
    try:
        if system == "Windows":
            value = _ram_windows()
        elif system == "Linux":
            value = _ram_linux(meminfo_path)
        else:
            value = None
    except (OSError, ValueError, AttributeError):
        value = None
    return round(value, 3) if value else None


def parse_nvidia_smi(output):
    """Parse 'name, memory MiB' lines from nvidia-smi --format=csv,noheader,nounits."""
    gpus = []
    for line in (output or "").splitlines():
        if "," not in line:
            continue
        name, memory = line.rsplit(",", 1)
        try:
            memory_mib = float(memory.strip())
        except ValueError:
            continue
        if memory_mib > 0:
            gpus.append(GpuInfo(name.strip() or "NVIDIA GPU", round(memory_mib * 1024 * 1024 / GB, 3)))
    return tuple(gpus)


def detect_nvidia_gpus(runner=None, timeout=10):
    """Local ``nvidia-smi`` query; returns (gpus, note)."""
    executable = shutil.which("nvidia-smi")
    if runner is None and executable is None:
        return (), "nvidia-smi not found: no NVIDIA GPU detected (declare the GPU if there is one)"
    command = [executable or "nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"]
    try:
        if runner is not None:
            output = runner(command)
        else:
            completed = subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=False)
            if completed.returncode != 0:
                return (), f"nvidia-smi failed (exit {completed.returncode})"
            output = completed.stdout
    except (OSError, subprocess.SubprocessError) as error:
        return (), f"nvidia-smi could not run: {error}"
    gpus = parse_nvidia_smi(output)
    return gpus, ("" if gpus else "nvidia-smi returned no GPU")


def detect_hardware(disk_path=".", system=None, gpu_runner=None, meminfo_path="/proc/meminfo"):
    """Detect this machine's hardware. Local only; nothing is sent."""
    notes = []
    gpus, note = detect_nvidia_gpus(gpu_runner)
    if note:
        notes.append(note)
    notes.append("only NVIDIA GPUs are detected; declare other GPUs")
    ram = detect_ram_gb(system, meminfo_path)
    if ram is None:
        notes.append("RAM could not be detected; declare ram_gb")
    try:
        disk = round(shutil.disk_usage(disk_path).free / GB, 3)
    except OSError:
        disk = None
        notes.append("free disk space could not be read")
    return HardwareProfile(cpu_logical_cores=os.cpu_count(), ram_gb=ram, gpus=gpus,
                           disk_free_gb=disk, source="detected", notes=tuple(notes))


def merge_hardware(detected, declared):
    """Declared values override detected ones (field by field)."""
    if detected is None:
        return declared
    if declared is None:
        return detected
    return HardwareProfile(
        cpu_logical_cores=declared.cpu_logical_cores or detected.cpu_logical_cores,
        ram_gb=declared.ram_gb or detected.ram_gb,
        gpus=declared.gpus or detected.gpus,
        disk_free_gb=declared.disk_free_gb or detected.disk_free_gb,
        source="detected+declared",
        notes=detected.notes + declared.notes + ("declared values override detected ones",),
    )


# ---------------------------------------------------------------------------
# Estimates
# ---------------------------------------------------------------------------

def _download_bytes(record):
    by_format = {}
    for item in record.files:
        if item.weight_format and item.size_bytes:
            by_format[item.weight_format] = by_format.get(item.weight_format, 0) + item.size_bytes
    for kind in WEIGHT_FORMAT_PREFERENCE:
        if kind in by_format:
            return by_format[kind], kind
    if record.hardware.weight_bytes:
        return record.hardware.weight_bytes, "estimate"
    return None, None


def parameter_count(record, assumed_dtype="fp32"):
    """Return (count, source). Falls back to weight bytes / bytes per parameter."""
    hardware = record.hardware
    if hardware.parameter_count:
        return hardware.parameter_count, hardware.parameter_source
    if hardware.weight_bytes:
        per = BYTES_PER_PARAMETER.get((hardware.dtype or "").upper()) or RUN_DTYPES[assumed_dtype]
        return int(hardware.weight_bytes / per), f"weight bytes / {per} bytes per parameter (dtype assumed)"
    return None, "unknown"


@dataclass(frozen=True)
class Requirement:
    parameters: int | None
    parameter_source: str
    accelerator_gb: float | None
    ram_gb: float | None
    disk_gb: float | None
    formula: str


def estimate_requirement(record, mode="inference", dtype="fp32"):
    if mode not in MODES:
        raise HardwareError(f"mode must be one of {MODES}")
    if dtype not in RUN_DTYPES:
        raise HardwareError(f"dtype must be one of {tuple(RUN_DTYPES)}")
    params, source = parameter_count(record)
    download, _ = _download_bytes(record)
    disk = round(download * DISK_EXTRA / GB, 3) if download else None
    if params is None:
        return Requirement(None, source, None, None, disk, "model size unknown")
    weights = params * RUN_DTYPES[dtype] / GB
    if mode == "inference":
        memory = weights * 1.2 + RUNTIME_OVERHEAD_GB
        formula = f"W x 1.2 + {RUNTIME_OVERHEAD_GB} GB (W = {weights:.3f} GB at {dtype})"
    elif mode == "finetune_head":
        memory = weights * 1.2 + weights * 0.5 + RUNTIME_OVERHEAD_GB
        formula = f"W x 1.2 + activations W x 0.5 + {RUNTIME_OVERHEAD_GB} GB (W = {weights:.3f} GB at {dtype})"
    else:
        memory = params * FULL_FINETUNE_BYTES_PER_PARAM / GB + weights * 1.0 + RUNTIME_OVERHEAD_GB
        formula = (f"P x {FULL_FINETUNE_BYTES_PER_PARAM} bytes (weights, gradients, AdamW states) + "
                   f"activations W x 1.0 + {RUNTIME_OVERHEAD_GB} GB (P = {params:,}, W = {weights:.3f} GB)")
    ram_for_loading = weights + LOAD_RAM_EXTRA_GB
    return Requirement(params, source, round(memory, 3), round(ram_for_loading, 3), disk, formula)


def _verdict(required, available, margin):
    if required is None or available is None:
        return UNKNOWN
    if required <= available * (1 - margin):
        return FIT
    if required <= available:
        return TIGHT
    return NO_FIT


WORST = {FIT: 0, TIGHT: 1, UNKNOWN: 2, NO_FIT: 3}


@dataclass
class FitResult:
    repo_id: str
    mode: str
    dtype: str
    verdict: str
    device: str | None
    required: dict
    available: dict
    margin: float
    reasons: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    formula: str = ""
    confidence: str = "low"

    def to_dict(self):
        return asdict(self)


def assess_fit(record, hardware, mode="inference", dtype="fp32", margin=DEFAULT_MARGIN):
    """Fit verdict for one record on one hardware profile."""
    if not isinstance(record, ModelCardRecord):
        raise ModelCardError("record must be a ModelCardRecord")
    if not isinstance(hardware, HardwareProfile):
        raise HardwareError("hardware must be a HardwareProfile")
    if isinstance(margin, bool) or not isinstance(margin, (int, float)) or not 0 <= margin < 1:
        raise HardwareError("margin must be from 0 to below 1")
    need = estimate_requirement(record, mode, dtype)
    reasons, warnings = [], []
    if need.parameters is not None and "assumed" in need.parameter_source:
        warnings.append("parameter count derived from file size with an assumed dtype")
    required = {"accelerator_gb": need.accelerator_gb, "ram_for_loading_gb": need.ram_gb, "disk_gb": need.disk_gb,
                "parameters": need.parameters}
    available = {"best_gpu_gb": hardware.best_gpu_gb, "ram_gb": hardware.ram_gb,
                 "disk_free_gb": hardware.disk_free_gb}
    if need.accelerator_gb is None:
        return FitResult(record.repo_id, mode, dtype, UNKNOWN, None, required, available, margin,
                         ["model size unknown (no parameter count or weight sizes); use 'info' to get file sizes"],
                         warnings, need.formula)

    device = None
    gpu = _verdict(need.accelerator_gb, hardware.best_gpu_gb, margin) if hardware.gpus else None
    if gpu in (FIT, TIGHT):
        device = "gpu"
        memory_verdict = gpu
        reasons.append(f"needs about {need.accelerator_gb:g} GB; largest GPU has {hardware.best_gpu_gb:g} GB ({gpu})")
        ram_verdict = _verdict(need.ram_gb, hardware.ram_gb, margin)
        if ram_verdict == UNKNOWN:
            warnings.append("RAM unknown: loading the weights needs about %g GB RAM" % need.ram_gb)
        elif ram_verdict != FIT:
            reasons.append(f"loading needs about {need.ram_gb:g} GB RAM; {hardware.ram_gb:g} GB available ({ram_verdict})")
        memory_verdict = max(memory_verdict, ram_verdict if ram_verdict != UNKNOWN else FIT, key=WORST.get)
    else:
        if gpu == NO_FIT:
            reasons.append(f"needs about {need.accelerator_gb:g} GB; largest GPU has only {hardware.best_gpu_gb:g} GB")
        elif not hardware.gpus:
            reasons.append("no GPU in the hardware profile")
        cpu_need = max(need.accelerator_gb, need.ram_gb)
        memory_verdict = _verdict(cpu_need, hardware.ram_gb, margin)
        if memory_verdict == UNKNOWN:
            reasons.append("RAM unknown: cannot check a CPU run")
        else:
            reasons.append(f"CPU run needs about {cpu_need:g} GB RAM; {hardware.ram_gb:g} GB available ({memory_verdict})")
        if memory_verdict in (FIT, TIGHT):
            device = "cpu"
            slow_limit = CPU_SLOW_INFERENCE_PARAMS if mode == "inference" else CPU_SLOW_FINETUNE_PARAMS
            if need.parameters > slow_limit:
                warnings.append(f"CPU only: {need.parameters / 1e6:.0f}M parameters will be slow for {mode}")
    verdict = memory_verdict
    disk_verdict = _verdict(need.disk_gb, hardware.disk_free_gb, 0.0)
    if disk_verdict == NO_FIT:
        verdict = NO_FIT
        reasons.append(f"download needs about {need.disk_gb:g} GB; {hardware.disk_free_gb:g} GB free on disk")
    elif disk_verdict == UNKNOWN:
        warnings.append("disk space not checked (download size or free space unknown)")
    if record.weights_available_locally:
        reasons.append("weights already on this machine (no download needed)")
    if mode != "inference":
        warnings.append("activations depend on batch size and input size; reduce the batch if memory is tight")
    return FitResult(record.repo_id, mode, dtype, verdict, device, required, available, margin,
                     reasons, warnings, need.formula)


def assess_fits(records, hardware, modes=MODES, dtype="fp32", margin=DEFAULT_MARGIN):
    return [assess_fit(r, hardware, m, dtype, margin) for r in records for m in modes]


def build_fit_report(results, hardware):
    summary = {}
    for result in results:
        summary.setdefault(result.mode, {v: 0 for v in VERDICTS})[result.verdict] += 1
    return {"phase": PHASE_10_5, "created_at": utc_now_iso(), "disclaimer": DISCLAIMER,
            "hardware": hardware.to_dict(), "summary": summary, "results": [r.to_dict() for r in results]}


# ---------------------------------------------------------------------------
# CLI: python -m src.model_discovery hardware detect|fit
# ---------------------------------------------------------------------------

def build_parser():
    from src.model_discovery.hub_client import DEFAULT_CACHE_DIR

    parser = argparse.ArgumentParser(
        prog="python -m src.model_discovery hardware",
        description="Phase 10.5 hardware fit check. Hardware data stays on this machine.")
    sub = parser.add_subparsers(dest="command", required=True)

    def hardware_args(p):
        p.add_argument("--hardware-json", help="declared hardware JSON (ram_gb, cpu_cores, gpu_vram_gb, disk_free_gb, gpus)")
        p.add_argument("--ram-gb", type=float)
        p.add_argument("--gpu-vram-gb", type=float)
        p.add_argument("--gpu-name")
        p.add_argument("--cpu-cores", type=int)
        p.add_argument("--disk-free-gb", type=float)
        p.add_argument("--no-detect", action="store_true", help="use only declared values")
        p.add_argument("--output", help="write JSON to this NEW file instead of stdout")

    hardware_args(sub.add_parser("detect", help="show the hardware profile"))
    fit = sub.add_parser("fit", help="check models against the hardware")
    fit.add_argument("repo_ids", nargs="*")
    fit.add_argument("--report", help="JSON from search / info / discover")
    fit.add_argument("--mode", action="append", choices=MODES, help="repeatable; default: all modes")
    fit.add_argument("--dtype", default="fp32", choices=tuple(RUN_DTYPES))
    fit.add_argument("--margin", type=float, default=DEFAULT_MARGIN)
    fit.add_argument("--online", action="store_true", help="fetch model info for repo ids from the Hub")
    fit.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    hardware_args(fit)
    return parser


def _hardware_from_args(args):
    declared_values = {}
    if args.hardware_json:
        declared_values.update(json.loads(Path(args.hardware_json).read_text(encoding="utf-8-sig")))
    for key, value in (("ram_gb", args.ram_gb), ("gpu_vram_gb", args.gpu_vram_gb), ("gpu_name", args.gpu_name),
                       ("cpu_cores", args.cpu_cores), ("disk_free_gb", args.disk_free_gb)):
        if value is not None:
            declared_values[key] = value
    declared = hardware_from_mapping(declared_values) if declared_values else None
    if args.no_detect:
        if declared is None:
            raise HardwareError("--no-detect needs declared values")
        return declared
    return merge_hardware(detect_hardware(), declared)


def main(argv=None, transport=None):
    args = build_parser().parse_args(argv)
    from src.model_discovery.hub_client import (
        DiscoveryConfig,
        DiscoveryError,
        HubDiscoveryClient,
        _write_output,
    )
    from src.model_discovery.license_review import records_from_report

    try:
        hardware = _hardware_from_args(args)
        if args.command == "detect":
            _write_output({"phase": PHASE_10_5, "hardware": hardware.to_dict()}, args.output)
            return 0
        if not args.repo_ids and not args.report:
            raise HardwareError("give repo ids or --report")
        records = []
        if args.report:
            records.extend(records_from_report(json.loads(Path(args.report).read_text(encoding="utf-8"))))
        if args.repo_ids:
            client = HubDiscoveryClient(DiscoveryConfig(allow_network=args.online, cache_dir=args.cache_dir),
                                        transport=transport)
            records.extend(client.get_model(r) for r in args.repo_ids)
        results = assess_fits(records, hardware, tuple(args.mode or MODES), args.dtype, args.margin)
        _write_output(build_fit_report(results, hardware), args.output)
    except (DiscoveryError, ModelCardError, HardwareError, OSError, ValueError) as error:
        print(f"Hardware fit error: {error}", file=sys.stderr)
        return 2
    return 0
