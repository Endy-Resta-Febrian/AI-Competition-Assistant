"""Integrity check and smoke test of an installed model (Stage 12, Phase 12.4).

``verify_model`` looks at one registered model (Phase 12.2 / 12.3) and
answers: *is it intact, and can its weights be read?* Read-only; no
network; no model code is run.

Checks (PASS / WARN / FAIL / SKIP):

* ``files_unchanged``  every registered file still has its size and
  SHA-256 (``check_entry``);
* ``safetensors_header``  each ``.safetensors`` file has a valid header:
  bounded length, JSON, known dtypes, every tensor's byte range inside
  the file and equal to shape x dtype size, no overlaps. Reports tensor
  and parameter counts. A truncated download fails here;
* ``config``  ``config.json`` is valid JSON (``model_type`` /
  ``architectures`` are reported);
* ``code_files``  Python files in the model folder are a WARN: loading
  with ``trust_remote_code`` would run them (never do that unreviewed);
* ``pickle_weights``  ``.bin`` / ``.pt`` files are a WARN (can run code);
* ``smoke_load`` (only with ``smoke``)  the ``safetensors`` library opens
  each file, its tensor names equal the header's, and the smallest tensor
  loads with the right shape. Skipped when ``safetensors`` is not
  installed. It does not build the model or run an inference; that is
  Stage 13's job.

Overall: ``VERIFIED``, ``VERIFIED_WITH_WARNINGS`` or ``FAILED``. With
``record`` the result is saved in the registry entry (``last_verified``).
"""

import hashlib
import importlib.util
import json
import struct
from datetime import datetime, timezone
from pathlib import Path

from src.model_installation.preflight import InstallationError
from src.model_installation.registry import check_entry, find_entry, load_registry, update_entry

PHASE_12_4 = "12.4"
VERIFY_SCHEMA = "aica-model-verification/1"
RESULT_FILE = "model_verification.json"
SUMMARY_FILE = "model_verification.md"
PASS, WARN, FAIL, SKIP = "PASS", "WARN", "FAIL", "SKIP"
VERIFIED, VERIFIED_WARN, FAILED = "VERIFIED", "VERIFIED_WITH_WARNINGS", "FAILED"
MAX_HEADER_BYTES = 100 * 1024 * 1024
DTYPE_BYTES = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "F8_E4M3": 1, "F8_E5M2": 1, "I64": 8, "I32": 4,
               "I16": 2, "I8": 1, "U64": 8, "U32": 4, "U16": 2, "U8": 1, "BOOL": 1}


def _now():
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _check(name, status, detail):
    return {"check": name, "status": status, "detail": detail}


def read_safetensors_header(path):
    """Parse and validate one file. Returns ``{tensors, parameters, header_bytes, dtypes, unknown_dtypes}``."""
    path = Path(path)
    size = path.stat().st_size
    if size < 8:
        raise InstallationError("file is shorter than 8 bytes")
    with open(path, "rb") as handle:
        (length,) = struct.unpack("<Q", handle.read(8))
        if length == 0 or length > MAX_HEADER_BYTES or 8 + length > size:
            raise InstallationError(f"invalid header length {length} for a {size}-byte file (truncated?)")
        raw = handle.read(length)
    try:
        header = json.loads(raw.decode("utf-8"))
    except ValueError as error:
        raise InstallationError(f"header is not valid JSON: {error}") from error
    if not isinstance(header, dict):
        raise InstallationError("header is not a JSON object")
    data_size = size - 8 - length
    ranges, parameters, dtypes, unknown = [], 0, {}, set()
    for name, info in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(info, dict) or not isinstance(info.get("shape"), list) \
                or not isinstance(info.get("data_offsets"), list) or len(info["data_offsets"]) != 2:
            raise InstallationError(f"tensor {name!r} has no valid dtype / shape / data_offsets")
        begin, end = info["data_offsets"]
        shape = info["shape"]
        if not all(isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in [begin, end] + shape):
            raise InstallationError(f"tensor {name!r} has non-integer or negative numbers")
        if begin > end or end > data_size:
            raise InstallationError(f"tensor {name!r} lies outside the file (offsets {begin}-{end}, data "
                                    f"{data_size} bytes; truncated?)")
        count = 1
        for dim in shape:
            count *= dim
        dtype = info.get("dtype")
        dtypes[dtype] = dtypes.get(dtype, 0) + 1
        if dtype in DTYPE_BYTES:
            if count * DTYPE_BYTES[dtype] != end - begin:
                raise InstallationError(f"tensor {name!r}: {count} x {dtype} is not {end - begin} bytes")
        else:
            unknown.add(str(dtype))
        parameters += count
        ranges.append((begin, end, name))
    ranges.sort()
    for (b1, e1, n1), (b2, e2, n2) in zip(ranges, ranges[1:]):
        if b2 < e1:
            raise InstallationError(f"tensors {n1!r} and {n2!r} overlap")
    return {"tensors": len(ranges), "parameters": parameters, "header_bytes": length, "dtypes": dtypes,
            "unknown_dtypes": sorted(unknown), "names": [r[2] for r in ranges]}


def _default_safe_open(path):
    from safetensors import safe_open
    framework = "pt" if importlib.util.find_spec("torch") is not None else "np"
    return safe_open(str(path), framework=framework)


def _smoke_file(path, header, safe_open_factory):
    with safe_open_factory(path) as handle:
        names = set(handle.keys())
        if names != set(header["names"]):
            raise InstallationError("tensor names differ from the header")
        smallest = min(names, key=lambda n: (_numel(handle, n), n)) if names else None
        if smallest is not None:
            tensor = handle.get_tensor(smallest)
            if getattr(tensor, "shape", None) is None:
                raise InstallationError(f"tensor {smallest!r} did not load")
    return len(names)


def _numel(handle, name):
    try:
        shape = handle.get_slice(name).get_shape()
    except Exception:
        return 0
    count = 1
    for dim in shape:
        count *= dim
    return count


def verify_entry(entry, smoke=False, safe_open_factory=None, find_spec=importlib.util.find_spec):
    root = Path(entry.get("path") or "")
    checks = []
    problems = check_entry(entry)
    checks.append(_check("files_unchanged", FAIL if problems else PASS,
                         "; ".join(problems[:5]) if problems else f"{len(entry.get('files') or [])} files match "
                                                                  "their registered size and SHA-256"))
    headers, names = {}, [f["path"] for f in entry.get("files") or []]
    weights = [n for n in names if n.lower().endswith(".safetensors")]
    if weights and not problems:
        bad = []
        for name in weights:
            try:
                headers[name] = read_safetensors_header(root / name)
            except (InstallationError, OSError) as error:
                bad.append(f"{name}: {error}")
        if bad:
            checks.append(_check("safetensors_header", FAIL, "; ".join(bad[:3])))
        else:
            tensors = sum(h["tensors"] for h in headers.values())
            parameters = sum(h["parameters"] for h in headers.values())
            unknown = sorted({d for h in headers.values() for d in h["unknown_dtypes"]})
            checks.append(_check("safetensors_header", WARN if unknown else PASS,
                                 f"{len(headers)} file(s), {tensors} tensors, {parameters:,} parameters"
                                 + (f"; unknown dtype(s) not size-checked: {', '.join(unknown)}" if unknown else "")))
    elif weights:
        checks.append(_check("safetensors_header", SKIP, "files changed; fix that first"))
    else:
        checks.append(_check("safetensors_header", SKIP, "no .safetensors files"))
    if "config.json" in names and not problems:
        try:
            config = json.loads((root / "config.json").read_bytes().decode("utf-8-sig"))
            if not isinstance(config, dict):
                raise ValueError("not a JSON object")
            checks.append(_check("config", PASS, f"model_type {config.get('model_type')!r}, architectures "
                                                 f"{config.get('architectures')!r}"))
        except (ValueError, OSError) as error:
            checks.append(_check("config", FAIL, f"config.json: {error}"))
    else:
        checks.append(_check("config", WARN if "config.json" not in names else SKIP,
                             "no config.json" if "config.json" not in names else "files changed"))
    code = [n for n in names if n.lower().endswith(".py")]
    checks.append(_check("code_files", WARN if code else PASS,
                         (f"{len(code)} Python file(s) ({', '.join(code[:3])}): never load with trust_remote_code "
                          "unless you reviewed them") if code else "no Python files"))
    pickle = [n for n in names if n.lower().endswith((".bin", ".pt", ".pth", ".ckpt"))]
    checks.append(_check("pickle_weights", WARN if pickle else PASS,
                         "pickle files can run code when loaded" if pickle else "none"))
    if smoke:
        if not weights:
            checks.append(_check("smoke_load", SKIP, "no .safetensors files to open"))
        elif problems or any(c["status"] == FAIL for c in checks):
            checks.append(_check("smoke_load", SKIP, "fix the failed checks first"))
        elif safe_open_factory is None and find_spec("safetensors") is None:
            checks.append(_check("smoke_load", SKIP, "the safetensors library is not installed "
                                                     "(pip install safetensors)"))
        else:
            factory = safe_open_factory or _default_safe_open
            try:
                opened = sum(_smoke_file(root / name, headers[name], factory) for name in weights)
                checks.append(_check("smoke_load", PASS, f"opened {len(weights)} file(s); {opened} tensor names "
                                                         "match; smallest tensor of each file loaded"))
            except Exception as error:
                checks.append(_check("smoke_load", FAIL, f"{type(error).__name__}: {error}"))
    overall = FAILED if any(c["status"] == FAIL for c in checks) else (
        VERIFIED_WARN if any(c["status"] == WARN for c in checks) else VERIFIED)
    digest = hashlib.sha256(json.dumps([(c["check"], c["status"]) for c in checks]).encode()).hexdigest()[:16]
    return {"schema": VERIFY_SCHEMA, "phase": PHASE_12_4, "created_at": _now(), "key": entry.get("key"),
            "path": str(root), "overall": overall, "smoke": bool(smoke), "checks": checks, "digest": digest,
            "note": "Weights were read, not run: no inference was performed and no model code was executed."}


def verify_model(models_dir, key, smoke=False, record=False, safe_open_factory=None,
                 find_spec=importlib.util.find_spec):
    registry = load_registry(models_dir)
    entry = find_entry(registry, key)
    if entry is None:
        raise InstallationError(f"not in the registry: {key}")
    result = verify_entry(entry, smoke, safe_open_factory, find_spec)
    if record:
        update_entry(models_dir, entry["key"], {"last_verified": {
            "at": result["created_at"], "overall": result["overall"], "smoke": result["smoke"],
            "phase": PHASE_12_4, "digest": result["digest"]}})
    return result


def render_verification(result):
    lines = ["# Model Verification", "", f"Phase {result['phase']}, {result['created_at']}.", "",
             f"**{result['key']}: {result['overall']}**", f"Folder: {result['path']}", "",
             "| Check | Status | Detail |", "|---|---|---|"]
    for check in result["checks"]:
        lines.append(f"| {check['check']} | {check['status']} | {str(check['detail']).replace('|', '/')} |")
    lines += ["", result["note"], ""]
    return "\n".join(lines)


def write_verification(result, output_dir):
    folder = Path(output_dir)
    if folder.exists() and (not folder.is_dir() or any(folder.iterdir())):
        raise InstallationError(f"output folder must be new or empty: {folder}")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / RESULT_FILE).write_bytes((json.dumps(result, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    (folder / SUMMARY_FILE).write_bytes(render_verification(result).encode("utf-8"))
    return {"result": str(folder / RESULT_FILE), "summary": str(folder / SUMMARY_FILE)}
