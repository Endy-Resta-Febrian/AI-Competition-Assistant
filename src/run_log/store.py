"""One small JSON file per run in ``logs/run_log/runs``.

``AICA_RUN_LOG`` moves the folder; the value ``off`` switches the log off.
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNNING, DONE, FAILED, STOPPED, KILLED = "berjalan", "selesai", "gagal", "dihentikan", "terputus"
BAD = (FAILED, KILLED)
STILL_ACTIVE = 259          # Windows exit code of a process that has not ended


def _testing():
    """True under ``python -m unittest`` or pytest: errors made by tests do not belong in the real log."""
    spec = getattr(sys.modules.get("__main__"), "__spec__", None)
    return bool(spec) and spec.name.split(".")[0] in ("unittest", "pytest")


def folder():
    """The log folder, or None when the log is off."""
    value = os.environ.get("AICA_RUN_LOG", "").strip()
    if value.lower() == "off" or (not value and _testing()):
        return None
    return Path(value) if value else ROOT / "logs" / "run_log"


def _path(number):
    return folder() / "runs" / f"{number:04d}.json"


def crash_path(number):
    return _path(number).with_suffix(".crash.txt")


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    os.replace(temporary, path)


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None


def create(record):
    """Save a new run under the next free number and return that number."""
    runs = folder() / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    number = max((int(p.stem) for p in runs.glob("*.json") if p.stem.isdigit()), default=0) + 1
    while True:
        try:
            _path(number).open("x").close()     # two programs never share a number
            break
        except FileExistsError:
            number += 1
    save({**record, "id": number})
    return number


def save(record):
    write_json(_path(record["id"]), record)


def drop(number):
    _path(number).unlink(missing_ok=True)


def get(number):
    record = read_json(_path(number))
    if not isinstance(record, dict):
        raise ValueError(f"Tidak ada percobaan nomor {number}")
    return record


def alive(pid):
    if os.name != "nt":
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except OSError:
            return True
        return True
    # os.kill would END the process on Windows, so ask the system instead.
    import ctypes
    from ctypes import wintypes
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel.GetExitCodeProcess.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    handle = kernel.OpenProcess(0x1000, False, pid)     # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return ctypes.get_last_error() == 5             # access denied: it exists
    code = wintypes.DWORD()
    kernel.GetExitCodeProcess(handle, ctypes.byref(code))
    kernel.CloseHandle(handle)
    return code.value == STILL_ACTIVE


def load():
    """All runs, oldest first. A run whose program is gone is marked as cut off."""
    records = []
    for path in sorted((folder() / "runs").glob("*.json")):
        record = read_json(path)
        if not isinstance(record, dict) or "id" not in record:
            continue
        if record["status"] == RUNNING and not alive(record["pid"]):
            crash = crash_path(record["id"])
            trace = crash.read_text(encoding="utf-8", errors="replace").strip() if crash.is_file() else ""
            record.update(status=KILLED, error=(
                "Program mati tanpa pesan error: terminal ditutup, laptop mati atau tidur, atau RAM habis."
                + (f"\n{trace[-3000:]}" if trace else "")))
            save(record)
            crash.unlink(missing_ok=True)
        records.append(record)
    return records
