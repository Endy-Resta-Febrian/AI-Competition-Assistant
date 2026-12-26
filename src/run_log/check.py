"""Check the computer and the data folders before a long run.

A row's ``detail`` goes into the report, so it holds counts and never names
of files, columns or classes. ``shown`` is printed on the screen only.
"""
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
from datetime import datetime
from importlib import metadata
from pathlib import Path
from urllib.parse import urlsplit

from src.run_log import store

OK, WARN, FAIL = "OK", "AWAS", "GAGAL"
GB = 1024 ** 3
IMAGES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".gif"}
TABLES = {".csv", ".tsv"}
MAX_FILES, IMAGE_SAMPLE, HEAD_BYTES = 200_000, 200, 1_000_000
PATH_LIMIT = 260                    # Windows, unless long paths are switched on
TORCH_FILE = "requirements-vision-cu130.txt"
TORCH_INDEX = "https://download.pytorch.org/whl/cu130"
TORCH_PROBE = """
import json, torch
out = {"version": torch.__version__, "cuda": torch.cuda.is_available()}
if out["cuda"]:
    x = torch.ones(256, 256, device="cuda")
    out["sum"] = float((x @ x).sum().item())
    out["free"], out["total"] = torch.cuda.mem_get_info()
print("\\n" + json.dumps(out))
"""


def row(status, name, detail, shown=""):
    return {"status": status, "name": name, "detail": detail, "shown": shown}


def python_row():
    version = platform.python_version()
    if sys.version_info[:2] != (3, 12):
        return row(FAIL, "Python", f"{version}; proyek ini memakai 3.12. Pakai .venv\\Scripts\\python.exe")
    inside = sys.prefix != sys.base_prefix
    return row(OK if inside else WARN, "Python", version + ("" if inside else "; bukan dari .venv proyek"))


def _wanted(path):
    pinned = re.compile(r"^([A-Za-z0-9_.-]+)==([^\s;#]+)")
    lines = path.read_text(encoding="utf-8-sig").splitlines() if path.is_file() else []
    return [m.groups() for m in map(pinned.match, lines) if m]


def package_rows(files=("requirements.txt", TORCH_FILE), version=metadata.version):
    rows = []
    for name in files:
        missing, other = [], []
        wanted = _wanted(store.ROOT / name)
        for package, needed in wanted:
            try:
                found = version(package)
            except metadata.PackageNotFoundError:
                missing.append(package)
                continue
            if found.split("+")[0] != needed.split("+")[0]:
                other.append(f"{package} {found} (diminta {needed})")
        index = f" --index-url {TORCH_INDEX}" if name == TORCH_FILE else ""
        fix = f". Perbaiki: python -m pip install -r {name}{index}"
        if missing:
            rows.append(row(FAIL, f"Paket {name}", "belum terpasang: " + ", ".join(missing) + fix))
        if other:
            rows.append(row(WARN, f"Paket {name}", "versi lain: " + ", ".join(other) + fix))
        if not missing and not other:
            rows.append(row(OK, f"Paket {name}", f"{len(wanted)} paket sesuai"))
    return rows


def _run(command, timeout):
    return subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace",
                          timeout=timeout, cwd=store.ROOT)


def gpu_row(run=_run):
    try:
        done = run(["nvidia-smi", "--query-gpu=name,memory.total,memory.free,driver_version",
                    "--format=csv,noheader,nounits"], 20)
        name, total, free, driver = [v.strip() for v in done.stdout.strip().splitlines()[0].split(",")]
        total, free = float(total) / 1024, float(free) / 1024
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return row(WARN, "GPU", "tidak ada GPU NVIDIA yang terbaca; training memakai CPU dan jauh lebih lama")
    detail = f"{name}, {free:.1f} dari {total:.1f} GB kosong, driver {driver}"
    if free < 0.7 * total:
        return row(WARN, "GPU", detail + ". Keluarkan model LM Studio dulu: lms unload --all")
    return row(OK, "GPU", detail)


def torch_row(gpu, run=_run):
    """Import PyTorch and multiply on the GPU in another process, which may crash safely."""
    try:
        done = run([sys.executable, "-c", TORCH_PROBE], 180)
    except subprocess.TimeoutExpired:
        return row(FAIL, "PyTorch", "tidak menjawab dalam 3 menit")
    try:
        found = json.loads(done.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        reason = (done.stderr.strip().splitlines() or [f"kode {done.returncode}"])[-1]
        return row(FAIL, "PyTorch", f"tidak bisa dipakai: {reason[:300]}")
    if found["cuda"]:
        return row(OK, "PyTorch", f"{found['version']}, hitungan di GPU berhasil")
    if gpu["status"] != OK and "tidak ada GPU" in gpu["detail"]:
        return row(OK, "PyTorch", f"{found['version']}, hanya CPU")
    return row(FAIL, "PyTorch", f"{found['version']} tidak bisa memakai GPU. Pasang versi CUDA: "
                                f"python -m pip install --force-reinstall -r {TORCH_FILE} --index-url {TORCH_INDEX}")


def _free_ram():
    if os.name == "nt":
        import ctypes

        class Status(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                (n, ctypes.c_ulonglong) for n in ("total", "free", "page_total", "page_free", "virtual_total",
                                                  "virtual_free", "extended")]
        status = Status()
        status.length = ctypes.sizeof(Status)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
        return status.free / GB, status.total / GB
    values = dict(line.split(":") for line in Path("/proc/meminfo").read_text().splitlines())
    return tuple(int(values[k].split()[0]) * 1024 / GB for k in ("MemAvailable", "MemTotal"))


def memory_row(read=_free_ram):
    try:
        free, total = read()
    except (OSError, KeyError, ValueError):
        return row(WARN, "RAM", "tidak terbaca")
    detail = f"{free:.1f} dari {total:.1f} GB kosong"
    return row(OK, "RAM", detail) if free >= 4 else row(WARN, "RAM", detail + ". Tutup browser dan aplikasi lain")


def disk_row(path, name="Disk proyek"):
    free = shutil.disk_usage(path).free / GB
    detail = f"{free:.1f} GB kosong"
    return row(FAIL if free < 2 else WARN if free < 10 else OK, name, detail)


def model_server_row():
    config = store.read_json(store.ROOT / "config" / "app.json") or {}
    address = urlsplit((config.get("llm") or {}).get("base_url") or "http://localhost:1235/v1")
    try:
        socket.create_connection((address.hostname, address.port or 80), 2).close()
    except OSError:
        return row(WARN, "LM Studio", f"server di port {address.port} tidak jalan; hanya perlu untuk chat, agent dan vision")
    return row(OK, "LM Studio", f"server di port {address.port} menjawab")


def _broken_images(paths):
    from PIL import Image
    step = max(1, len(paths) // IMAGE_SAMPLE)
    sample, bad = paths[::step][:IMAGE_SAMPLE], []
    for path in sample:
        try:
            with Image.open(path) as image:
                image.verify()
        except Exception:                       # Pillow raises many kinds of errors for a broken file
            bad.append(path)
    return sample, bad


def _table_problem(path):
    """What is wrong with the start of a CSV file, or None."""
    with path.open("rb") as handle:
        head = handle.read(HEAD_BYTES)
    if head[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return "memakai UTF-16; simpan ulang sebagai CSV UTF-8"
    if len(head) == HEAD_BYTES:
        head = head[:head.rfind(b"\n") + 1] or head
    try:
        first = head.decode("utf-8-sig").split("\n", 1)[0]
    except UnicodeDecodeError:
        return "bukan UTF-8; simpan ulang sebagai CSV UTF-8"
    if first.count(";") > first.count(","):
        return "memakai pemisah titik koma; pakai --separator \";\" bila perintahnya punya pilihan itu"
    return None


def data_rows(folder, number=1, free_ram=None):
    name, folder = f"Data {number}", Path(folder)
    if not folder.exists():
        return [row(FAIL, name, "folder tidak ditemukan", str(folder))]
    files, denied = [], []
    if folder.is_file():
        files = [folder]
    else:
        for base, folders, names in os.walk(folder, onerror=denied.append):
            folders.sort()
            files += [Path(base) / n for n in sorted(names)]
            if len(files) > MAX_FILES:
                break
    if not files:
        return [row(FAIL, name, "folder kosong", str(folder))]
    images = [f for f in files if f.suffix.lower() in IMAGES]
    tables = [f for f in files if f.suffix.lower() in TABLES]
    sizes = {}
    for f in files:
        try:
            sizes[f] = f.stat().st_size
        except OSError as error:
            denied.append(error)
    more = "lebih dari " if len(files) > MAX_FILES else ""
    rows = [row(OK, name, f"{more}{len(files)} file, {sum(sizes.values()) / GB:.2f} GB: {len(images)} gambar, "
                          f"{len(tables)} CSV/TSV, {len(files) - len(images) - len(tables)} lainnya", str(folder))]

    def problem(status, detail, paths=()):
        shown = "\n".join(f"        {p}" for p in list(paths)[:5])
        rows.append(row(status, name, detail, shown))
    if denied:
        problem(FAIL, f"{len(denied)} file atau folder tidak bisa dibuka")
    empty = [f for f, size in sizes.items() if size == 0]
    if empty:
        problem(WARN, f"{len(empty)} file berukuran 0 byte", empty)
    if os.name == "nt":
        long = [f for f in files if len(str(f.resolve())) >= PATH_LIMIT]
        if long:
            problem(WARN, f"{len(long)} file punya alamat {PATH_LIMIT} huruf atau lebih; pindahkan ke folder yang pendek", long)
    if images:
        sample, bad = _broken_images(images)
        if bad:
            problem(WARN, f"{len(bad)} dari {len(sample)} gambar contoh rusak", bad)
        else:
            problem(OK, f"{len(sample)} gambar contoh bisa dibuka")
    wrong = {}
    for f in tables:
        if sizes.get(f):
            try:
                found = _table_problem(f)
            except OSError:
                found = "tidak bisa dibaca"
            if found:
                wrong.setdefault(found, []).append(f)
    for found, paths in wrong.items():
        problem(WARN, f"{len(paths)} CSV {found}", paths)
    largest = max((sizes.get(f, 0) for f in tables), default=0) / GB
    if free_ram and largest * 4 > free_ram:       # a CSV takes several times its size once it is loaded
        problem(WARN, f"CSV terbesar {largest:.1f} GB bisa tidak muat di RAM; coba dulu dengan sebagian baris")
    return rows


def check(folders=(), say=print):
    """Run every check, print it, save it for the report and return the rows."""
    rows = []

    def add(*new):
        for r in new:
            rows.append(r)
            say(f"[{r['status']:<5}] {r['name']}: {r['detail']}")
            if r["shown"]:
                say(r["shown"] if r["shown"].startswith(" ") else f"        {r['shown']}")
    add(python_row(), *package_rows())
    gpu = gpu_row()
    add(gpu)
    say("Memeriksa PyTorch, bisa sampai satu menit ...")
    add(torch_row(gpu), memory_row(), disk_row(store.ROOT), model_server_row())
    try:
        free_ram = _free_ram()[0]
    except (OSError, KeyError, ValueError):
        free_ram = None
    for number, folder in enumerate(folders, 1):
        add(*data_rows(folder, number, free_ram))
    if store.folder() is not None:
        store.write_json(store.folder() / "check.json", {
            "at": datetime.now().isoformat(sep=" ", timespec="minutes"),
            "rows": [{k: r[k] for k in ("status", "name", "detail")} for r in rows]})
    return rows
