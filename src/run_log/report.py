"""``laporan_error.txt``: the machine, the last check and the last errors in one file to send."""
import os
import platform
from datetime import datetime

from src.run_log import store
from src.run_log.errors import scrub

SHOWN = 10


def text(records, check):
    git = store.ROOT / ".git"
    from src.experiment_management.environment import git_state
    state = git_state(store.ROOT) if git.exists() else None
    lines = ["LAPORAN ERROR - AI Competition Assistant",
             f"Dibuat   : {datetime.now():%Y-%m-%d %H:%M}",
             f"Komputer : {platform.system()} {platform.release()} ({platform.version()}), "
             f"Python {platform.python_version()}, {os.cpu_count()} thread",
             f"Versi    : {(state['commit'][:10] + (' + perubahan lokal' if state['dirty'] else '')) if state else '-'}",
             "",
             "Isi data, kata sandi, dan nama pengguna disembunyikan dengan tanda <...>. Perintah ditulis apa adanya,",
             "termasuk nama folder data yang kamu ketik. Baca sekali sebelum mengirim.",
             "", "=" * 78, "PEMERIKSAAN KOMPUTER DAN DATA", "=" * 78]
    if check:
        lines.append(f"Diperiksa {check['at']}")
        lines += [f"[{r['status']:<5}] {r['name']}: {r['detail']}" for r in check["rows"]]
    else:
        lines.append("Belum pernah. Jalankan: python -m src.run_log check --data FOLDER_DATA")
    bad = [r for r in records if r["status"] in store.BAD]
    lines += ["", "=" * 78, f"ERROR TERAKHIR ({min(len(bad), SHOWN)} dari {len(bad)}, terbaru di atas)", "=" * 78]
    for r in reversed(bad[-SHOWN:]):
        minutes = f", {r['seconds'] / 60:.1f} menit" if "seconds" in r else ""
        vram = f", puncak VRAM {r['vram_gb']} GB" if r.get("vram_gb") else ""
        lines += ["", f"--- Percobaan {r['id']}: {r['status']}, {r['started'].replace('T', ' ')}{minutes}{vram}",
                  f"Perintah : {r['command']} {' '.join(r['arguments'])}", r.get("error") or "-"]
    if not bad:
        lines.append("Tidak ada.")
    return scrub("\n".join(lines)) + "\n"


def write(records=None):
    path = store.folder() / "laporan_error.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    body = text(store.load() if records is None else records, store.read_json(store.folder() / "check.json"))
    path.write_text(body, encoding="utf-8-sig")         # older Notepad needs the mark at the start
    return path
