"""The table of all runs, as an Excel file and as text."""
import os
from pathlib import Path

from src.run_log import store

DATA = ("images", "videos", "train", "data", "source", "features", "manifest", "root", "test", "perintah")
MODEL = ("backbone", "model", "model_id", "transformer_model")
HEAD = ("No", "Mulai", "Menit", "Perintah", "Data", "Model", "Seed", "Metrik", "Skor validasi", "Skor lain",
        "LB publik", "LB privat", "Submission", "Baris", "Catatan", "VRAM GB", "Pilihan yang ditulis",
        "Semua setelan", "Commit")
WIDTH = (6, 17, 8, 30, 28, 22, 7, 18, 13, 34, 11, 11, 44, 9, 34, 9, 50, 60, 10)
FAILED_HEAD = ("No", "Mulai", "Menit", "Status", "Perintah", "Argumen", "Error")
FAILED_WIDTH = (6, 17, 8, 12, 30, 60, 90)


def is_experiment(record):
    return record["status"] == store.DONE


def _first(settings, names):
    value = next((settings[n] for n in names if settings.get(n)), "")
    return ", ".join(map(str, value)) if isinstance(value, list) else value


def _pairs(values):
    return ", ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in values.items())


def _command(record):
    step = next((record.get("settings", {}).get(k) for k in ("command", "step") if record.get("settings", {}).get(k)), "")
    return f"{record['command'].removeprefix('src.')} {step}".strip()


def _minutes(record):
    return round(record["seconds"] / 60, 1) if "seconds" in record else None


def row(record):
    settings, score = record.get("settings") or {}, record.get("score") or {}
    submission, board = record.get("submission") or {}, record.get("leaderboard") or {}
    git = record.get("git") or {}
    return (record["id"], record["started"].replace("T", " ")[:16], _minutes(record), _command(record),
            _first(settings, DATA), _first(settings, MODEL), settings.get("seed"), score.get("metric"),
            score.get("value"), _pairs(score.get("others") or {}), board.get("public"), board.get("private"),
            submission.get("file"), submission.get("rows"), "; ".join(record.get("notes") or []),
            record.get("vram_gb"), " ".join(record["arguments"]),
            _pairs({k: v for k, v in settings.items() if v not in (None, "", [])}),
            (git.get("commit") or "")[:8] + ("+" if git.get("dirty") else ""))


def _sheet(book, title, head, widths, rows):
    from openpyxl.styles import Alignment, Font
    from openpyxl.utils import get_column_letter
    sheet = book.create_sheet(title)
    sheet.append(head)
    for values in rows:
        sheet.append(values)
        for cell in sheet[sheet.max_row]:
            if isinstance(cell.value, str):
                cell.data_type = "s"            # text such as "=x" is not a formula
            cell.alignment = Alignment(vertical="top", wrap_text=False)
    for cell in sheet[1]:
        cell.font = Font(bold=True)
    for index, width in enumerate(widths, 1):
        sheet.column_dimensions[get_column_letter(index)].width = width
    sheet.freeze_panes = "B2"
    sheet.auto_filter.ref = sheet.dimensions
    # The file is written again after every run, so typing in it would be lost.
    sheet.protection.sheet = True
    sheet.protection.autoFilter = sheet.protection.formatColumns = False
    return sheet


def write(records=None):
    """Write ``percobaan.xlsx`` and return a text that says where it is."""
    records = store.load() if records is None else records
    path = store.folder() / "percobaan.xlsx"
    try:
        from openpyxl import Workbook
    except ImportError:
        return "tidak dibuat, paket openpyxl belum terpasang"
    book = Workbook()
    book.remove(book.active)
    good = _sheet(book, "Percobaan", HEAD, WIDTH, [row(r) for r in records if is_experiment(r)])
    for name in ("I", "K", "L"):
        for cell in good[name][1:]:
            cell.number_format = "0.0000"
    _sheet(book, "Gagal", FAILED_HEAD, FAILED_WIDTH,
           [(r["id"], r["started"].replace("T", " ")[:16], _minutes(r), r["status"], _command(r),
             " ".join(r["arguments"]), (r.get("error") or "").strip().rsplit("\n", 1)[-1])
            for r in records if r["status"] in (*store.BAD, store.STOPPED)])
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    book.save(temporary)
    try:
        os.replace(temporary, path)
    except PermissionError:                     # Excel locks a file that is open
        temporary.unlink(missing_ok=True)
        return f"{path} sedang terbuka di Excel; tutup dulu, lalu jalankan: python -m src.run_log list"
    return str(path)


def text(records):
    lines = [f"{'No':>4}  {'Mulai':<16}  {'Perintah':<30}  {'Metrik':<18}{'Skor':>8}{'LB':>8}  Submission"]
    for r in records:
        if is_experiment(r):
            score, board = r.get("score") or {}, r.get("leaderboard") or {}
            number = f"{score['value']:.4f}" if score else "-"
            public = f"{board['public']:.4f}" if "public" in board else "-"
            name = Path((r.get("submission") or {}).get("file") or "-").name
            lines.append(f"{r['id']:>4}  {r['started'].replace('T', ' ')[:16]}  {_command(r):<30.30}  "
                         f"{score.get('metric', '-'):<18.18}{number:>8}{public:>8}  {name}")
    others = [r for r in records if not is_experiment(r)]
    for r in others:
        lines.append(f"{r['id']:>4}  {r['started'].replace('T', ' ')[:16]}  {_command(r):<30.30}  {r['status'].upper()}")
    return "\n".join(lines) if records else "Belum ada percobaan yang tercatat."
