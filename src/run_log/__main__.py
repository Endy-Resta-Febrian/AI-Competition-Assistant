"""Command line: python -m src.run_log {check,list,show,score,note,report}"""
import argparse
import json
import sys

from src.run_log import check, report, store, table


def _check(a):
    rows = check.check(a.data)
    bad, warned = (sum(r["status"] == s for r in rows) for s in (check.FAIL, check.WARN))
    print(f"\n{bad} gagal, {warned} perlu dilihat. " + ("Perbaiki yang GAGAL dulu." if bad else "Siap dipakai."))
    print(f"Laporan: {report.write()}")
    return 2 if bad else 0


def _list(a):
    records = store.load()
    print(table.text(records))
    print(f"\nTabel lengkap: {table.write(records)}")


def _show(a):
    print(json.dumps(store.get(a.number), indent=2, ensure_ascii=False))


def _score(a):
    record = store.get(a.number)
    board = record.setdefault("leaderboard", {})
    if a.public is None and a.private is None:
        raise ValueError("Tulis skor publik, --private SKOR, atau keduanya")
    board.update({k: v for k, v in (("public", a.public), ("private", a.private)) if v is not None})
    store.save(record)
    print(f"Skor leaderboard percobaan {a.number} tersimpan. Tabel: {table.write()}")


def _note(a):
    record = store.get(a.number)
    record.setdefault("notes", []).append(" ".join(a.text))
    store.save(record)
    print(f"Catatan percobaan {a.number} tersimpan. Tabel: {table.write()}")


def _report(a):
    print(f"File untuk dikirim: {report.write()}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m src.run_log", description=__doc__)
    steps = p.add_subparsers(dest="step", required=True)
    c = steps.add_parser("check", help="periksa GPU, paket, RAM, disk dan folder data")
    c.add_argument("--data", nargs="+", default=[], metavar="FOLDER", help="folder data yang akan dipakai")
    c.set_defaults(call=_check)
    steps.add_parser("list", help="daftar percobaan, dan tulis ulang tabel Excel").set_defaults(call=_list)
    steps.add_parser("report", help="tulis ulang file laporan error").set_defaults(call=_report)
    for name, call, text in (("show", _show, "semua catatan satu percobaan"),
                             ("score", _score, "simpan skor leaderboard"), ("note", _note, "tambah catatan")):
        s = steps.add_parser(name, help=text)
        s.add_argument("number", type=int, help="nomor percobaan dari list")
        s.set_defaults(call=call)
        if name == "score":
            s.add_argument("public", type=float, nargs="?")
            s.add_argument("--private", type=float)
        if name == "note":
            s.add_argument("text", nargs="+")
    a = p.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")        # a file name the Windows console cannot show
    if store.folder() is None:
        print("Catatan dimatikan oleh AICA_RUN_LOG=off", file=sys.stderr)
        return 2
    try:
        return a.call(a) or 0
    except (ValueError, OSError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
