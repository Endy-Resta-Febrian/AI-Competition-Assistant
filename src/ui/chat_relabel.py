"""Phase 18.17: turn an audit csv into a reviewed, NEW label file. Images and the original labels are never touched.

``/relabel make AUDIT.csv [--accept-min-confidence 0.95] [--output review.csv]``
    reads the csv of ``/classify --audit`` and writes a NEW review csv with every image, its original label, the model's
    suggestion (only where it differs) and an empty ``decision`` column. You open it in Excel, and write ``terima`` (accept the
    suggestion) or ``tolak`` (keep the original) in ``decision`` for the rows you checked by eye. With --accept-min-confidence the
    differing rows at or above that confidence are pre-filled with ``terima``; measure the model on a sample before using it.
``/relabel apply REVIEW.csv [--output labels_final.csv]``
    reads your edited review csv and writes ANOTHER new csv ``image,label,original_label,changed``. A row changes only when
    ``decision`` is ``terima``; blank and ``tolak`` keep the original label.

Both write a new file inside an allowed folder, refuse an existing file, and only after a confirmation card.
"""

import csv
import os

from src.ui import chat_classify
from src.ui.state import UiError

REVIEW_COLUMNS = ["image", "original_label", "suggested_label", "confidence", "reason", "decision", "final_label"]
FINAL_COLUMNS = ["image", "label", "original_label", "changed"]
ACCEPT = ("terima", "tolak", "")
MAX_ROWS = 300000


def _read(path, columns, what):
    with open(path, encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
        if header != columns:
            raise UiError(f"that csv is not {what} (its columns differ from what /relabel expects)")
        rows = [r for r in reader if r]
    if len(rows) > MAX_ROWS:
        raise UiError(f"more than {MAX_ROWS} rows")
    if any(len(r) != len(columns) for r in rows):
        raise UiError("a row of the csv has the wrong number of columns")
    return rows


def _output(files, raw, source, suffix):
    default = os.path.join(os.path.dirname(source), os.path.splitext(os.path.basename(source))[0] + suffix)
    out = files.resolve(raw or default, must_exist=False)
    if not out.lower().endswith(".csv"):
        raise UiError("--output must end with .csv")
    if not os.path.isdir(os.path.dirname(out)):
        raise UiError("the folder of --output does not exist")
    if os.path.exists(out):
        raise UiError("the output file already exists and is not overwritten; choose another --output")
    return out


def parse(args):
    if not args or args[0] not in ("make", "apply"):
        raise UiError("Pakai: /relabel make HASIL_AUDIT.csv [--accept-min-confidence 0.95] [--output review.csv]  atau  /relabel apply REVIEW.csv [--output final.csv]")
    sub, pos, opts, i = args[0], [], {"output": None, "threshold": None}, 1
    while i < len(args):
        if args[i] == "--output" and i + 1 < len(args):
            opts["output"] = args[i + 1]
            i += 2
        elif args[i] == "--accept-min-confidence" and i + 1 < len(args):
            try:
                opts["threshold"] = float(args[i + 1])
            except ValueError:
                raise UiError("--accept-min-confidence must be a number between 0 and 1")
            if not 0 <= opts["threshold"] <= 1:
                raise UiError("--accept-min-confidence must be between 0 and 1")
            i += 2
        elif args[i].startswith("--"):
            raise UiError(f"opsi tidak dikenal: {args[i]}")
        else:
            pos.append(args[i])
            i += 1
    if len(pos) != 1:
        raise UiError("give exactly one csv file")
    if sub == "apply" and opts["threshold"] is not None:
        raise UiError("--accept-min-confidence belongs to 'make'")
    return sub, pos[0], opts


def _pairs(items):
    out = {}
    for original, new in items:
        key = f"{original} -> {new}"
        out[key] = out.get(key, 0) + 1
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def plan(files, args):
    sub, raw, opts = parse(args)
    source = files.resolve(raw)
    if not os.path.isfile(source) or not source.lower().endswith(".csv"):
        raise UiError("that is not a .csv file")
    if sub == "make":
        rows = _read(source, chat_classify.AUDIT_COLUMNS, "an audit csv made by /classify --audit")
        out_rows, differing, accepted = [], [], []
        for image, original, label, conf, reason, status, match in rows:
            if match == "berbeda" and label:
                try:
                    ok = opts["threshold"] is not None and float(conf) >= opts["threshold"]
                except ValueError:
                    ok = False
                decision = "terima" if ok else ""
                final = label if ok else original
                out_rows.append([image, original, label, conf, reason, decision, final])
                differing.append((original, label))
                if ok:
                    accepted.append((original, label))
            else:
                out_rows.append([image, original, "", conf, reason, "", original])
        return {"sub": sub, "source": source, "rows": out_rows, "columns": REVIEW_COLUMNS, "total": len(rows), "differing": differing,
                "accepted": accepted, "threshold": opts["threshold"], "output": _output(files, opts["output"], source, "_review.csv")}
    rows = _read(source, REVIEW_COLUMNS, "a review csv made by /relabel make")
    out_rows, changed, rejected, pending = [], [], 0, 0
    for image, original, suggested, conf, reason, decision, final in rows:
        decision = decision.strip().lower()
        if decision not in ACCEPT:
            raise UiError(f"decision must be terima, tolak or empty (row {image}: '{decision}')")
        if decision == "terima" and not suggested:
            raise UiError(f"row {image} is marked terima but has no suggested_label")
        if decision == "terima":
            changed.append((original, suggested))
        elif suggested and decision == "tolak":
            rejected += 1
        elif suggested:
            pending += 1
        out_rows.append([image, suggested if decision == "terima" else original, original, "ya" if decision == "terima" else "tidak"])
    return {"sub": sub, "source": source, "rows": out_rows, "columns": FINAL_COLUMNS, "total": len(rows), "changed": changed,
            "rejected": rejected, "pending": pending, "output": _output(files, opts["output"], source, "_final.csv")}


def card_text(p):
    lines = [("Buat file review dari hasil audit?" if p["sub"] == "make" else "Buat file label akhir dari review Anda?"), "",
             f"  Sumber : {p['source']}", f"  Output : {p['output']} (file baru; sumber dan gambar tidak diubah)", f"  Baris  : {p['total']}"]
    if p["sub"] == "make":
        lines.append(f"  Berbeda dari label asli: {len(p['differing'])}")
        for k, v in list(_pairs(p["differing"]).items())[:6]:
            lines.append(f"      {k}: {v}")
        if p["threshold"] is None:
            lines.append("  Tidak ada yang diterima otomatis; Anda mengisi kolom decision (terima/tolak) sendiri.")
        else:
            lines.append(f"  Diterima otomatis (keyakinan >= {p['threshold']}): {len(p['accepted'])}. Ukur dulu akurasi model pada sampel sebelum memakai ambang.")
    else:
        lines.append(f"  Label yang berubah: {len(p['changed'])}")
        for k, v in list(_pairs(p["changed"]).items())[:6]:
            lines.append(f"      {k}: {v}")
        lines.append(f"  Ditolak: {p['rejected']}   Belum diputuskan (label asli dipakai): {p['pending']}")
    return "\n".join(lines)


def execute(p):
    """Write the new csv ('x' mode: never overwrites). Returns a status dict for the page."""
    try:
        with open(p["output"], "x", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(p["columns"])
            writer.writerows(p["rows"])
    except OSError as error:
        raise UiError(f"cannot write the csv ({type(error).__name__})")
    if p["sub"] == "make":
        text = (f"File review dibuat: {p['output']}\nBuka di Excel, saring kolom suggested_label yang tidak kosong, lihat gambarnya, lalu isi decision "
                f"dengan terima atau tolak.\nLanjutkan dengan: /relabel apply \"{p['output']}\"")
    else:
        text = (f"Label akhir dibuat: {p['output']}\nBerubah: {len(p['changed'])} dari {p['total']} baris; ditolak {p['rejected']}; belum diputuskan {p['pending']}.\n"
                "File label asli dan gambar tidak diubah.")
    return {"id": "relabel", "command": "/relabel " + p["sub"], "state": "done", "exit_code": 0, "seconds": None, "elapsed": 0.0, "text": text}
