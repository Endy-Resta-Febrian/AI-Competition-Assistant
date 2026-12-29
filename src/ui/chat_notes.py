"""Phase 18.32: extra notes for a context file, kept in a SEPARATE file next to it.

``/catatan "teks" [--ke NOMOR_ATAU_NAMA]`` (or a plain sentence such as: tambahkan teks ini ke konteks lomba-gambar "...")
appends the text to ``<context name>.catatan.md`` after a confirmation card. The context file itself is never changed. Whoever reads the
context (the agent and /classify) gets the notes FIRST, then the file, so a long context file cannot cut the notes off.
Delete the ``.catatan.md`` file by hand to remove the notes; the chat never deletes.
"""

import os
import re
import time

from src.ui.state import UiError

SUFFIX = ".catatan.md"
MAX_NOTE = 2000
MAX_TOTAL = 12000
HEAD = "[CATATAN TAMBAHAN DARI PENGGUNA - berlaku untuk konteks ini dan didahulukan]"
BODY = "[ISI FILE KONTEKS]"

_NATURAL = re.compile(r"\b(?:tambah(?:kan)?|catat(?:kan)?)\b.*?\bkonteks\s+(?P<name>[^\s\"\u201c\u201d:]+)\s*[:,-]?\s*[\"\u201c](?P<text>.+)[\"\u201d]\s*$",
                      re.I | re.S)


def parse_natural(text):
    """(name, note) from a sentence like: hei, tambahkan teks ini ke dalam konteks lomba-gambar "..."; else None."""
    match = _NATURAL.search(text or "")
    return (match.group("name"), match.group("text").strip()) if match else None


def notes_path(real):
    base = os.path.splitext(real)[0]
    return base + SUFFIX


def read_notes(real):
    path = notes_path(real)
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            return fh.read(MAX_TOTAL + 1)[:MAX_TOTAL].strip()
    except OSError:
        return ""


def combine(real, text):
    """The notes first, then the context text. Without notes the text is returned unchanged."""
    notes = read_notes(real)
    if not notes:
        return text
    return f"{HEAD}\n{notes}\n\n{BODY}\n{text}"


def clean(note):
    note = re.sub(r"[\x00-\x08\x0b-\x1f\x7f]", " ", str(note or "")).strip()
    if not note:
        raise UiError("teks catatan kosong")
    if len(note) > MAX_NOTE:
        raise UiError(f"catatan terlalu panjang (maksimal {MAX_NOTE} karakter per catatan)")
    return note


def plan(files, pins, args_note, target):
    """Pick the pinned context the note belongs to. Nothing is written."""
    note = clean(args_note)
    if not pins:
        raise UiError("Belum ada konteks tersemat. Sematkan dulu dengan /konteks FILE.")
    if target in (None, ""):
        if len(pins) != 1:
            raise UiError("Ada lebih dari satu konteks. Tambahkan --ke NOMOR atau --ke NAMA (lihat /konteks).")
        pin = pins[0]
    elif str(target).isdigit():
        if not 1 <= int(target) <= len(pins):
            raise UiError(f"nomor konteks harus 1-{len(pins)}")
        pin = pins[int(target) - 1]
    else:
        hits = [p for p in pins if str(target).lower() in os.path.basename(p["path"]).lower()]
        if len(hits) != 1:
            raise UiError(("Tidak ada konteks tersemat yang namanya memuat '" if not hits else "Lebih dari satu konteks cocok dengan '") + str(target) + "'. Pakai nomor dari /konteks.")
        pin = hits[0]
    if pin["path"].lower().endswith(".pdf"):
        raise UiError("catatan untuk PDF belum didukung; sematkan file .md atau .txt")
    target_path = files.resolve(notes_path(pin["path"]), must_exist=False)
    old = read_notes(pin["path"])
    if len(old) + len(note) > MAX_TOTAL:
        raise UiError(f"catatan untuk konteks ini sudah mendekati batas {MAX_TOTAL} karakter; rapikan file {target_path} dengan tangan")
    return {"context": pin["path"], "notes": target_path, "note": note, "existing": bool(old)}


def card_text(p):
    return "\n".join(["Tambahkan catatan ke konteks ini?", "",
                      f"  Konteks : {p['context']} (file ini tidak diubah)",
                      f"  Disimpan: {p['notes']} ({'ditambahkan ke file yang ada' if p['existing'] else 'file baru'})",
                      "  Teks    : " + p["note"][:400] + ("..." if len(p["note"]) > 400 else ""),
                      "", "Catatan dibaca lebih dulu oleh agen dan /classify. Untuk menghapusnya, hapus file catatan itu dengan tangan."])


def execute(p):
    try:
        new = not os.path.exists(p["notes"])
        with open(p["notes"], "a", encoding="utf-8", newline="\n") as fh:
            if new:
                fh.write(f"# Catatan tambahan untuk {os.path.basename(p['context'])}\n")
            fh.write(f"\n- ({time.strftime('%Y-%m-%d')}) " + p["note"].replace("\r", " ").replace("\n", "\n  ") + "\n")
    except OSError as error:
        raise UiError(f"tidak bisa menulis catatan ({type(error).__name__})")
    return {"id": "catatan", "command": "/catatan", "state": "done", "exit_code": 0, "seconds": None, "elapsed": 0.0,
            "text": f"Catatan disimpan di {p['notes']}. Konteks tersemat diperbarui; file konteks asli tidak diubah."}
