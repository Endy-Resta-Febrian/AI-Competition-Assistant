"""Phase 18.29: copy labelled TRAIN images into one sub-folder per label. The images are only COPIED, never moved or changed.

``/sortir HASIL.csv --gambar FOLDER_GAMBAR --ke FOLDER_BARU [--min-confidence 0.9]``
    HASIL.csv is the csv of /classify or /relabel apply (columns ``image`` and ``label``). Every image goes to ``FOLDER_BARU/<label>/``.
    A row with an empty label or the status ``tidak_pasti`` goes to ``FOLDER_BARU/tidak_pasti/``; so does a row whose ``confidence``
    is below --min-confidence (0.9 or 90 both mean 90 percent; only when the csv has a confidence column). FOLDER_BARU must not exist yet.
    A folder that looks like test data (test, tes, testing, uji) is refused: the model must not label the test set.
Nothing is copied before a confirmation card; an image that is missing is skipped and counted.
"""

import csv
import os
import re
import shutil

from src.ui import chat_classify
from src.ui.state import UiError

UNSURE = "tidak_pasti"
MAX_IMAGES = 50000
IMAGE_EXT = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff")


def parse(args):
    pos, opts, i = [], {"images": None, "dest": None, "min": None}, 0
    while i < len(args):
        if args[i] in ("--gambar", "--ke") and i + 1 < len(args):
            opts["images" if args[i] == "--gambar" else "dest"] = args[i + 1]
            i += 2
        elif args[i] == "--min-confidence" and i + 1 < len(args):
            try:
                value = float(args[i + 1].replace(",", "."))
            except ValueError:
                raise UiError("--min-confidence must be a number, for example 0.9 or 90")
            value = value / 100 if value > 1 else value
            if not 0 <= value <= 1:
                raise UiError("--min-confidence must be between 0 and 1 (or 0 and 100)")
            opts["min"] = value
            i += 2
        elif args[i].startswith("--"):
            raise UiError(f"opsi tidak dikenal: {args[i]}")
        else:
            pos.append(args[i])
            i += 1
    if len(pos) != 1 or not opts["images"] or not opts["dest"]:
        raise UiError("Pakai: /sortir HASIL.csv --gambar FOLDER_GAMBAR --ke FOLDER_BARU [--min-confidence 0.9]   (HASIL.csv dari /classify atau /relabel apply)")
    return pos[0], opts


def folder_name(label):
    """A label as a safe folder name (no separators, no dots at the ends)."""
    name = re.sub(r"[^\w .-]", "_", str(label or ""), flags=re.UNICODE).strip(" .")
    return name[:80] or UNSURE


def plan(files, args):
    raw, opts = parse(args)
    source = files.resolve(raw)
    if not os.path.isfile(source) or not source.lower().endswith(".csv"):
        raise UiError("the first argument must be a .csv file")
    images = files.resolve(opts["images"])
    if not os.path.isdir(images):
        raise UiError("--gambar must be a folder")
    dest = files.resolve(opts["dest"], must_exist=False)
    for what, path in (("--gambar", images), ("--ke", dest)):
        words = chat_classify._folder_is_test(path)
        if words:
            raise UiError(f"the folder of {what} looks like TEST data ({', '.join(words)}). Sorting by model labels is only for training images; "
                          "the competition forbids labelling the test set with the model.")
    if os.path.exists(dest):
        raise UiError("--ke already exists; choose a new folder (nothing is mixed into an existing folder)")
    if not os.path.isdir(os.path.dirname(dest)):
        raise UiError("the parent folder of --ke does not exist")
    real_images = os.path.realpath(images)
    if os.path.realpath(dest) == real_images or os.path.realpath(dest).startswith(real_images + os.sep):
        raise UiError("--ke must be outside the image folder")
    with open(source, encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames or "image" not in reader.fieldnames or "label" not in reader.fieldnames:
            raise UiError("the csv needs the columns image and label (the result of /classify or /relabel apply)")
        rows = list(reader)
    if len(rows) > MAX_IMAGES:
        raise UiError(f"more than {MAX_IMAGES} rows")
    items, missing, bad, counts, seen, lowered = [], 0, 0, {}, set(), 0
    for row in rows:
        rel = (row.get("image") or "").strip().replace("\\", "/")
        full = os.path.realpath(os.path.join(images, *[p for p in rel.split("/") if p]))
        if not rel or not (full == real_images or full.startswith(real_images + os.sep)) or not full.lower().endswith(IMAGE_EXT):
            bad += 1
            continue
        if not os.path.isfile(full):
            missing += 1
            continue
        label = (row.get("label") or "").strip()
        unsure = (not label) or (row.get("status") or "").strip() == UNSURE
        if not unsure and opts["min"] is not None and "confidence" in reader.fieldnames:
            try:
                conf = float(str(row.get("confidence") or "").replace(",", "."))
            except ValueError:
                conf = -1.0
            if conf < opts["min"]:
                unsure = True
                lowered += 1
        folder = UNSURE if unsure else folder_name(label)
        target = os.path.join(dest, folder, os.path.basename(full))
        key = target.lower()
        if key in seen:
            raise UiError(f"two images would get the same name in {folder}: {os.path.basename(full)} (rename or use a csv of one folder)")
        seen.add(key)
        items.append((full, folder))
        counts[folder] = counts.get(folder, 0) + 1
    if not items:
        raise UiError("no image from the csv was found in the image folder")
    return {"source": source, "images": images, "dest": dest, "items": items, "counts": counts, "missing": missing, "bad": bad, "min": opts["min"], "lowered": lowered}


def card_text(p):
    lines = ["Salin gambar ke folder per label?", "", f"  CSV      : {p['source']}", f"  Gambar   : {p['images']}",
             f"  Tujuan   : {p['dest']} (folder baru; gambar asli tidak dipindah dan tidak diubah)", f"  Disalin  : {len(p['items'])} gambar"]
    for name, n in sorted(p["counts"].items(), key=lambda kv: (kv[0] == UNSURE, -kv[1], kv[0])):
        lines.append(f"      {name}: {n}")
    if p.get("min") is not None:
        lines.append(f"  Ambang   : keyakinan di bawah {p['min']:g} masuk tidak_pasti ({p['lowered']} gambar)")
    if p["missing"] or p["bad"]:
        lines.append(f"  Dilewati : {p['missing']} tidak ditemukan, {p['bad']} baris tidak valid")
    return "\n".join(lines)


def execute(p):
    """Create the new folder and copy. Existing files are never overwritten."""
    try:
        os.makedirs(p["dest"])
        done = 0
        for full, folder in p["items"]:
            os.makedirs(os.path.join(p["dest"], folder), exist_ok=True)
            target = os.path.join(p["dest"], folder, os.path.basename(full))
            if os.path.exists(target):
                continue
            shutil.copy2(full, target)
            done += 1
    except OSError as error:
        raise UiError(f"cannot copy the images ({type(error).__name__})")
    lines = [f"{done} gambar disalin ke {p['dest']}", *(f"  {n}: {c}" for n, c in sorted(p["counts"].items()))]
    lines.append("Gambar asli tidak diubah.")
    return {"id": "sortir", "command": "/sortir", "state": "done", "exit_code": 0, "seconds": None, "elapsed": 0.0, "text": "\n".join(lines), "copied": done}
