"""``/notebook FOLDER_GAMBAR``: notebook for pictures without labels (the template is in src/notebook/zero_shot_images.py).

The local model reads the classes from the files pinned with /konteks and writes sentences about what each class looks
like. It gets no pictures and gives no labels. The card shows the sentences; the file is written after confirmation.
"""

import os

from src.notebook import zero_shot_images
from src.ui import chat_notebook, chat_vision
from src.ui.state import UiError

USAGE = "Pakai: /notebook FOLDER_GAMBAR [--kelas A,B,C] [--deskripsi FILE.json] [--ke FILE.ipynb]"


def _parse(args):
    names, opts, pos, i = {"--ke": "to", "--kelas": "classes", "--deskripsi": "file"}, {}, [], 0
    while i < len(args):
        if args[i].startswith("--"):
            if args[i] not in names or i + 1 >= len(args):
                raise UiError(f"opsi tidak dikenal atau tanpa nilai: {args[i]}. {USAGE}")
            opts[names[args[i]]] = args[i + 1]
            i += 2
        else:
            pos.append(args[i])
            i += 1
    if len(pos) != 1:
        raise UiError(USAGE)
    return opts


def plan(files, args, default_dir, pins, cfg, client=None):
    """What the card shows and the text of the notebook, or None when the folder holds no pictures."""
    first = next((a for n, a in enumerate(args) if not a.startswith("--") and (n == 0 or not args[n - 1].startswith("--"))), None)
    if first is None:
        return None
    folder = files.resolve(first)
    if not os.path.isdir(folder):
        return None
    try:
        info = zero_shot_images.inspect_folder(folder)
        if info is None:
            return None
        opts = _parse(args)
        # The sample may lie one folder up; that folder must be allowed too.
        for place in (info["data"], os.path.dirname(info["data"])):
            if os.path.isfile(os.path.join(place, info["sample"])):
                files.resolve(os.path.join(place, info["sample"]))
                break
        output = chat_notebook.output_path(files, info["data"], opts.get("to"), default_dir)
        if opts.get("file"):
            info = zero_shot_images.describe(info, prompts=zero_shot_images.read_prompts(files.resolve(opts["file"])))
        else:
            if not pins:
                raise UiError("Sematkan dokumen lomba dulu dengan /konteks FILE.md, supaya AI lokal bisa menulis deskripsi kelas. "
                              "Atau pakai --deskripsi FILE.json.")
            if cfg is None and client is None:
                raise UiError("Model lokal dimatikan (vision.enabled=false di config/chat.json). Pakai --deskripsi FILE.json.")
            asker = client or chat_vision.VisionClient(zero_shot_images.writer_config(cfg))
            classes = [c.strip() for c in opts.get("classes", "").split(",") if c.strip()]
            info = zero_shot_images.describe(info, "\n\n".join(p["text"] for p in pins), classes or None,
                                             ask=lambda question: asker.ask(question, []),
                                             author=f"AI lokal {(cfg or {}).get('model', '')}".strip())
        text = zero_shot_images.build(info)
    except (ValueError, OSError) as error:
        raise UiError(str(error))
    return {**info, "folder": folder, "output": output, "text": text}


def card_text(p):
    lines = ["Buat notebook baru untuk gambar tanpa label?", "", f"  Data     : {p['data']} ({p['count']} Id, "
             + (f"pasangan {p['files'][0]} dan {p['files'][1]})" if p["files"] else "satu gambar per Id)"),
             f"  Notebook : {p['output']} (file baru; tidak dijalankan)",
             f"  Submission: {p['sample']}, kolom {', '.join(p['columns'])}",
             f"  Model    : {', '.join(m['repo'] for m in p['models'])} (pretrained; pastikan aturan lomba mengizinkan)",
             "", f"Deskripsi kelas dari {p['author']}. Periksa dulu, karena kalimat ini menentukan hasil:"]
    for name, sentences in p["prompts"].items():
        lines += [f"  {name}" + ("  (AI tidak memberi kalimat yang bisa dipakai; perbaiki di sel PROMPTS)" if name in p["simple"] else "")]
        lines += [f"    - {s}" for s in sentences]
    return "\n".join(lines)
