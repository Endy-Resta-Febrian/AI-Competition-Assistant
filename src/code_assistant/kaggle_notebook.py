"""notebook_kaggle.ipynb: the notebook of a /code folder that runs on Kaggle, without this repository and without internet.

The modules behind ``kit`` are written into the notebook as plain, readable
source, found by following the imports, so the copy cannot miss one. The data
is looked up by file name under /kaggle/input. The notebook holds no outputs,
no local paths and no request text, because it is meant to leave the computer.
"""

import ast
import json
from pathlib import Path, PureWindowsPath

NAME = "notebook_kaggle.ipynb"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MARK = "# >>> "

UNPACK = '''import sys
import tempfile
from pathlib import Path

KODE = Path(tempfile.mkdtemp(prefix="kode_"))
sys.path.insert(0, str(KODE))


def modul(line, cell):
    """%%modul: simpan setiap bagian "# >>> nama_file" di sel ini sebagai file Python."""
    for part in ("\\n" + cell).split("\\n# >>> ")[1:]:
        name, _, source = part.partition("\\n")
        path = KODE / name.strip()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")


get_ipython().register_magic_function(modul, "cell")'''

SETUP = '''import json
import os
import warnings
import zipfile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

from src.code_assistant import kit

warnings.filterwarnings("ignore", category=FutureWarning)       # library Kaggle bisa lebih lama dari yang diuji
FOLDER_DATA = ""        # isi hanya kalau datanya tidak ketemu, misalnya "/kaggle/input/nama-dataset"
FILES = {files}

DI_KAGGLE = Path("/kaggle/working").is_dir()
HASIL = Path("/kaggle/working") if DI_KAGGLE else Path.cwd() / "hasil_notebook"
SUMBER = Path(FOLDER_DATA or ("/kaggle/input" if DI_KAGGLE else "."))


def find_data():
    """The path of every table: by file name, and from one folder when a name occurs more than once."""
    seen = sorted(Path(folder, name) for folder, _, names in os.walk(SUMBER, followlinks=DI_KAGGLE) for name in names)
    found = {{}}
    for table, name in FILES.items():
        parts = Path(name).parts
        found[table] = [p for p in seen if p.parts[-len(parts):] == parts] or [
            p for p in seen if p.parts[-len(parts):] == (*parts[:-1], parts[-1] + ".zip")]
        if not found[table]:
            raise FileNotFoundError(f"{{name}} tidak ada di {{SUMBER.resolve()}}. Tambahkan datanya lewat Add Input, "
                                    "atau ubah nama file di FILES dan folder di FOLDER_DATA.")
    shared = set.intersection(*({{p.parent for p in paths}} for paths in found.values()))
    for table, paths in found.items():
        if len(paths) > 1 and len(shared) == 1:
            found[table] = paths = [p for p in paths if p.parent in shared]
        if len(paths) > 1:
            raise ValueError(f"{{FILES[table]}} ada di beberapa folder: {{', '.join(str(p.parent) for p in paths[:5])}}. "
                             "Isi FOLDER_DATA dengan folder yang benar.")
    return {{table: unzip(paths[0], table) for table, paths in found.items()}}


def unzip(path, table):
    if path.suffix != ".zip":
        return str(path)
    with zipfile.ZipFile(path) as archive:
        inside = next(n for n in archive.namelist() if Path(n).name == path.stem)
        return archive.extract(inside, KODE / "data" / table)


TABLES = find_data()
for table, path in TABLES.items():
    print(f"{{table:<18}} {{path}}")
kit.configure({{"tables": TABLES, "target": {target!r}, "id_column": {id_column!r},
               "keys": {keys!r}, "until": {until!r}}}, HASIL)

'''


def _file(module):
    """The file of a module of this project, or None for a name that is not a module."""
    base = PROJECT_ROOT.joinpath(*module.split("."))
    return next((p for p in (base.with_suffix(".py"), base / "__init__.py") if p.is_file()), None)


def _imported(source):
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            yield from (a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            yield node.module
            yield from (f"{node.module}.{a.name}" for a in node.names)


def modules(sources):
    """{"src/...py": source} for everything of this project that ``sources`` import, directly or not."""
    found, waiting = {}, [name for source in sources for name in _imported(source)]
    while waiting:
        parts = waiting.pop().split(".")
        if parts[0] != "src":
            continue
        for length in range(1, len(parts) + 1):         # the packages above a module run too
            path = _file(".".join(parts[:length]))
            name = path.relative_to(PROJECT_ROOT).as_posix() if path else None
            if name and name not in found:
                found[name] = path.read_text(encoding="utf-8-sig")
                waiting.extend(_imported(found[name]))
    return dict(sorted(found.items()))


def _file_names(tables):
    """File names without their folders; one folder is kept when two tables have the same name."""
    paths = {table: PureWindowsPath(path) for table, path in tables.items()}        # also reads "/" paths
    names = [p.name for p in set(paths.values())]
    return {table: p.name if names.count(p.name) == 1 else "/".join(p.parts[-2:]) for table, p in paths.items()}


def convert(notebook, settings, setup, style):
    """The Kaggle version of the notebook of ``notebook.build``. ``setup`` is the cell that is replaced."""
    code = [c["source"] for c in notebook["cells"] if c["cell_type"] == "code"]
    packages = {}
    for name, source in modules(code).items():
        packages.setdefault(name.rpartition("/")[0], []).append(f"{MARK}{name}\n{source.rstrip()}\n")
    hidden = {"_kg_hide-input": True, "jupyter": {"source_hidden": True}}
    cells = []

    def add(kind, source, metadata=None):
        cell = {"cell_type": kind, "metadata": metadata or {}, "source": source, "id": f"kaggle-{len(cells):02d}"}
        cells.append(cell if kind == "markdown" else {**cell, "execution_count": None, "outputs": []})

    title = notebook["cells"][0]["source"].splitlines()[0].removeprefix("# Notebook hasil `/code`: ")
    add("markdown", "\n".join([
        f"# {title[:1].upper()}{title[1:]}", "",
        "Notebook ini berdiri sendiri: tidak membutuhkan repo atau internet.", "",
        "1. Pilih **Add Input**, lalu tambahkan data lomba.", "2. Pilih **Run All**.",
        "3. `submission.csv` muncul di bagian **Output**, kalau skripnya membuat submission.", "",
        "Skrip di bagian model ditulis oleh model bahasa lokal. Cek aturan lomba soal kode buatan AI sebelum membagikannya."]))
    add("markdown", "## Modul pendukung\n\nSel yang terlipat di bawah berisi salinan modul AI Competition Assistant (lisensi MIT) "
                    "untuk membersihkan data, melatih, menilai model, dan menulis submission.")
    add("code", UNPACK)
    for sources in packages.values():
        add("code", "%%modul\n" + "\n".join(sources), hidden)
    for cell in notebook["cells"][1:]:
        source = cell["source"]
        if source == setup:
            source = SETUP.format(files=json.dumps(_file_names(settings["tables"]), ensure_ascii=False),
                                  target=settings.get("target"), id_column=settings.get("id_column"),
                                  keys=settings.get("keys"), until=settings.get("until")) + style
        elif "\n\nKeluaran di bawah" in source:       # the outputs of the run stay out of this notebook
            source = source.partition("\n\n")[0]
        add(cell["cell_type"], source, dict(cell["metadata"]))
    return {**notebook, "cells": cells}
