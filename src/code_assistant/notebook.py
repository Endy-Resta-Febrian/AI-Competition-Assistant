"""Write notebook.ipynb for a finished /code folder: ``python -m src.code_assistant.notebook FOLDER``.

The notebook shows the data, the script, the comparison of the models and the
submission. The data and result cells are run here once, so the charts are
there when it is opened. The script is not trained a second time: its cell
shows the output of the run that made the submission. "Run All" does run it
again and writes to ``hasil_notebook``, never over the files of the folder.

notebook_kaggle.ipynb is written next to it (see ``kaggle_notebook``).
"""

import argparse
import ast
import json
import os
import sys
from pathlib import Path

from src.code_assistant import kaggle_notebook
from src.run_log.errors import SECRET_NAME

NAME = "notebook.ipynb"
OUTPUT_FOLDER = "hasil_notebook"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CELL_SECONDS = 120

STYLE = '''BLUE, GRAY, INK, MUTED = "#257de0", "#c2c2c2", "#191919", "#666666"
plt.rcParams.update({"figure.dpi": 110, "font.size": 10, "text.color": INK, "axes.edgecolor": GRAY, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlelocation": "left"})


def bars(values, title, texts, colors=BLUE, errors=None):
    """Horizontal bars, the first value on top, each with its own number."""
    names, values = [str(n)[:40] for n in values.index], values.to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(7, 0.8 + 0.34 * len(values)))
    ax.barh(range(len(values)), values, color=colors, height=0.62, xerr=errors, error_kw={"ecolor": MUTED, "elinewidth": 1})
    ends = np.maximum(values, 0) + (0 if errors is None else np.nan_to_num(errors))
    for row, (end, text) in enumerate(zip(ends, texts)):
        ax.annotate(text, (end, row), xytext=(5, 0), textcoords="offset points", va="center", color=INK)
    ax.set_yticks(range(len(values)), names)
    ax.invert_yaxis()
    ax.margins(x=0.15)
    ax.xaxis.set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.set_title(title)
    plt.show()'''

SETUP = '''import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

FOLDER = Path.cwd()
if not (FOLDER / "run.json").is_file():
    raise FileNotFoundError("Buka notebook ini dari folder hasil /code, yaitu folder yang berisi run.json.")
ROOT = next((p for p in FOLDER.parents if (p / "src" / "code_assistant" / "kit.py").is_file()), None)
if ROOT:
    sys.path.insert(0, str(ROOT))
from src.code_assistant import kit

HASIL = FOLDER / "hasil_notebook"      # hasil Run All ditulis di sini; file asli di folder ini tidak ditimpa
kit.configure(json.loads((FOLDER / "run.json").read_text(encoding="utf-8")), HASIL)

''' + STYLE

OVERVIEW = '''data = kit.load("train")
print(f"{len(data):,} baris, {data.shape[1]} kolom, {int(data.duplicated().sum()):,} baris kembar")
display(pd.DataFrame({
    "tipe": data.dtypes.astype(str),
    "kosong (%)": (data.isna().mean() * 100).round(1),
    "nilai berbeda": data.nunique(),
    "contoh": [str(data[c].dropna().iloc[0])[:40] if data[c].notna().any() else "" for c in data.columns],
}))'''

TARGET = '''TARGET = {target!r}
answers = data[TARGET].dropna()
is_number = pd.api.types.is_numeric_dtype(answers) and not pd.api.types.is_bool_dtype(answers)
IS_REGRESSION = bool(is_number and (answers.nunique() > 20 or (answers % 1 != 0).any()))
if IS_REGRESSION:
    fig, ax = plt.subplots(figsize=(7, 2.8))
    ax.hist(answers, bins=40, color=BLUE, edgecolor="white", linewidth=0.8)
    ax.set(title=f"Sebaran {{TARGET}}", xlabel=TARGET, ylabel="jumlah baris")
    plt.show()
    print(f"terkecil {{answers.min():,.4g}}, tengah {{answers.median():,.4g}}, terbesar {{answers.max():,.4g}}")
else:
    counts = answers.value_counts()
    top = counts.head(20)
    bars(top, f"Jumlah baris per kelas {{TARGET}}", [f"{{n:,}} ({{n / len(answers):.1%}})" for n in top])
    print(f"{{len(counts)}} kelas. Selalu menebak kelas terbesar memberi accuracy {{counts.iloc[0] / len(answers):.3f}}")'''

FEATURES = '''from src.features.insights import summarize_features

# hanya kolom yang juga ada di data test, karena kolom lain tidak bisa dipakai untuk menebak
shared = set(kit.load("test").columns) if "test" in kit._run["tables"] else set(data.columns)
usable = data.loc[data[TARGET].notna(), [c for c in data.columns if c in shared or c == TARGET]]
insights = summarize_features(usable, TARGET, "regression" if IS_REGRESSION else "classification")
strongest = pd.Series({item["feature"]: item["strength"] for item in insights["relationships"][:10]}, dtype=float)
if len(strongest):
    bars(strongest, f"Hubungan dengan {TARGET} (0 = tidak ada, 1 = sempurna)", [f"{v:.2f}" for v in strongest])
for pair in insights["repeated_information"][:5]:
    print("Isinya hampir sama:", " dan ".join(pair["features"]))
for note in insights["notes"]:
    print("[catatan]", note)'''

STRONGEST = '''from inspect import signature

numbers = [c for c in strongest.index if pd.api.types.is_numeric_dtype(data[c]) and data[c].nunique() > 5][:3]
if numbers:
    shown = usable.sample(min(len(usable), 2000), random_state=42)
    sideways = {"orientation": "horizontal"} if "orientation" in signature(plt.Axes.boxplot).parameters else {"vert": False}
    fig, axes = plt.subplots(1, len(numbers), figsize=(3.4 * len(numbers), 3), squeeze=False)
    for ax, column in zip(axes[0], numbers):
        if IS_REGRESSION:
            ax.scatter(shown[column], shown[TARGET], s=9, color=BLUE, alpha=0.35, linewidths=0)
            ax.set(xlabel=column, ylabel=TARGET)
        else:
            classes = answers.value_counts().index[:8]
            ax.boxplot([shown.loc[shown[TARGET] == k, column].dropna() for k in classes], **sideways,
                       showfliers=False, patch_artist=True, medianprops={"color": INK},
                       boxprops={"facecolor": BLUE, "edgecolor": BLUE, "alpha": 0.55},
                       whiskerprops={"color": MUTED}, capprops={"color": MUTED})
            ax.set_yticks(range(1, len(classes) + 1), [str(k)[:15] for k in classes])
            ax.set(xlabel=column)
    fig.suptitle("Fitur angka yang paling berhubungan dengan target", x=0.01, ha="left")
    fig.tight_layout()
    plt.show()'''

SCORES = '''summary = json.loads((HASIL / "validation_summary.json").read_text(encoding="utf-8"))
metric = summary["primary"]["name"]
print(f"Terbaik: {summary['model']}, {metric} = {summary['metrics'][metric]:.4f} (rata-rata {len(summary['folds'])} fold)")
if "candidates" in summary:
    candidates = pd.DataFrame(summary["candidates"]).set_index("model")
    display(candidates.round(4))
    lower = metric in ("rmse", "mae", "mse", "mape", "log_loss", "rmsle")
    bars(candidates[metric], f"{metric} per model ({'makin kecil' if lower else 'makin besar'} makin baik), garis = simpangan antar fold",
         [f"{v:.4g}" for v in candidates[metric]], [BLUE if n == summary["model"] else GRAY for n in candidates.index],
         candidates[f"{metric}_std"].to_numpy(dtype=float))
display(pd.DataFrame(summary["folds"]).rename_axis("fold").round(4))'''

SUBMISSION = '''submission = pd.read_csv(HASIL / "submission.csv")
print(f"{len(submission):,} baris, kolom {list(submission.columns)}, nilai kosong {int(submission.isna().sum().sum())}")
display(submission.head())'''

COMPARE = '''if submission.shape[1] == 2:
    predicted = submission.iloc[:, 1]
    if IS_REGRESSION:
        edges = np.histogram_bin_edges(np.concatenate([answers, predicted]), bins=40)
        fig, axes = plt.subplots(2, 1, figsize=(7, 3.8), sharex=True)
        for ax, values, name in zip(axes, (answers, predicted), ("data latih", "prediksi")):
            ax.hist(values, bins=edges, color=BLUE, edgecolor="white", linewidth=0.8)
            ax.set(title=f"{TARGET}: {name}", ylabel="jumlah baris")
        fig.tight_layout()
        plt.show()
    elif set(predicted.astype(str)) <= set(answers.astype(str)):
        shares = {"data latih (%)": answers, "prediksi (%)": predicted}
        display(pd.DataFrame({k: v.astype(str).value_counts(normalize=True) * 100 for k, v in shares.items()}).fillna(0).round(1))'''


def _target(settings, code):
    """The target of the run, or the one that the script gives to kit.cross_validate."""
    if settings.get("target"):
        return settings["target"]
    for node in ast.walk(ast.parse(code)):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "cross_validate":
            given = [k.value for k in node.keywords if k.arg == "target"] + node.args[1:2]
            if given and isinstance(given[0], ast.Constant) and isinstance(given[0].value, str):
                return given[0].value
    return None


def split_script(code):
    """(preparation, training). One part when they cannot be told apart or when the preparation prints something."""
    first = next((n for n in ast.parse(code).body if any(
        isinstance(c, ast.Attribute) and c.attr == "cross_validate" for c in ast.walk(n))), None)
    if first is None or isinstance(first, (ast.FunctionDef, ast.If, ast.For, ast.While, ast.With, ast.Try)):
        return None, code
    lines = code.splitlines()
    start = first.lineno - 1
    while start and lines[start - 1].lstrip().startswith("#"):
        start -= 1
    before, after = "\n".join(lines[:start]).strip(), "\n".join(lines[start:]).strip()
    prints = any(isinstance(n, ast.Name) and n.id == "print" or isinstance(n, ast.Attribute) and n.attr == "save_table"
                 for n in ast.walk(ast.parse(before)))
    return (None, code) if prints or not before else (before, after)


def build(folder):
    """The notebook as a dictionary. Cells of the script have the tag "script"."""
    folder = Path(folder)
    settings = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    code = (folder / "script.py").read_text(encoding="utf-8").strip()
    printed = (folder / "output.txt").read_text(encoding="utf-8")
    target = _target(settings, code)
    if target is not None:
        from src.code_assistant.kit import read_table
        if target not in read_table(settings["tables"]["train"]).columns:       # a column that the script made
            target = None
    cells = []

    def text(*lines):
        cells.append({"cell_type": "markdown", "metadata": {}, "source": "\n".join(lines)})

    def add(source, tag=None, output=None):
        outputs = [{"output_type": "stream", "name": "stdout", "text": output}] if output else []
        cells.append({"cell_type": "code", "metadata": {"tags": [tag]} if tag else {}, "source": source,
                      "execution_count": None, "outputs": outputs})

    quoted = [f"> {line}" for line in (settings.get("request") or "").splitlines() if line.strip()]
    text(f"# Notebook hasil `/code`: {target or 'analisis data'}", "", *quoted, "",
         "Skrip di bagian model ditulis oleh model bahasa lokal, jadi baca dulu sebelum memakai hasilnya. "
         "Cek juga aturan lomba soal kode buatan AI.", "",
         "Notebook ini memakai modul repo AI Competition Assistant dan file data di tempat aslinya. "
         f"**Run All** melatih ulang model dan menulis hasilnya ke folder `{OUTPUT_FOLDER}`.")
    text("## 1. Persiapan")
    add(SETUP)
    text("## 2. Data latih")
    add(OVERVIEW)
    if target is not None:
        text(f"## 3. Target: `{target}`")
        add(TARGET.format(target=target))
        text("## 4. Fitur", "", "Hubungan dihitung satu fitur demi satu. Fitur yang lemah di sini masih bisa berguna bersama fitur lain.")
        add(FEATURES)
        add(STRONGEST)
    number = 5 if target is not None else 3
    text(f"## {number}. Model", "", "Keluaran di bawah berasal dari pelatihan yang membuat file di folder ini.")
    before, training = split_script(code)
    if before:
        add(before, "script")
    add(training, "script", printed)
    if (folder / "validation_summary.json").is_file():
        number += 1
        text(f"## {number}. Skor validasi", "", "Ini skor internal. Skor leaderboard bisa lebih buruk, karena model terbaik dipilih dari skor yang sama.")
        add(SCORES)
    if (folder / "submission.csv").is_file():
        number += 1
        text(f"## {number}. Submission", "", "Bandingkan sebaran prediksi dengan data latih. Beda yang jauh perlu dicek sebelum mengunggah.")
        add(SUBMISSION)
        if target is not None:
            add(COMPARE)
    for index, cell in enumerate(cells):
        cell["id"] = f"code-{index:02d}"
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


def fill(notebook, folder):
    """Run every cell except the script, with the files of the run as results. Returns the first error, or None."""
    import nbformat
    from nbclient import NotebookClient
    from nbclient.exceptions import CellExecutionError, CellTimeoutError, DeadKernelError

    copy = nbformat.from_dict(json.loads(json.dumps(notebook)))
    for cell in copy.cells:
        if "script" in cell.metadata.get("tags", []):
            cell.source = "pass"
        elif cell.source == SETUP:
            cell.source = SETUP.replace('HASIL = FOLDER / "hasil_notebook"', "HASIL = FOLDER")
    environment = {k: v for k, v in os.environ.items() if not SECRET_NAME.search(k)}
    environment["PYTHONPATH"] = os.pathsep.join(filter(None, [str(PROJECT_ROOT), environment.get("PYTHONPATH")]))
    environment["PYTHONWARNINGS"] = "ignore"
    client = NotebookClient(copy, timeout=CELL_SECONDS, kernel_name="python3", resources={"metadata": {"path": str(folder)}})
    problem = None
    try:
        client.execute(env=environment)
    except (CellExecutionError, CellTimeoutError, DeadKernelError) as error:
        problem = f"{type(error).__name__}: {str(error).strip().splitlines()[-1]}"
    count = 0
    for cell, done in zip(notebook["cells"], copy.cells):
        if cell["cell_type"] != "code":
            continue
        count += 1
        if "script" in cell["metadata"].get("tags", []):
            cell["execution_count"] = count
        elif done.execution_count and not any(o.output_type == "error" for o in done.outputs):
            cell["outputs"], cell["execution_count"] = json.loads(json.dumps(done.outputs)), count
    return problem


def write_kaggle(folder, notebook):
    settings = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    content = kaggle_notebook.convert(notebook, settings, SETUP, STYLE)
    (folder / kaggle_notebook.NAME).write_text(json.dumps(content, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def write(folder, run=True):
    """Save notebook.ipynb first without charts, so there is one even when filling it fails. Returns the problem or None."""
    folder = Path(folder).resolve()
    notebook, path = build(folder), folder / NAME

    def save():
        path.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    save()
    write_kaggle(folder, notebook)
    if not run:
        return None
    try:
        problem = fill(notebook, folder)
    except ImportError as error:
        return f"{error}. Pasang dengan: pip install nbclient ipykernel"
    save()
    return problem


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m src.code_assistant.notebook", description="Buat notebook dari folder hasil /code")
    parser.add_argument("folder", type=Path)
    parser.add_argument("--no-charts", action="store_true", help="tulis notebook tanpa menjalankan sel data")
    options = parser.parse_args(argv)
    missing = [n for n in ("run.json", "script.py", "output.txt") if not (options.folder / n).is_file()]
    if missing:
        print(f"Folder ini bukan hasil /code yang berhasil: {options.folder} (tidak ada {', '.join(missing)})")
        return 2
    problem = write(options.folder, run=not options.no_charts)
    print(options.folder.resolve() / NAME)
    print(options.folder.resolve() / kaggle_notebook.NAME)
    if problem:
        print(f"[catatan] Sebagian grafik belum terisi ({problem[:300]}). Buka notebook lalu pilih Run All.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
