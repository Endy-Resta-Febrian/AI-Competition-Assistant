"""Phase 18.36: install missing Python packages into THIS Python (the venv the chat runs in), only after a confirmation card.

``/pip cek NOTEBOOK.ipynb``   reads the imports of a notebook (it is never run) and lists what is missing here.
``/pip pasang NAMA [NAMA ...]``   shows the exact command and runs ``python -m pip install NAMA ...`` after you confirm.
Only names on the allow list can be installed (common data and notebook packages; ``pip_allow`` in config/chat.json adds more),
as plain names (no versions, no URLs, no options), from the normal package index. Nothing is installed by itself.
"""

import ast
import importlib.util
import json
import re
import sys

from src.ui.state import UiError

ALLOW = ("jupyterlab", "notebook", "ipykernel", "ipywidgets", "pandas", "numpy", "scipy", "scikit-learn", "matplotlib", "seaborn", "plotly",
         "lightgbm", "xgboost", "catboost", "statsmodels", "pyarrow", "openpyxl", "tqdm", "joblib", "pillow", "opencv-python", "pypdf",
         "pymupdf", "pypdfium2", "pyyaml", "requests", "beautifulsoup4", "optuna", "shap", "imbalanced-learn", "category-encoders")
IMPORT_TO_PIP = {"sklearn": "scikit-learn", "cv2": "opencv-python", "PIL": "pillow", "yaml": "pyyaml", "fitz": "pymupdf", "bs4": "beautifulsoup4",
                 "imblearn": "imbalanced-learn", "category_encoders": "category-encoders", "pypdfium2": "pypdfium2", "IPython": "ipykernel"}
PIP_TO_IMPORT = {v: k for k, v in IMPORT_TO_PIP.items()}
_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,60}$")
MAX_NAMES = 12


def norm(name):
    return re.sub(r"[-_.]+", "-", str(name).strip().lower())


def allowed(extra=()):
    return {norm(n) for n in tuple(ALLOW) + tuple(extra)}


def check_names(names, extra=()):
    if not names:
        raise UiError("Pakai: /pip pasang NAMA [NAMA ...]   atau   /pip cek NOTEBOOK.ipynb")
    if len(names) > MAX_NAMES:
        raise UiError(f"paling banyak {MAX_NAMES} paket sekali pasang")
    ok, out = allowed(extra), []
    for name in names:
        if not _NAME.match(name) or name.startswith("-"):
            raise UiError(f"nama paket tidak valid: {name[:40]} (hanya nama biasa, tanpa versi, alamat, atau opsi)")
        if norm(name) not in ok:
            raise UiError(f"'{name}' tidak ada di daftar putih. Daftar: {', '.join(sorted(ok))}. Tambahkan lewat \"pip_allow\" di config/chat.json bila Anda yakin.")
        if norm(name) not in [norm(o) for o in out]:
            out.append(name)
    return out


def installed(pip_name):
    module = PIP_TO_IMPORT.get(norm(pip_name), norm(pip_name).replace("-", "_"))
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def argv_for(names):
    return [sys.executable, "-m", "pip", "install", "--disable-pip-version-check", *names]


def imports_of(path):
    """Top-level module names imported by the code cells of a notebook (read only, never executed)."""
    try:
        with open(path, encoding="utf-8") as fh:
            nb = json.load(fh)
    except (OSError, ValueError):
        raise UiError("cannot read the notebook")
    found = set()
    for cell in nb.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        source = cell.get("source", "")
        source = "".join(source) if isinstance(source, list) else str(source)
        source = "\n".join("" if l.lstrip().startswith(("%", "!")) else l for l in source.split("\n"))
        try:
            tree = ast.parse(source)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                found.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                found.add(node.module.split(".")[0])
    stdlib = getattr(sys, "stdlib_module_names", set())
    return sorted(m for m in found if m not in stdlib and m not in ("src", "__future__"))


def check_notebook(files, raw, extra=()):
    """(report text, [pip names to install]) for a notebook."""
    real = files.resolve(raw)
    if not real.lower().endswith(".ipynb"):
        raise UiError("that is not a .ipynb notebook")
    mods = imports_of(real)
    ok, missing, blocked, present = allowed(extra), [], [], []
    for mod in mods:
        pip_name = IMPORT_TO_PIP.get(mod, mod)
        try:
            have = importlib.util.find_spec(mod) is not None
        except (ImportError, ValueError):
            have = False
        if have:
            present.append(mod)
        elif norm(pip_name) in ok:
            missing.append(pip_name)
        else:
            blocked.append(mod)
    lines = [f"Notebook: {real}", f"Paket yang dipakai: {', '.join(mods) or '(tidak ada)'}", f"Sudah terpasang: {', '.join(present) or '-'}"]
    lines.append("Belum terpasang (ada di daftar putih): " + (", ".join(missing) or "-"))
    if blocked:
        lines.append("Belum terpasang dan tidak ada di daftar putih (pasang sendiri bila yakin): " + ", ".join(blocked))
    return "\n".join(lines), missing


def card_text(names):
    return ("Pasang paket ini ke Python yang menjalankan chat?\n\n  Perintah: " + " ".join(argv_for(names)) + "\n  Sumber  : indeks paket resmi (PyPI)\n"
            "  Daftar  : " + ", ".join(names) + "\n\nIni mengunduh dan memasang kode dari internet. Setujui hanya bila Anda mengenal paketnya.")
