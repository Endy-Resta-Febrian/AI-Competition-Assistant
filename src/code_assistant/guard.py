"""Read a generated script before it runs: only analysis code that uses ``kit`` for files is let through.

This stops the mistakes a small model makes (reading a made-up path, writing
over a file, starting a program). It is not a sandbox against a person who
wants to get around it, so the script is also always shown and saved.
"""

import ast
import json

from src.code_assistant import KIT_FUNCTIONS

ALLOWED_MODULES = {
    "pandas", "numpy", "scipy", "sklearn", "lightgbm", "catboost", "xgboost", "statsmodels",
    "math", "statistics", "re", "json", "collections", "itertools", "functools", "datetime", "time",
    "string", "unicodedata", "typing", "warnings", "random", "__future__",
}
KIT_MODULE = "src.code_assistant"
FORBIDDEN_NAMES = {
    "open", "exec", "eval", "compile", "input", "globals", "locals", "vars", "getattr", "setattr", "delattr",
    "breakpoint", "exit", "quit", "help", "memoryview",
}
# Attributes that lead to files, programs or evaluated text in the allowed libraries.
FORBIDDEN_ATTRIBUTES = {
    "os", "sys", "subprocess", "shutil", "pathlib", "io", "socket", "importlib", "builtins", "ctypes", "ctypeslib",
    "system", "popen", "eval", "query", "load", "loads", "save", "savez", "savez_compressed", "savetxt", "loadtxt",
    "genfromtxt", "fromfile", "tofile", "memmap", "open_memmap", "DataSource", "dump", "save_model", "load_model",
    "ExcelWriter", "ExcelFile", "HDFStore", "joblib", "f2py", "datasets", "savefig", "dump_model",
    "save_binary", "save_config", "load_config", "write_text", "write_bytes", "unlink",
}
SAFE_TO = {
    "to_numpy", "to_list", "to_dict", "to_frame", "to_string", "to_datetime", "to_numeric", "to_timedelta",
    "to_period", "to_timestamp", "to_pydatetime", "to_records", "to_flat_index", "to_series",
}
FILE_HINT = 'Baca data dengan kit.load("train") dan tulis dengan kit.save_submission(...) atau kit.save_table(df, "nama").'


class GuardError(ValueError):
    """The script may not run; the message is written for the model."""


def _advice(name):
    if name in ("query", "eval"):
        return 'Pakai filter biasa, misalnya df[df["umur"] > 30].'
    if name.startswith("_"):
        return "Jangan pakai nama yang diawali garis bawah."
    return FILE_HINT


def _forbidden_member(name):
    if name in FORBIDDEN_ATTRIBUTES or (name.startswith("to_") and name not in SAFE_TO):
        return True
    return name.startswith(("read_", "fetch_", "load_", "_")) and name != "_"


class _Checker(ast.NodeVisitor):
    def __init__(self, tables=None):
        self.tables = tables
        self.selects = False
        self.problems = []
        self.uses_kit = False

    def add(self, node, text):
        self.problems.append(f"Baris {node.lineno}: {text}")

    def _module(self, node, module):
        if module.split(".")[0] not in ALLOWED_MODULES:
            self.add(node, f"import '{module}' tidak diizinkan. Pustaka yang boleh: {', '.join(sorted(ALLOWED_MODULES - {'__future__'}))}.")
        elif any(_forbidden_member(part) for part in module.split(".")[1:]):
            self.add(node, f"import '{module}' tidak diizinkan. {FILE_HINT}")

    def visit_Import(self, node):
        for item in node.names:
            if item.name.split(".")[0] == "src":
                self.add(node, "tulis persis: from src.code_assistant import kit")
            else:
                self._module(node, item.name)

    def visit_ImportFrom(self, node):
        module = node.module or ""
        names = [item.name for item in node.names]
        if node.level or module.split(".")[0] == "src":
            if module == KIT_MODULE and names == ["kit"] and node.names[0].asname in (None, "kit"):
                self.uses_kit = True
            else:
                self.add(node, "dari proyek ini hanya boleh: from src.code_assistant import kit")
            return
        self._module(node, module)
        for name in names:
            if module != "__future__" and (name == "*" or _forbidden_member(name)):
                self.add(node, f"'from {module} import {name}' tidak diizinkan. {_advice(name)}")

    def visit_Name(self, node):
        if node.id in FORBIDDEN_NAMES or (node.id.startswith("__") and node.id != "__name__"):
            self.add(node, f"'{node.id}' tidak diizinkan. {_advice(node.id)}")

    def visit_Call(self, node):
        called = node.func
        if isinstance(called, ast.Attribute) and called.attr == "cross_validate":
            self.selects |= any(k.arg == "selection" and not (isinstance(k.value, ast.Constant) and not k.value.value)
                                for k in node.keywords)
        if self.tables and isinstance(called, ast.Attribute) and isinstance(called.value, ast.Name) and called.value.id == "kit":
            given = [a.value for a in [*node.args, *(k.value for k in node.keywords)] if isinstance(a, ast.Constant)]
            if called.attr == "load" and given and given[0] not in self.tables:
                self.add(node, f"tabel '{given[0]}' tidak ada. Yang ada hanya: {', '.join(self.tables)}. "
                               f"Hapus baris ini dan semua kode yang memakai '{given[0]}'.")
            elif called.attr == "save_submission" and "test" not in self.tables:
                self.add(node, "tidak ada data test, jadi submission tidak bisa dibuat. Hapus kit.save_submission dan "
                               "model.predict; cukup kit.cross_validate lalu print hasilnya.")
        self.generic_visit(node)

    def visit_Attribute(self, node):
        if isinstance(node.value, ast.Name) and node.value.id == "kit":
            if node.attr not in KIT_FUNCTIONS:
                self.add(node, f"kit.{node.attr} tidak ada. Fungsi kit: {', '.join(KIT_FUNCTIONS)}.")
        elif _forbidden_member(node.attr):
            self.add(node, f"'.{node.attr}' tidak diizinkan. {_advice(node.attr)}")
        self.generic_visit(node)


def check(code, tables=None, selection=()):
    """Raise GuardError with every problem, or return None.

    ``tables`` are the names that ``kit.load`` knows, ``selection`` the feature selection that the request asks for.
    """
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError) as error:
        line = getattr(error, "text", None)
        where = f" di baris {error.lineno}: {line.strip()}" if line else ""
        raise GuardError(f"SyntaxError: {getattr(error, 'msg', error)}{where}") from None
    checker = _Checker(tables)
    checker.visit(tree)
    if not checker.uses_kit:
        checker.problems.insert(0, "Kode belum memakai modul proyek. Mulai dengan: from src.code_assistant import kit")
    if selection and not checker.selects:
        wanted = selection[0] if len(selection) == 1 else list(selection)
        checker.problems.append("Permintaan meminta seleksi fitur, tetapi skrip tidak melakukannya. "
                                f"Tambahkan selection={json.dumps(wanted)} di kit.cross_validate dan jangan menulis seleksi sendiri.")
    if checker.problems:
        raise GuardError("Kode ditolak sebelum dijalankan.\n" + "\n".join(dict.fromkeys(checker.problems)))
