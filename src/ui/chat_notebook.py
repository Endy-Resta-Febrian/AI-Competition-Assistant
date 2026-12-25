"""Phase 18.33b: write a NEW baseline notebook (.ipynb) for a folder of csv tables. Nothing is run and nothing is overwritten.

``/notebook DATA_FOLDER [--ke FILE.ipynb] [--target KOLOM] [--id KOLOM] [--model hgb|lightgbm|xgboost|catboost]``
``/notebook saran DATA_FOLDER``   only suggests a model (from the size of the main table and its column types); nothing is written.
    Without --ke the file goes to the folder named by ``notebook_dir`` in config/chat.json, or else next to the data folder.
    DATA_FOLDER holds ``train/`` and ``test/`` (same table names) and maybe shared tables and ``sample_submission.csv``. Only the
    header of each csv is read here, plus the first 200 rows of the main table for the
    model suggestion (a rule of thumb, not a measured result). The notebook is a fixed, tested skeleton, not text made up by a model: it loads
    the tables, shows sizes and missing values, shows the target, joins the other tables onto the main one (a table whose key is
    unique is joined as it is, a table with many rows per key is summarised per key), trains a baseline with scikit-learn, checks it with
    cross-validation and writes a submission csv in the format of ``sample_submission.csv``. You open it with /jupyter open and run it yourself.
"""

import csv
import importlib.util
import json
import os

from src.ui.state import UiError

MAX_TABLES = 60


def parse(args):
    pos, opts, i = [], {"to": None, "target": None, "id": None, "model": "hgb"}, 0
    names = {"--ke": "to", "--target": "target", "--id": "id", "--model": "model"}
    while i < len(args):
        if args[i] in names and i + 1 < len(args):
            opts[names[args[i]]] = args[i + 1]
            i += 2
        elif args[i].startswith("--"):
            raise UiError(f"opsi tidak dikenal: {args[i]}")
        else:
            pos.append(args[i])
            i += 1
    if len(pos) != 1:
        raise UiError("Pakai: /notebook FOLDER_DATA [--ke FILE.ipynb] [--target KOLOM] [--id KOLOM] [--model hgb|lightgbm|xgboost|catboost]")
    opts["model"] = opts["model"].lower()
    if opts["model"] not in MODELS:
        raise UiError(f"model tidak dikenal: {opts['model'][:30]} (pilih: {', '.join(MODELS)})")
    return pos[0], opts


def _header(path):
    try:
        with open(path, encoding="utf-8-sig", newline="") as fh:
            row = next(csv.reader(fh), [])
    except (OSError, UnicodeDecodeError, csv.Error):
        raise UiError(f"cannot read the header of {os.path.basename(path)}")
    return [c.strip() for c in row if c.strip()]


def _tables(folder):
    try:
        return {os.path.splitext(n)[0]: _header(os.path.join(folder, n)) for n in sorted(os.listdir(folder))
                if n.lower().endswith(".csv") and os.path.isfile(os.path.join(folder, n))}
    except OSError:
        raise UiError("cannot list the data folder")


SAMPLE_ROWS = 200


def _profile(path, target):
    """Rough size and column types of the main table, from its size and its first rows only."""
    try:
        with open(path, "rb") as fh:
            header = fh.readline()
            lines = [line for line in (fh.readline() for _ in range(SAMPLE_ROWS)) if line]
        size = os.path.getsize(path)
        with open(path, encoding="utf-8-sig", errors="replace", newline="") as fh:
            reader = csv.reader(fh)
            names = [c.strip() for c in next(reader, [])]
            rows = [row for _, row in zip(range(SAMPLE_ROWS), reader)]
    except (OSError, csv.Error):
        return None
    if not lines:
        return None
    count = len(lines) if len(lines) < SAMPLE_ROWS else int((size - len(header)) / (sum(map(len, lines)) / len(lines)))

    def is_text(values):
        for value in values:
            try:
                float(value)
            except ValueError:
                return True
        return False

    columns = [[r[i] for r in rows if i < len(r) and r[i] != ""] for i, name in enumerate(names) if name != target]
    return {"rows": count, "columns": len(columns), "text": sum(1 for c in columns if is_text(c))}


def recommend(profile):
    """(model, reason) by a simple rule on the number of rows; the cross-validation score decides in the end."""
    if profile is None:
        return "hgb", "tabel utama belum bisa dinilai, jadi mulai dari model bawaan (tidak perlu pasang apa pun)"
    rows = f"{profile['rows']:,}".replace(",", ".")
    size = f"sekitar {rows} baris, {profile['columns']} kolom ({profile['text']} berisi teks)"
    if profile["rows"] >= 100_000:
        return "lightgbm", f"data besar ({size}): LightGBM cepat dan hemat memori"
    if profile["rows"] < 50_000:
        return "catboost", f"data kecil ({size}): CatBoost biasanya stabil tanpa banyak penalaan"
    return "hgb", f"data sedang ({size}): model bawaan cukup dan tidak perlu pasang apa pun"


def _missing(model):
    return model if model != "hgb" and importlib.util.find_spec(model) is None else None


def advise(files, args):
    """Text for ``/notebook saran FOLDER``. Writes nothing."""
    p = plan(files, args, advice_only=True)
    model, reason = p["advice"]
    folder = p["folder"]
    lines = [f"Saran model untuk {folder}", "", f"  Tabel utama: {p['main'] or '(belum ketemu)'}   Target: {p['target'] or '(otomatis)'}",
             f"  Saran      : {MODELS[model][3]}", f"  Alasan     : {reason}", ""]
    if _missing(model):
        lines.append(f"Pasang dulu : /pip pasang {model}")
    lines.append(f'Buat        : /notebook "{folder}" --model {model}')
    others = [m for m in MODELS if m != model]
    lines += ["", f"Pembanding  : {', '.join(others)}. Ini aturan praktis, belum diuji pada datamu; bandingkan skor validasi silang dengan --ke NAMA_LAIN.ipynb."]
    return "\n".join(lines)


def plan(files, args, default_dir=None, advice_only=False):
    raw, opts = parse(args)
    folder = files.resolve(raw)
    if not os.path.isdir(folder):
        raise UiError("the first argument must be the data folder")
    train = _tables(os.path.join(folder, "train")) if os.path.isdir(os.path.join(folder, "train")) else {}
    test = _tables(os.path.join(folder, "test")) if os.path.isdir(os.path.join(folder, "test")) else {}
    shared = _tables(folder)
    if not train and not shared:
        raise UiError("no csv tables found (expected train/*.csv and test/*.csv, and maybe csv files in the folder itself)")
    if len(train) + len(test) + len(shared) > MAX_TABLES:
        raise UiError(f"more than {MAX_TABLES} csv tables")
    main, target = None, opts["target"]
    for name, cols in train.items():
        if name in test:
            extra = [c for c in cols if c not in test[name]]
            if extra and (target is None or target in extra):
                main, target = name, target or extra[0]
                break
        if target and target in cols and main is None:
            main = name
    if main is None and target is None:
        pass
    id_col = opts["id"]
    if id_col is None:
        sample = shared.get("sample_submission")
        id_col = sample[0] if sample else (train[main][0] if main else None)
    advice = recommend(_profile(os.path.join(folder, "train", main + ".csv"), target) if main in train else None)
    if advice_only:
        return {"folder": folder, "main": main, "target": target, "advice": advice}
    out = output_path(files, folder, opts["to"], default_dir)
    return {"folder": folder, "output": out, "main": main, "target": target, "id": id_col,
            "train": train, "test": test, "shared": shared, "model": opts["model"], "advice": advice,
            "needs": _missing(opts["model"]),
            "text": build(folder, main, target, id_col, opts["model"])}


def output_path(files, folder, to, default_dir):
    """The new .ipynb file: --ke, else in notebook_dir, else next to the data folder."""
    if to:
        out = files.resolve(to, must_exist=False)
    else:
        name = f"notebook_{os.path.basename(folder) or 'data'}.ipynb"
        where = files.resolve(default_dir) if default_dir else os.path.dirname(folder)
        if default_dir and not os.path.isdir(where):
            raise UiError("notebook_dir in config/chat.json is not a folder")
        out = files.resolve(os.path.join(where, name), must_exist=False)
    if not out.lower().endswith(".ipynb"):
        raise UiError("--ke must end with .ipynb")
    if not os.path.isdir(os.path.dirname(out)):
        raise UiError("the folder of --ke does not exist")
    if os.path.exists(out):
        raise UiError("the notebook already exists and is not overwritten; choose another --ke")
    return out


def card_text(p):
    lines = ["Buat notebook baru dari folder data ini?", "", f"  Data     : {p['folder']}", f"  Notebook : {p['output']} (file baru; tidak dijalankan)",
             f"  Tabel    : train {len(p['train'])}, test {len(p['test'])}, lain-lain {len(p['shared'])}"]
    lines.append(f"  Tabel utama: {p['main'] or '(belum ketemu, notebook mencarinya sendiri)'}   Target: {p['target'] or '(otomatis)'}   Kunci: {p['id'] or '(otomatis)'}")
    if p["main"] is None:
        lines.append("  Catatan  : target tidak terdeteksi dari header; tambahkan --target KOLOM bila perlu.")
    lines.append(f"  Model    : {MODELS[p['model']][3]}")
    suggested, reason = p["advice"]
    if suggested == p["model"]:
        lines.append(f"  Saran    : sudah sesuai ({reason})")
    else:
        lines.append(f"  Saran    : {MODELS[suggested][3]}, {reason}. Pakai dengan --model {suggested}")
    if p["needs"]:
        lines.append(f"  Catatan  : {p['needs']} belum terpasang; pasang dulu dengan /pip pasang {p['needs']}")
    lines.append("  Isi      : muat tabel, ringkasan, sebaran target, gabung tabel, model dasar, validasi silang, file submission.")
    return "\n".join(lines)


def execute(p):
    try:
        with open(p["output"], "x", encoding="utf-8", newline="\n") as fh:
            fh.write(p["text"])
    except OSError as error:
        raise UiError(f"cannot write the notebook ({type(error).__name__})")
    return {"id": "notebook", "command": "/notebook", "state": "done", "exit_code": 0, "seconds": None, "elapsed": 0.0,
            "text": f"Notebook dibuat: {p['output']}\nBuka dengan: /jupyter open \"{p['output']}\" lalu jalankan sel dari atas. Notebook belum dijalankan."}


# ------------------------------------------------------------------------------------------- the notebook
def _cells(folder, main, target, id_col):
    md = lambda s: ("markdown", s)
    code = lambda s: ("code", s.strip("\n"))
    cfg = (f"from pathlib import Path\n\nDATA_DIR = Path({folder!r})\nMAIN = {main!r}          # tabel utama (yang punya target)\n"
           f"TARGET = {target!r}      # kolom yang diprediksi\nID_COL = {id_col!r}      # kunci pengiriman/baris; juga kolom pertama submission\n"
           "SAMPLE = 'sample_submission'\nSEED = 42\nFOLDS = 5\nMAX_ROWS_CV = 200_000    # baris train untuk validasi silang (None = semua; naikkan bila RAM cukup)\nMAX_ROWS_FIT = 600_000   # baris train untuk model akhir (None = semua)\nMETRIC = 'auto'   # 'auto', 'macro_f1', 'accuracy' atau 'rmse'. Ganti sesuai aturan penilaian lomba.\n")
    return [
        md("# Notebook dasar\n\nDibuat otomatis oleh chat (kerangka tetap, bukan karangan model). Jalankan sel dari atas. "
           "Ubah sel konfigurasi bila tabel utama, target, atau kunci salah, dan **pastikan METRIC sama dengan aturan penilaian lomba**."),
        code(cfg),
        md("## 1. Muat tabel"),
        code("""
import warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")


def read_all(folder):
    return {p.stem: pd.read_csv(p) for p in sorted(folder.glob("*.csv"))} if folder.is_dir() else {}


train_t, test_t, shared = read_all(DATA_DIR / "train"), read_all(DATA_DIR / "test"), read_all(DATA_DIR)
for title, group in (("train", train_t), ("test", test_t), ("lain-lain", shared)):
    for name, df in group.items():
        print(f"{title:10s} {name:25s} {df.shape[0]:>9,} baris {df.shape[1]:>3} kolom, kosong {int(df.isna().sum().sum()):,}")
"""),
        md("## 2. Tabel utama, target, dan kunci"),
        code("""
if MAIN is None or TARGET is None:
    for name, df in train_t.items():
        if name in test_t:
            extra = [c for c in df.columns if c not in test_t[name].columns and (TARGET is None or c == TARGET)]
            if extra:
                MAIN, TARGET = name, TARGET or extra[0]
                break
if MAIN is None or TARGET is None or MAIN not in train_t:
    raise SystemExit("Tabel utama atau target belum ketemu. Isi MAIN dan TARGET di sel konfigurasi.")
if ID_COL is None:
    ID_COL = shared[SAMPLE].columns[0] if SAMPLE in shared else train_t[MAIN].columns[0]
print("tabel utama:", MAIN, "| target:", TARGET, "| kunci:", ID_COL)
y_raw = train_t[MAIN][TARGET]
IS_CLASS = (y_raw.dtype == object) or y_raw.nunique() <= 20
print(y_raw.value_counts(dropna=False).head(20) if IS_CLASS else y_raw.describe())
"""),
        md("## 3. Gabungkan tabel lain\n\nTabel yang kuncinya unik digabung apa adanya; tabel dengan banyak baris per kunci diringkas per kunci (jumlah baris, rata-rata, jumlah, maks, dan jumlah nilai berbeda)."),
        code("""
main_tr, main_te = train_t[MAIN].copy(), test_t[MAIN].copy() if MAIN in test_t else pd.DataFrame()
main_tr["_split"], main_te["_split"] = "train", "test"
full = pd.concat([main_tr, main_te], ignore_index=True)

others = {}
for name in shared:
    if name not in (MAIN, SAMPLE) and "sample" not in name.lower():
        others[name] = shared[name]
for name in train_t:
    if name != MAIN:
        a, b = train_t[name], test_t.get(name, pd.DataFrame())
        if a.equals(b):                       # tabel referensi yang sama persis di train dan test: pakai sekali saja
            others[name] = a
            continue
        both = pd.concat([a, b], ignore_index=True)
        first = a.columns[0]
        if first != ID_COL and first in b.columns and a[first].is_unique and b[first].is_unique:
            both = both.drop_duplicates()     # tabel referensi yang sebagian sama: buang baris kembar
        others[name] = both


def add_table(full, name, df):
    common = [c for c in df.columns if c in full.columns and c not in ("_split", TARGET)]
    if not common:
        return full, False
    key = ID_COL if ID_COL in common else next((c for c in common if df[c].is_unique), common[0])
    if df[key].is_unique:
        part = df.rename(columns={c: f"{name}__{c}" for c in df.columns if c != key})
        part = part.loc[:, [c for c in part.columns if c == key or c not in full.columns]]
    else:
        num = [c for c in df.select_dtypes("number").columns if c != key and not c.lower().endswith("_id")]
        cat = [c for c in df.columns if c not in num and c != key]
        agg = {c: ["mean", "sum", "max"] for c in num}
        agg.update({c: ["nunique"] for c in cat})
        part = df.groupby(key).agg(agg) if agg else df.groupby(key).size().to_frame("n")
        part.columns = [f"{name}__{'_'.join(c) if isinstance(c, tuple) else c}" for c in part.columns]
        part[f"{name}__rows"] = df.groupby(key).size()
        part = part.reset_index()
    return full.merge(part, on=key, how="left"), True


pending = dict(others)
for _ in range(3):                      # tabel yang kuncinya baru muncul setelah penggabungan lain dicoba lagi
    for name in list(pending):
        full, ok = add_table(full, name, pending[name])
        if ok:
            print("digabung:", name, "->", full.shape[1], "kolom")
            del pending[name]
if pending:
    print("tidak digabung (tidak ada kolom kunci yang sama):", ", ".join(pending))
"""),
        md("## 4. Fitur"),
        code("""
feat = full.drop(columns=[c for c in (TARGET, ID_COL, "_split") if c in full.columns]).copy()
for col in list(feat.columns):
    low = col.lower()
    if feat[col].dtype == object and any(k in low for k in ("date", "time", "tanggal", "waktu")):
        parsed = pd.to_datetime(feat[col], errors="coerce")
        if parsed.notna().mean() > 0.5:
            feat[col + "_ts"] = parsed.astype("int64") // 10**9
            feat[col + "_hour"] = parsed.dt.hour
            feat[col + "_dow"] = parsed.dt.dayofweek
            feat = feat.drop(columns=[col])
for col in feat.select_dtypes(exclude="number").columns:
    feat[col] = pd.Categorical(feat[col].astype(str)).codes
feat = feat.replace([np.inf, -np.inf], np.nan)
feat.columns = ["".join("_" if ch in '[]{}",:' else ch for ch in str(c)) for c in feat.columns]
is_train = (full["_split"] == "train").values
feat = feat.astype("float32")                      # separuh memori dibanding float64
X_tr, X_te = feat[is_train], feat[~is_train]
print("fitur:", X_tr.shape[1], "| baris train:", len(X_tr), "| baris test:", len(X_te))
import gc
sample_df = shared.get(SAMPLE)
full = full[[c for c in (ID_COL, TARGET, "_split") if c in full.columns]].copy()     # tabel lebar tidak diperlukan lagi
del feat, others, pending, main_tr, main_te, train_t, test_t, shared
gc.collect()
"""),
        md("## 5. Model dasar dan validasi silang"),
        code("""
__MODEL_IMPORT__
from sklearn.metrics import accuracy_score, classification_report, f1_score, mean_squared_error
from sklearn.model_selection import KFold, StratifiedKFold

y = full.loc[is_train, TARGET].reset_index(drop=True)
X_tr = X_tr.reset_index(drop=True)
if IS_CLASS:
    classes = sorted(y.astype(str).unique())
    y_enc = y.astype(str).map({c: i for i, c in enumerate(classes)}).values
    make = lambda: __MODEL_CLASSIFIER__
else:
    y_enc = y.values.astype(float)
    make = lambda: __MODEL_REGRESSOR__


def take(limit):
    \"\"\"Indeks baris train (contoh bertingkat bila kelas) supaya memori cukup; None = semua.\"\"\"
    if limit is None or limit >= len(y_enc):
        return np.arange(len(y_enc))
    if IS_CLASS:
        part = pd.DataFrame({"i": np.arange(len(y_enc)), "y": y_enc}).groupby("y", group_keys=False).sample(frac=limit / len(y_enc), random_state=SEED)
        return np.sort(part["i"].values)
    return np.sort(np.random.default_rng(SEED).choice(len(y_enc), limit, replace=False))


cv_idx = take(MAX_ROWS_CV)
X_cv, y_cv = X_tr.iloc[cv_idx].reset_index(drop=True), y_enc[cv_idx]
print("baris untuk validasi silang:", len(X_cv), "dari", len(X_tr))
folds = (StratifiedKFold(FOLDS, shuffle=True, random_state=SEED).split(X_cv, y_cv) if IS_CLASS
         else KFold(FOLDS, shuffle=True, random_state=SEED).split(X_cv))
oof = np.zeros(len(X_cv))
for tr, va in folds:
    model = make().fit(X_cv.iloc[tr], y_cv[tr])
    oof[va] = np.ravel(model.predict(X_cv.iloc[va]))
if IS_CLASS:
    print("accuracy :", round(accuracy_score(y_cv, oof), 4))
    print("macro F1 :", round(f1_score(y_cv, oof, average="macro"), 4))
    print(classification_report(y_cv, oof, target_names=classes, zero_division=0))
    score = f1_score(y_cv, oof, average="macro") if METRIC in ("auto", "macro_f1") else accuracy_score(y_cv, oof)
else:
    score = mean_squared_error(y_cv, oof) ** 0.5
    print("RMSE:", round(score, 4))
print("skor yang dipakai (METRIC=%s): %.4f" % (METRIC, score))
del X_cv
gc.collect()
"""),
        md("## 6. Prediksi test dan file submission\n\nFile baru dengan nama bertanda waktu; file lama tidak ditimpa."),
        code("""
import time
fit_idx = take(MAX_ROWS_FIT)
final = make().fit(X_tr.iloc[fit_idx], y_enc[fit_idx])
print("model akhir dilatih dengan", len(fit_idx), "baris")
pred = np.concatenate([np.ravel(final.predict(X_te.iloc[i:i + 100_000])) for i in range(0, len(X_te), 100_000)])   # per potongan agar hemat memori
if IS_CLASS:
    pred = np.array(classes, dtype=object)[pred.astype(int)]
ids = full.loc[~is_train, ID_COL].reset_index(drop=True) if ID_COL in full.columns else pd.Series(range(len(pred)))
sub = pd.DataFrame({ID_COL: ids, TARGET: pred})
if sample_df is not None:
    cols = list(sample_df.columns)
    if len(cols) == 2:
        sub = sub.rename(columns={ID_COL: cols[0], TARGET: cols[1]})
    elif set(cols) != set(sub.columns):
        print("PERHATIAN: kolom sample_submission", cols, "berbeda dari", list(sub.columns), "- sesuaikan sendiri.")
    sub = sub[[c for c in cols if c in sub.columns]]
out = Path(f"submission_baseline_{time.strftime('%Y%m%d_%H%M%S')}.csv")
sub.to_csv(out, index=False)
print("disimpan:", out.resolve(), sub.shape)
sub.head()
"""),
    ]


MODELS = {
    "hgb": ("from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor",
            'HistGradientBoostingClassifier(random_state=SEED, class_weight="balanced")', "HistGradientBoostingRegressor(random_state=SEED)",
            "HistGradientBoosting (scikit-learn)"),
    "lightgbm": ("from lightgbm import LGBMClassifier, LGBMRegressor",
                 'LGBMClassifier(random_state=SEED, class_weight="balanced", n_estimators=300, learning_rate=0.05, num_leaves=63, verbose=-1)',
                 "LGBMRegressor(random_state=SEED, n_estimators=300, learning_rate=0.05, num_leaves=63, verbose=-1)", "LightGBM"),
    "xgboost": ("from sklearn.utils.class_weight import compute_sample_weight\nfrom xgboost import XGBClassifier, XGBRegressor\n\n\n"
                "class BalancedXGB(XGBClassifier):     # kelas jarang diberi bobot lebih, seperti model lain\n"
                "    def fit(self, X, y, **kw):\n"
                "        return super().fit(X, y, sample_weight=compute_sample_weight(\"balanced\", y), **kw)\n",
                "BalancedXGB(random_state=SEED, n_estimators=300, learning_rate=0.05, max_depth=8)",
                "XGBRegressor(random_state=SEED, n_estimators=300, learning_rate=0.05, max_depth=8)", "XGBoost"),
    "catboost": ("from catboost import CatBoostClassifier, CatBoostRegressor",
                 'CatBoostClassifier(random_seed=SEED, auto_class_weights="Balanced", iterations=500, verbose=False, allow_writing_files=False)',
                 "CatBoostRegressor(random_seed=SEED, iterations=500, verbose=False, allow_writing_files=False)", "CatBoost"),
}


def build(folder, main, target, id_col, model="hgb"):
    cells = []
    imp, classifier, regressor, _ = MODELS[model]
    for n, (kind, src) in enumerate(_cells(folder, main, target, id_col)):
        src = src.replace("__MODEL_IMPORT__", imp).replace("__MODEL_CLASSIFIER__", classifier).replace("__MODEL_REGRESSOR__", regressor)
        cell = {"cell_type": kind, "id": f"c{n:03d}", "metadata": {}, "source": src.splitlines(keepends=True)}
        if kind == "code":
            cell.update({"execution_count": None, "outputs": []})
        cells.append(cell)
    note = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                          "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    return json.dumps(note, ensure_ascii=True, indent=1) + "\n"
