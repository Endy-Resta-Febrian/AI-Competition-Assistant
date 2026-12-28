"""Earlier /code runs: find the one to continue, and compare its score with the new one."""

import json
import re
from dataclasses import dataclass
from pathlib import Path

SUMMARY = "validation_summary.json"
FINISHED = "output.txt"         # written only when the script worked
CONTINUE_WORD = re.compile(r"(?:tolong\s+)?(?:lanjutkan|lanjutin|lanjut|continue)\b"
                           r"(?:\s+(?:yang\s+)?(?:tadi|terakhir|sebelumnya)\b)?[\s,.:;]*", re.IGNORECASE)


@dataclass
class EarlierRun:
    folder: Path
    settings: dict              # run.json: request, tables, target, id_column
    code: str
    output: str


def _is_finished(folder):
    return all((folder / name).is_file() for name in ("run.json", "script.py", FINISHED))


def find(runs_dir, name=None):
    """The run with this folder name or path, or the newest finished one. ValueError explains what is missing."""
    runs_dir = Path(runs_dir)
    if name:
        folder = next((f for f in (runs_dir / name, Path(name).expanduser()) if f.is_dir()), None)
        if folder is None:
            raise ValueError(f"Folder hasil /code tidak ditemukan: {name}")
        if not _is_finished(folder):
            raise ValueError(f"Hasil ini belum pernah berhasil, jadi tidak bisa dilanjutkan: {folder}")
    else:
        finished = [f for f in runs_dir.iterdir() if _is_finished(f)] if runs_dir.is_dir() else []
        if not finished:
            raise ValueError("Belum ada hasil /code yang berhasil untuk dilanjutkan. Mulai dengan --train FILE.")
        folder = max(finished, key=lambda f: ((f / FINISHED).stat().st_mtime_ns, f.name))
    folder = folder.resolve()
    try:
        settings = json.loads((folder / "run.json").read_text(encoding="utf-8"))
        if not settings["tables"]["train"]:
            raise KeyError("train")
    except (ValueError, KeyError, TypeError):
        raise ValueError(f"run.json di {folder} rusak.") from None
    return EarlierRun(folder, settings, (folder / "script.py").read_text(encoding="utf-8"),
                      (folder / FINISHED).read_text(encoding="utf-8"))


def _summary(folder):
    try:
        summary = json.loads((Path(folder) / SUMMARY).read_text(encoding="utf-8"))
        return summary if isinstance(summary["primary"]["name"], str) and isinstance(summary["metrics"], dict) else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def compare(old_folder, new_folder):
    """One or two lines about the old and the new score, or None when a run has no score."""
    from src.code_assistant.improve import clearly_better
    from src.code_assistant.kit import _lower_is_better
    old, new = _summary(old_folder), _summary(new_folder)
    if old is None or new is None:
        return None
    metric = new["primary"]["name"]
    if metric not in old["metrics"] or metric not in new["metrics"]:
        return f"Skor tidak bisa dibandingkan: metriknya berbeda ({old['primary']['name']} dan {metric})."
    before, after = old["metrics"][metric], new["metrics"][metric]
    text = f"Skor {metric}: {before:.4f} menjadi {after:.4f}. "
    folds = old.get("folds"), new.get("folds")
    if not all(folds) or old.get("split") != new.get("split"):
        return text + "Hati-hati: baris atau pembagian validasinya berbeda, jadi kedua skor tidak setara."
    lower = _lower_is_better(metric)
    if clearly_better(folds[1], folds[0], metric, lower):
        return text + "Lebih baik."
    if clearly_better(folds[0], folds[1], metric, lower):
        return text + f"Lebih buruk, jadi sebaiknya tetap pakai hasil sebelumnya: {old_folder}"
    if before == after:
        return text + "Sama."
    return text + "Bedanya terlalu kecil untuk disebut lebih baik atau lebih buruk."
