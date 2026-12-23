"""Video listing and the index files shared by all steps.

Only the standard library is imported here, because the pose step runs in its
own environment (``.venv_pose``).
"""
import csv
import os
from pathlib import Path, PureWindowsPath

EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
VIEWS = ("front", "side")
INDEX_COLUMNS = ["video", "kelas", "subjek", "sudut", "aksi", "status", "file_npy"]


def list_videos(root, limit=0):
    """All videos below ``root``; ``limit`` picks that many, spread evenly."""
    root = Path(root)
    files = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in EXTENSIONS)
    if not files:
        raise FileNotFoundError(f"No video found in {root}")
    if limit and limit < len(files):
        files = [files[int(i * len(files) / limit)] for i in range(limit)]
    return files


def video_key(name):
    """Same key for ``a\\b.MOV`` and ``a/b.MOV`` (indexes may come from Windows)."""
    return PureWindowsPath(str(name)).as_posix()


def describe(path, root, split):
    """Index fields of one video.

    Train is ``<class>/<subject>/<view>_<action>.mov``. Nothing is assumed
    about the test layout: only the view is read, when the name starts with it.
    """
    rel = Path(path).relative_to(root)
    view, _, action = rel.stem.partition("_")
    view = view.lower()
    if split == "train":
        if len(rel.parts) < 3:
            raise ValueError(f"Expected <class>/<subject>/<video>, got {rel}")
        label, subject = rel.parts[0].lower(), rel.parts[1]
    else:
        label, subject, action = "", "", ""
    return {"video": rel.as_posix(), "kelas": label, "subjek": subject,
            "sudut": view if view in VIEWS else "", "aksi": action.lower()}


def array_name(path, root):
    return "__".join(Path(path).relative_to(root).with_suffix("").parts) + ".npy"


def write_index(path, rows, extra=()):
    """Replace the index in one step, so a stopped run leaves the old one intact."""
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, [*INDEX_COLUMNS, *extra])
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def extract_arrays(root, out_dir, split, make_array, index_name, limit=0, extra=None, say=print):
    """Run ``make_array(path)`` for every video and save one .npy each.

    Finished files are kept, so a stopped run continues where it was. A video
    that fails is recorded in the index and does not stop the others. A limited
    run writes no index. Returns the index rows.
    """
    import numpy as np

    root, out_dir = Path(root), Path(out_dir)
    files = list_videos(root, limit)
    names = [array_name(p, root) for p in files]
    if len(set(names)) != len(names):
        raise ValueError("Two videos would share one output file (same name, other extension).")
    described = [describe(p, root, split) for p in files]
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, new, kept, failed = [], 0, 0, 0
    for number, (path, name, row) in enumerate(zip(files, names, described), 1):
        target = out_dir / name
        status, array = "ok", None
        try:
            if target.exists():
                array = np.load(target)
                kept += 1
            else:
                array = make_array(path)
                temporary = target.with_suffix(".tmp.npy")
                np.save(temporary, array)
                os.replace(temporary, target)
                new += 1
        except Exception as error:  # one bad video must not stop the rest
            status = f"gagal:{type(error).__name__}"
            failed += 1
            say(f"FAILED {row['video']}: {str(error)[:160]}")
        row = {**row, "status": status, "file_npy": name if status == "ok" else ""}
        if extra is not None:
            row.update(extra(array) if status == "ok" else {})
        rows.append(row)
        if number % 10 == 0 or number == len(files):
            say(f"  {number}/{len(files)} new={new} kept={kept} failed={failed}")
    if not limit:
        write_index(out_dir / index_name, rows, tuple(extra(None)) if extra else ())
    return rows
