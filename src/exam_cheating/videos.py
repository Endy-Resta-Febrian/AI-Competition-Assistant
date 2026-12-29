"""Video listing and the index files shared by all steps.

Only the standard library is imported here, because the pose step runs in its
own environment (``.venv_pose``).

A clip is a video file, or a folder of numbered pictures (a sequence).
"""
import csv
import os
import re
from pathlib import Path, PureWindowsPath

EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
PICTURES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIEWS = ("front", "side")
INDEX_COLUMNS = ["video", "kelas", "subjek", "sudut", "aksi", "status", "file_npy", "jenis"]
VIDEO, SEQUENCE = "video", "sequence"


def list_videos(root, limit=0):
    """All videos below ``root``; ``limit`` picks that many, spread evenly.

    Without any video, the folders that hold pictures are the clips.
    """
    root = Path(root)
    files, folders = [], []
    for folder, _, names in os.walk(root):
        kinds = [os.path.splitext(n)[1].lower() for n in names]
        files += [Path(folder) / n for n, kind in zip(names, kinds) if kind in EXTENSIONS]
        if Path(folder) != root and any(kind in PICTURES for kind in kinds):
            folders.append(Path(folder))
    files = sorted(files or folders)
    if not files:
        raise FileNotFoundError(f"No video or folder with pictures found in {root}")
    if limit and limit < len(files):
        files = [files[int(i * len(files) / limit)] for i in range(limit)]
    return files


def pictures(folder):
    """Pictures of a sequence in number order: 2.jpg comes before 10.jpg."""
    files = [p for p in Path(folder).iterdir() if p.suffix.lower() in PICTURES]
    return sorted(files, key=lambda p: [(int(t), "") if t.isdigit() else (-1, t.lower())
                                        for t in re.split(r"([0-9]+)", p.stem)])


def spread(count, wanted):
    """``wanted`` positions out of ``count``, each in the middle of its equal share."""
    return [int((i + 0.5) * count / wanted) for i in range(wanted)]


def video_key(name):
    """Same key for ``a\\b.MOV`` and ``a/b.MOV`` (indexes may come from Windows)."""
    return PureWindowsPath(str(name)).as_posix()


def describe(path, root, split):
    """Index fields of one video.

    Train is ``<class>/<subject>/<view>_<action>.mov``. Nothing is assumed
    about the test layout: only the view is read, when the name starts with it.
    """
    rel = Path(path).relative_to(root)
    is_video = rel.suffix.lower() in EXTENSIONS
    view, _, action = (rel.stem if is_video else rel.name).partition("_")
    view = view.lower()
    if split == "train":
        if len(rel.parts) < 3:
            raise ValueError(f"Expected <class>/<subject>/<video>, got {rel}")
        label, subject = rel.parts[0].lower(), rel.parts[1]
    else:
        label, subject, action = "", "", ""
    return {"video": rel.as_posix(), "kelas": label, "subjek": subject,
            "sudut": view if view in VIEWS else "", "aksi": action.lower(),
            "jenis": VIDEO if is_video else SEQUENCE}


def array_name(path, root):
    rel = Path(path).relative_to(root)
    if rel.suffix.lower() in EXTENSIONS:        # a folder name may contain a dot
        rel = rel.with_suffix("")
    return "__".join(rel.parts) + ".npy"


def write_index(path, rows, extra=()):
    """Replace the index in one step, so a stopped run leaves the old one intact."""
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, [*INDEX_COLUMNS, *extra])
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def default_workers():
    """Half of the CPU threads, at most 4: decoders use several threads themselves."""
    return max(1, min(4, (os.cpu_count() or 1) // 2))


def save_array(target, array):
    """Write ``array`` so that a stopped run never leaves half a file."""
    import numpy as np
    temporary = target.with_suffix(".tmp.npy")
    np.save(temporary, array)
    os.replace(temporary, target)


def _process(path, target, make_array, extra):
    """(status, extra fields, error message) of one video; runs in a worker."""
    import numpy as np
    try:
        if target.exists():
            array = np.load(target)
        else:
            array = make_array(path)
            save_array(target, array)
        return "ok", extra(array) if extra else {}, ""
    except Exception as error:  # one bad video must not stop the rest
        return f"gagal:{type(error).__name__}", {}, str(error)[:160]


def _results(jobs, make_array, extra, workers):
    """Yield (number, result) for every job, in the order in which they finish."""
    if workers <= 1 or len(jobs) <= 1:
        for number, path, target in jobs:
            yield number, _process(path, target, make_array, extra)
        return
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from concurrent.futures.process import BrokenProcessPool
    from multiprocessing import get_context
    # "spawn" everywhere, as on Windows: MediaPipe and OpenCV do not survive a fork.
    pool = ProcessPoolExecutor(min(workers, len(jobs)), get_context("spawn"))
    try:
        futures = {pool.submit(_process, path, target, make_array, extra): number for number, path, target in jobs}
        for future in as_completed(futures):
            yield futures[future], future.result()
    except BrokenProcessPool as error:
        raise RuntimeError("A worker process stopped, perhaps because memory ran out. Run the same command again "
                           "with --workers 1; finished videos are kept") from error
    finally:
        pool.shutdown(cancel_futures=True)


def extract_arrays(root, out_dir, split, make_array, index_name, limit=0, extra=None, say=print, workers=1):
    """Run ``make_array(path)`` for every video and save one .npy each.

    Finished files are kept, so a stopped run continues where it was. A video
    that fails is recorded in the index and does not stop the others. A limited
    run writes no index. Returns the index rows.

    With several ``workers`` the videos are divided over processes, so
    ``make_array`` and ``extra`` must be functions of a module.
    """
    root, out_dir = Path(root), Path(out_dir)
    files = list_videos(root, limit)
    names = [array_name(p, root) for p in files]
    if len(set(names)) != len(names):
        raise ValueError("Two videos would share one output file (same name, other extension).")
    rows = [describe(p, root, split) for p in files]
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(i, path, out_dir / name) for i, (path, name) in enumerate(zip(files, names))]
    ready = [job for job in jobs if job[2].exists()]
    waiting = [job for job in jobs if not job[2].exists()]
    done = new = kept = failed = 0
    for some, count in ((ready, 1), (waiting, workers)):        # finished files are only read
        for i, (status, fields, message) in _results(some, make_array, extra, count):
            done += 1
            if status != "ok":
                failed += 1
                say(f"FAILED {rows[i]['video']}: {message}")
            elif some is ready:
                kept += 1
            else:
                new += 1
            rows[i].update(status=status, file_npy=names[i] if status == "ok" else "", **fields)
            if done % 10 == 0 or done == len(files):
                say(f"  {done}/{len(files)} new={new} kept={kept} failed={failed}")
    if not limit:
        write_index(out_dir / index_name, rows, tuple(extra(None)) if extra else ())
    return rows
