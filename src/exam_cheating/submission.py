"""Submission file from predictions, in the order and format of the sample when given."""
from pathlib import Path, PurePosixPath

import pandas as pd

from src.exam_cheating.model import NEGATIVE, POSITIVE
from src.exam_cheating.videos import video_key


def match_ids(ids, videos):
    """Video of every sample id: by path, path without extension, file name or stem."""
    forms = (lambda v: v, lambda v: str(PurePosixPath(v).with_suffix("")),
             lambda v: PurePosixPath(v).name, lambda v: PurePosixPath(v).stem)
    wanted = [video_key(i).lower() for i in ids]
    for form in forms:
        table = {}
        for v in videos:
            table.setdefault(form(v).lower(), []).append(v)
        if all(len(table.get(w, [])) == 1 for w in wanted):
            return [table[w][0] for w in wanted]
    names = {f(v).lower() for v in videos for f in forms}
    missing = [i for i, w in zip(ids, wanted) if w not in names]
    if missing:
        raise ValueError(f"{len(missing)} sample id(s) match no video, first: {missing[0]}")
    raise ValueError("The sample ids do not identify the videos uniquely")


def build(videos, labels, sample=None, label_map=None, id_column="video", label_column="label"):
    """Submission table. ``sample`` is the path of the organizers' sample file."""
    by_video = dict(zip(videos, labels))
    values = label_map or {POSITIVE: POSITIVE, NEGATIVE: NEGATIVE}
    if sample is None:
        rows = [(PurePosixPath(v).name, values[by_video[v]]) for v in videos]
        if len({r[0] for r in rows}) != len(rows):
            rows = [(v, values[by_video[v]]) for v in videos]
        return pd.DataFrame(rows, columns=[id_column, label_column])
    table = pd.read_csv(sample, dtype=str, keep_default_na=False)
    if table.shape[1] != 2:
        raise ValueError(f"The sample needs two columns (id, label), found {list(table.columns)}")
    ids, target = table.columns
    if table[ids].duplicated().any():
        raise ValueError("The sample lists an id twice")
    shown = {v.strip() for v in table[target]} - {""}
    if label_map is None and shown and not shown <= set(values.values()):
        raise ValueError(f"The sample uses labels {sorted(shown)[:5]}; give --labels cheat=...,normal=...")
    table[target] = [values[by_video[v]] for v in match_ids(table[ids], list(videos))]
    return table


def parse_labels(text):
    """``cheat=1,normal=0`` to a dictionary."""
    pairs = dict(p.split("=", 1) for p in text.split(",") if "=" in p)
    pairs = {k.strip().lower(): v.strip() for k, v in pairs.items()}
    if set(pairs) != {POSITIVE, NEGATIVE} or len(set(pairs.values())) != 2:
        raise ValueError("--labels must look like cheat=1,normal=0")
    return pairs


def save(table, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as handle:    # never overwrite
        table.to_csv(handle, index=False)
