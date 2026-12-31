"""Labels from a CSV file of the organizers instead of class folders.

The file names one item per row: ``id,label`` with ``img_1.jpg``, ``img_1`` or
``folder/img_1.jpg``. A file with one 0/1 column per class also works.
"""
from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

MAX_CLASSES = 1000


def read_table(path):
    """(columns, rows as text) of a comma, semicolon or tab separated file."""
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        first = handle.readline()
        handle.seek(0)
        reader = csv.DictReader(handle, delimiter=max(",;\t", key=first.count))
        names = [n.strip() for n in reader.fieldnames or ()]
        reader.fieldnames = names
        rows = [{n: (r.get(n) or "").strip() for n in names} for r in reader]
    if len(names) < 2 or not rows:
        raise ValueError(f"{path} needs a header, an id column and a label column.")
    if len(set(names)) != len(names):
        raise ValueError(f"{path} has two columns with the same name: {names}")
    return names, rows


def _known_names(paths, root):
    """{name without case: path}; None when two items share the name."""
    known = {}
    for path in paths:
        inside = path.relative_to(root)
        for key in {str(k).replace("\\", "/").lower() for k in
                    (inside.as_posix(), inside.with_suffix("").as_posix(), path.name, path.stem)}:
            known[key] = path if known.get(key, path) == path else None
    return known


def _find(value, known):
    """The item that a cell names, None when several do, or "" when none does."""
    parts = value.replace("\\", "/").removeprefix("./").lower().split("/")
    for start in range(len(parts)):         # "train/a/1.jpg" also when the folder train is the root
        found = known.get("/".join(parts[start:]), "")
        if found != "":
            return found
    return ""


def _pick(name, names, what):
    if name not in names:
        raise ValueError(f"{what} {name} is not in the labels file; its columns: {names}")
    return name


def _label_reader(names, rows, wanted):
    """A function that gives the class of a row, and the columns it reads."""
    if len(wanted) == 1:
        return lambda r: r[wanted[0]]
    if len(wanted) > 1 and all(r[n] in ("0", "1", "0.0", "1.0") for r in rows for n in wanted):
        if any(sum(float(r[n]) for n in wanted) != 1 for r in rows):
            raise ValueError("Every item needs exactly one class; some rows of the labels file have none or several.")
        return lambda r: next(n for n in wanted if float(r[n]) == 1)
    raise ValueError(f"Name the label column with --label-column; the choices are {wanted or names}")


def apply_labels(paths, root, file, id_column=None, label_columns=None, group_column=None, classes=None, log=print):
    """(items with a label, rows for items.csv) in the order of ``paths``."""
    names, table = read_table(file)
    known = _known_names(paths, root)
    for column, what in ((group_column, "--group-column"), *((c, "--label-column") for c in label_columns or ())):
        if column:
            _pick(column, names, what)
    if id_column is None:
        free = [n for n in names if n not in (group_column, *(label_columns or ()))]
        hits = {n: sum(_find(r[n], known) != "" for r in table[:2000] if r[n]) for n in free}
        id_column = max(free, key=hits.get, default=None)
        if id_column is None or not hits[id_column]:
            raise ValueError(f"No column of {file} names the items in {root}. First item: "
                             f"{paths[0].relative_to(root).as_posix()}, first row: {table[0]}")
    _pick(id_column, names, "--id-column")
    wanted = label_columns or [n for n in names if n not in (id_column, group_column)]
    label_of = _label_reader(names, table, wanted)
    allowed = {c.lower(): c for c in classes or ()}

    found, absent, empty = {}, 0, 0
    for row in table:
        path = _find(row[id_column], known) if row[id_column] else ""
        if path is None:
            raise ValueError(f"{row[id_column]} fits several items; the labels file has to name the folder too.")
        if path == "":
            absent += 1
            continue
        label = label_of(row)
        if not label:
            empty += 1
            continue
        if allowed and label.lower() not in allowed:
            raise ValueError(f"Label {label} of {row[id_column]} is not one of the classes {classes}.")
        group = row[group_column] if group_column else ""
        if group_column and not group:
            raise ValueError(f"{row[id_column]} has no value in the group column {group_column}.")
        new = (allowed.get(label.lower(), label), group)
        if found.setdefault(path, new) != new:
            raise ValueError(f"{row[id_column]} has two different labels: {found[path][0]} and {new[0]}")
    if not found:
        raise ValueError(f"No row of {file} has a label for an item in {root}.")
    count = Counter(label for label, _ in found.values())
    if len(count) > min(MAX_CLASSES, max(2, len(found) // 2)):
        raise ValueError(f"Column {', '.join(wanted)} has {len(count)} different values for {len(found)} items, so it is not "
                         "a class. Name the right one with --label-column.")
    kept = [p for p in paths if p in found]
    log(f"Labels: {', '.join(wanted)} by {id_column}, {len(kept)} items in {len(count)} classes")
    for number, text in ((len(paths) - len(kept), "items have no label and are left out"),
                         (absent, "rows of the labels file name no item in the folder"), (empty, "rows have an empty label")):
        if number:
            log(f"WARNING: {number} {text}")
    return kept, [{"item": p.relative_to(root).as_posix(), "label": found[p][0], "group": found[p][1]} for p in kept]
