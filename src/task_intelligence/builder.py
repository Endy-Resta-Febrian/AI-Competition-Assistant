"""Generic multi-table feature builder (Phase 19.4).

Executes the join plan from ``schema.join_plan``: lookup tables are left
merged (many-to-one, never adds rows), child tables are aggregated per main
id (row count, numeric mean/sum/max/min/std/last, id nunique, top-level
category counts, first/last category). Child files are read in chunks and
only rows whose id is in the main table are kept, so a 450 MB file never sits
in memory whole. The result has exactly one row per main id, in the order of
the main table.
"""

from pathlib import Path

import numpy as np
import pandas as pd


from src.task_intelligence.pipeline_core import (BLOCK_IDS, CHUNK_ROWS, MAX_CAT_LEVELS, aggregate_blocks,  # noqa: F401
                                                 aggregate_child, build_frame, category_levels, read_filtered)


def config_from_datamap(dm, plan, target_column=None):
    """Plain dictionary (JSON friendly, relative paths) that ``pipeline_core`` and the notebook run from."""
    root = Path(dm.root)
    tables = {}
    for t in dm.tables:
        try:
            rel = Path(t.path).resolve().relative_to(root.resolve()).as_posix()
        except ValueError:
            rel = str(t.path)
        tables.setdefault(t.name, {})[t.split] = rel
    fks = [r.child_column for r in dm.relations if r.child_table == dm.main_table]
    return {"data_dir": str(root), "main_table": dm.main_table, "id_column": dm.id_column,
            "target_column": target_column or (dm.target_columns[0] if dm.target_columns else ""),
            "tables": tables, "plan": plan, "fk_columns": fks, "submission_file": dm.submission_file}


def build_features(dm, plan, split="train", nrows=None, chunk_rows=CHUNK_ROWS, block_ids=BLOCK_IDS,
                   levels=None, progress=None):
    """Return (frame, report). ``levels`` (from a train run) keeps test category columns aligned."""
    return build_frame(config_from_datamap(dm, plan), split, nrows=nrows, levels=levels, chunk_rows=chunk_rows,
                       block_ids=block_ids, progress=progress)


def align_test(train_frame, test_frame, target_columns=()):
    """Same columns (minus targets) in the same order; missing count columns become 0."""
    cols = [c for c in train_frame.columns if c not in set(target_columns)]
    out = test_frame.reindex(columns=cols)
    for c in cols:
        if "=" in c and out[c].isna().all():
            out[c] = 0
    return out


def save_frame(frame, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".parquet":
        frame.to_parquet(path, index=False)
    elif path.suffix in (".pkl", ".pickle"):
        frame.to_pickle(path)
    else:
        frame.to_csv(path, index=False)
    return str(path)
