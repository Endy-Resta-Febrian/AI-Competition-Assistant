"""Phase 18.2: dataset and competition views for the UI (read only).

Datasets come from ONE data folder (default ``<repo>/data``). A file is only
shown if the Phase 17.5 discovery found it under that folder, so a request can
never name a path outside it. Only column names, counts and checks are shown,
never a cell value. Competition files are read from ``config/competitions``.
"""

import glob
import json
import os

from src.cross_testing import sweep as sw
from src.ui.state import UiError

COMPETITION_KEYS = ("task_type", "target_column", "id_column", "evaluation_metric", "metric_direction",
                    "audit_fraction", "prediction_column")


def resolve_data_dir(repo_root, data_dir=None):
    root = os.path.abspath(repo_root)
    path = os.path.abspath(data_dir) if data_dir else os.path.join(root, "data")
    if not os.path.isdir(path):
        raise UiError("data folder not found")
    return path


def list_datasets(data_dir):
    """CSV files under the data folder: relative path and size (reads only, no file is parsed)."""
    try:
        paths, skipped, truncated = sw.discover(data_dir)
    except sw.SweepError as error:
        raise UiError(str(error))
    files = [{"path": rel, "bytes": os.path.getsize(os.path.join(data_dir, *rel.split("/")))} for rel in paths]
    return {"data_dir": "<data>", "files": files, "skipped_links": skipped, "truncated": truncated}


def dataset_detail(data_dir, rel):
    """Inspect one discovered CSV. Returns None when it is not one of the discovered files."""
    listing = list_datasets(data_dir)
    if rel not in {f["path"] for f in listing["files"]}:
        return None
    return sw.inspect_table(data_dir, rel)


def sweep_report(data_dir):
    try:
        return sw.sweep_datasets(data_dir)
    except sw.SweepError as error:
        raise UiError(str(error))


def list_competitions(repo_root):
    folder = os.path.join(os.path.abspath(repo_root), "config", "competitions")
    out = []
    for path in sorted(glob.glob(os.path.join(folder, "*.json"))):
        name = os.path.basename(path)
        if "backup" in name.lower():
            continue
        item = {"file": name}
        try:
            with open(path, encoding="utf-8-sig") as fh:
                data = json.load(fh)
            if not isinstance(data, dict):
                raise ValueError("not an object")
        except (OSError, ValueError) as error:
            item["error"] = f"cannot read: {type(error).__name__}"
            out.append(item)
            continue
        item["name"] = str(data.get("name", ""))
        item["description"] = str(data.get("description", ""))[:400]
        for key in COMPETITION_KEYS:
            if key in data:
                item[key] = data[key]
        item["constraints"] = len(data["constraints"]) if isinstance(data.get("constraints"), list) else 0
        item["issues"] = len(data["issues"]) if isinstance(data.get("issues"), list) else 0
        out.append(item)
    return {"competitions": out}
