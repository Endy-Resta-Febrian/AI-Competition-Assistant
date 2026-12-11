"""Run comparison, repeats with other seeds, best-run selection (Stage 13, Phase 13.5).

Reads the run folders of Phase 13.1 / 13.3 / 13.4 (``run_spec.json``,
``run_metadata.json``, ``validation_summary.json``), nothing else. No
training, no network, standard library only.

* ``collect_runs``    one record per run folder, with the reason when a
  run cannot be compared (not COMPLETED, no validation summary, the
  summary changed after it was scored, a broken run folder);
* ``compare_runs``    only runs that are truly comparable (same task,
  modality, dataset manifest SHA-256 and primary metric) are compared.
  Runs that differ only in their seed form one *configuration*; each
  configuration is scored by the mean over its seeds, with the standard
  deviation, and ranked by the metric's direction;
* ``select_best``     the best configuration, how sure that is (a gap
  smaller than the seed noise is "within noise", one run per
  configuration is "single run"), and a representative run (the median
  seed, not the luckiest one);
* ``plan_repeats``    spec files (and optionally PLANNED run folders)
  for more seeds of a run;
* ``write_comparison`` writes ``comparison.json``, ``best_run.json``,
  ``comparison.md`` and ``comparison_evidence.csv`` (one row per
  configuration and metric: the file format that Stage 11 reads with its
  evidence option).

Only the validation split is used. If a compared run has a scored test
split, that is a warning: the test result must not decide anything.
"""

import copy
import csv
import hashlib
import io
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path

from src.shared_training import contract

PHASE_13_5 = "13.5"
COMPARISON_SCHEMA = "aica-run-comparison/1"
BEST_SCHEMA = "aica-best-run/1"
FILES = ("comparison.json", "best_run.json", "comparison.md", "comparison_evidence.csv")
MAX_FOLDERS = 5000
MAX_SEEDS = 50


class ComparisonError(ValueError):
    """The comparison or the repeat request is invalid."""


def _now():
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _read_json(path):
    try:
        data = json.loads(Path(path).read_bytes().decode("utf-8-sig"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def config_identity(spec):
    """SHA-256 of a spec without its name and seed: runs with the same identity are repeats."""
    plain = copy.deepcopy(spec)
    plain.pop("run_name", None)
    if isinstance(plain.get("splits"), dict):
        plain["splits"].pop("seed", None)
    return contract.canonical_sha(plain)


def collect_runs(runs_root):
    """Scan ``runs_root`` for run folders. Returns the records; every record has ``excluded`` (reason or None)."""
    root = Path(runs_root)
    if not root.is_dir():
        raise ComparisonError(f"runs folder not found: {root}")
    records, seen = [], 0
    for current, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        if contract.SPEC_FILE not in files:
            continue
        seen += 1
        if seen > MAX_FOLDERS:
            raise ComparisonError(f"more than {MAX_FOLDERS} run folders")
        folder = Path(current)
        dirs[:] = []                                           # a run folder holds no runs
        wrapper = _read_json(folder / contract.SPEC_FILE)
        meta = _read_json(folder / contract.METADATA_FILE)
        if not wrapper or not isinstance(wrapper.get("spec"), dict) or not meta:
            records.append({"folder": str(folder), "run_name": folder.name, "excluded": "not a valid run folder"})
            continue
        spec = wrapper["spec"]
        record = {"folder": str(folder), "run_name": spec.get("run_name"), "model_id": meta.get("model_id"),
                  "seed": meta.get("seed"), "status": meta.get("status"), "task_type": spec.get("task_type"),
                  "modality": spec.get("modality"), "dataset": meta.get("dataset"),
                  "manifest_sha256": meta.get("manifest_sha256"), "pretrained": meta.get("pretrained"),
                  "config_sha": config_identity(spec), "primary_name": (spec.get("metrics") or {}).get("primary"),
                  "primary": None, "metrics": {}, "test_evaluated": bool(meta.get("test_evaluated")),
                  "training_seconds": meta.get("training_seconds"), "excluded": None}
        problems = contract.check_run_folder(folder)
        summary_path = folder / "validation_summary.json"
        if problems:
            record["excluded"] = "run folder check failed: " + problems[0]
        elif meta.get("status") != "COMPLETED":
            record["excluded"] = f"status is {meta.get('status')}, not COMPLETED"
        elif not summary_path.is_file():
            record["excluded"] = "no validation_summary.json"
        else:
            recorded = ((meta.get("evaluations") or {}).get("validation") or {}).get("summary_sha256")
            summary = _read_json(summary_path)
            if recorded and _sha256(summary_path) != recorded:
                record["excluded"] = "validation_summary.json changed after it was scored"
            elif not summary or not isinstance(summary.get("metrics"), dict):
                record["excluded"] = "validation_summary.json is not a summary"
            elif not isinstance(summary.get("primary"), dict) or summary["primary"].get("name") != record["primary_name"]:
                record["excluded"] = "the summary has no value for the spec's primary metric"
            else:
                record["metrics"] = {k: float(v) for k, v in summary["metrics"].items()
                                     if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)}
                record["primary"] = float(summary["primary"]["value"])
        records.append(record)
    return records


def _stats(values):
    n = len(values)
    mean = sum(values) / n
    std = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1)) if n >= 2 else None
    return {"n": n, "mean": mean, "std": std, "min": min(values), "max": max(values)}


def compare_runs(records, dataset=None, modality=None, task=None, metric=None):
    """Compare comparable runs. Returns the comparison dict (nothing is written)."""
    warnings, excluded = [], []
    usable = []
    for record in records:
        reason = record.get("excluded")
        if reason:
            excluded.append({"folder": record["folder"], "run_name": record.get("run_name"), "reason": reason})
            continue
        if dataset and record["dataset"] != dataset:
            continue
        if modality and record["modality"] != modality:
            continue
        if task and record["task_type"] != task:
            continue
        if metric and record["primary_name"] != metric:
            continue
        usable.append(record)
    if not usable:
        return {"schema": COMPARISON_SCHEMA, "phase": PHASE_13_5, "created_at": _now(), "key": None, "groups": [],
                "excluded": excluded, "other_comparisons": [], "warnings": ["no comparable run found"],
                "best": None}
    keys = {}
    for record in usable:
        key = (record["task_type"], record["modality"], record["dataset"], record["manifest_sha256"],
               record["primary_name"])
        keys.setdefault(key, []).append(record)
    ordered = sorted(keys, key=lambda k: (-len(keys[k]), str(k)))
    key = ordered[0]
    others = [{"task_type": k[0], "modality": k[1], "dataset": k[2], "primary_metric": k[4], "runs": len(keys[k])}
              for k in ordered[1:]]
    if others:
        warnings.append(f"{len(others)} other comparison group(s) exist (different task, dataset data, or primary "
                        "metric); only the largest is compared: use --dataset / --task / --metric to choose")
    runs = keys[key]
    name = key[4]
    lower = contract.direction(name) == "lower"
    by_config = {}
    for record in runs:
        by_config.setdefault(record["config_sha"], []).append(record)
    groups = []
    for config_sha, members in by_config.items():
        seeds = [m["seed"] for m in members]
        if len(set(seeds)) != len(seeds):
            warnings.append(f"configuration {config_sha[:8]} has two runs with the same seed; both are counted")
        common = set.intersection(*(set(m["metrics"]) for m in members))
        stats = _stats([m["primary"] for m in members])
        spec = _read_json(Path(members[0]["folder"]) / contract.SPEC_FILE)["spec"]
        ordered_members = sorted(members, key=lambda m: (m["primary"], str(m["seed"])))
        representative = ordered_members[(len(ordered_members) - 1) // 2]
        groups.append({
            "config_sha": config_sha, "model": spec["model"].get("key") or spec["model"].get("name")
            or members[0]["model_id"], "model_id": members[0]["model_id"], "pretrained": members[0]["pretrained"],
            "training": {k: spec["training"].get(k) for k in ("max_epochs", "batch_size", "learning_rate",
                                                              "weight_decay")},
            "primary": stats, "seeds": sorted(s for s in seeds if s is not None),
            "values": {str(m["seed"]): m["primary"] for m in sorted(members, key=lambda m: str(m["seed"]))},
            "metrics_mean": {k: sum(m["metrics"][k] for m in members) / len(members) for k in sorted(common)},
            "representative_run": representative["folder"],
            "runs": sorted(m["folder"] for m in members),
            "test_scored": [m["folder"] for m in members if m["test_evaluated"]],
            "training_seconds_mean": (sum(m["training_seconds"] for m in members) / len(members)
                                      if all(isinstance(m["training_seconds"], (int, float)) for m in members)
                                      else None),
        })
    groups.sort(key=lambda g: (g["primary"]["mean"] if lower else -g["primary"]["mean"], g["config_sha"]))
    for rank, group in enumerate(groups, start=1):
        group["rank"] = rank
    result = {"schema": COMPARISON_SCHEMA, "phase": PHASE_13_5, "created_at": _now(),
              "key": {"task_type": key[0], "modality": key[1], "dataset": key[2], "manifest_sha256": key[3],
                      "primary_metric": name, "direction": "lower" if lower else "higher"},
              "groups": groups, "excluded": excluded, "other_comparisons": others, "warnings": warnings,
              "best": None}
    result["best"] = select_best(result)
    for group in groups:
        if group["test_scored"]:
            warnings.append(f"the test split was already scored for {len(group['test_scored'])} run(s) of rank "
                            f"{group['rank']}: its test result must not decide the choice")
    return result


def select_best(comparison):
    """Pick the best configuration of a comparison and say how sure that is."""
    groups = comparison["groups"]
    if not groups:
        return None
    best = groups[0]
    second = groups[1] if len(groups) > 1 else None
    reasons = [f"best mean {comparison['key']['primary_metric']} = {best['primary']['mean']:.6g} over "
               f"{best['primary']['n']} run(s)"]
    if second is None:
        confidence = "only_one_configuration"
        reasons.append("only one configuration was compared")
    else:
        gap = abs(best["primary"]["mean"] - second["primary"]["mean"])
        stds = [g["primary"]["std"] for g in (best, second)]
        if None in stds:
            confidence = "single_run"
            reasons.append("a configuration has one run only, so the seed noise is unknown: repeat it with other "
                           "seeds before trusting the order")
        elif gap > stds[0] + stds[1]:
            confidence = "separated"
            reasons.append(f"the gap to the next configuration ({gap:.6g}) is larger than the seed noise "
                           f"({stds[0] + stds[1]:.6g})")
        else:
            confidence = "within_noise"
            reasons.append(f"the gap to the next configuration ({gap:.6g}) is not larger than the seed noise "
                           f"({stds[0] + stds[1]:.6g}): the order may change with other seeds")
    return {"schema": BEST_SCHEMA, "config_sha": best["config_sha"], "model": best["model"],
            "model_id": best["model_id"], "pretrained": best["pretrained"], "mean": best["primary"]["mean"],
            "std": best["primary"]["std"], "runs": best["primary"]["n"], "confidence": confidence,
            "representative_run": best["representative_run"], "reasons": reasons,
            "selected_on": "validation split only",
            "next_step": "score the test split once for the representative run (needs use_test and "
                         "final_test_acknowledged in its spec), then report"}


def plan_repeats(run_folder, seeds, output_dir=None, runs_root=None, models_dir=None, base_dir=None):
    """Specs for more seeds of a run. With ``runs_root`` the PLANNED run folders are created too."""
    seeds = list(seeds)
    if not seeds or len(seeds) > MAX_SEEDS:
        raise ComparisonError(f"give 1 to {MAX_SEEDS} seeds")
    if any(isinstance(s, bool) or not isinstance(s, int) or s < 0 for s in seeds) or len(set(seeds)) != len(seeds):
        raise ComparisonError("seeds must be different whole numbers from 0")
    folder = Path(run_folder)
    wrapper = _read_json(folder / contract.SPEC_FILE)
    if not wrapper or not isinstance(wrapper.get("spec"), dict):
        raise ComparisonError(f"{folder} is not a run folder")
    problems = contract.check_run_folder(folder)
    if problems:
        raise ComparisonError("the run folder is not valid: " + "; ".join(problems))
    base = wrapper["spec"]
    taken = set()
    if runs_root and Path(runs_root).is_dir():
        for record in collect_runs(runs_root):
            if record.get("config_sha") == config_identity(base):
                taken.add(record.get("seed"))
    taken.add(base["splits"].get("seed"))
    clash = sorted(set(seeds) & taken)
    if clash:
        raise ComparisonError(f"seed(s) already used by this configuration: {', '.join(map(str, clash))}")
    stem = str(base["run_name"]).split("_s")[0] if "_s" in str(base["run_name"]) else str(base["run_name"])
    specs = []
    for seed in seeds:
        spec = copy.deepcopy(base)
        spec["splits"]["seed"] = seed
        spec["run_name"] = f"{stem}_s{seed}"
        if not contract.NAME_RE.match(spec["run_name"]):
            raise ComparisonError(f"run name {spec['run_name']!r} is not valid (1-64 characters)")
        result = contract.validate_spec(spec, models_dir, base_dir)
        if not result["ok"]:
            failed = [c for c in result["checks"] if c["status"] == "FAIL"]
            raise ComparisonError("the repeat spec is invalid: " + "; ".join(f"{c['check']}: {c['detail']}"
                                                                           for c in failed))
        specs.append(spec)
    created = []
    if output_dir is not None:
        out = Path(output_dir)
        if out.exists() and (not out.is_dir() or any(out.iterdir())):
            raise ComparisonError(f"output folder must be new or empty: {out}")
        out.mkdir(parents=True, exist_ok=True)
        for spec in specs:
            (out / f"{spec['run_name']}.json").write_bytes(
                (json.dumps(spec, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    if runs_root is not None:
        for spec in specs:
            created.append(contract.init_run(spec, runs_root, models_dir, base_dir=base_dir)["folder"])
    return {"seeds": seeds, "specs": specs, "spec_files": ([str(Path(output_dir) / f"{s['run_name']}.json")
                                                             for s in specs] if output_dir else []),
            "run_folders": created, "note": "the seed changes the training randomness; with a fixed split manifest "
                                            "the data split stays the same"}


def evidence_text(comparison):
    """CSV for Stage 11's evidence option: one row per configuration and metric (the mean over its seeds)."""
    key = comparison["key"]
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["model", "metric", "value", "split", "dataset", "pretrained", "training_seconds"])
    for group in comparison["groups"]:
        metrics = dict(group["metrics_mean"])
        metrics[key["primary_metric"]] = group["primary"]["mean"]
        for name in sorted(metrics):
            seconds = group["training_seconds_mean"]
            writer.writerow([group["model_id"], name, repr(float(metrics[name])), "validation", key["dataset"] or "",
                             "" if group["pretrained"] is None else str(bool(group["pretrained"])).lower(),
                             "" if seconds is None else repr(float(seconds))])
    return buffer.getvalue()


def comparison_markdown(comparison):
    key = comparison["key"]
    if not key:
        return "# Run comparison\n\nNo comparable run found.\n"
    lines = ["# Run comparison", "",
             f"Task `{key['task_type']}`, modality `{key['modality']}`, dataset `{key['dataset']}`, primary metric "
             f"`{key['primary_metric']}` ({key['direction']} is better). Validation split only.", "",
             "| Rank | Model | Runs | Mean | Std | Min | Max |", "|---|---|---|---|---|---|---|"]
    for g in comparison["groups"]:
        p = g["primary"]
        std = "n/a" if p["std"] is None else f"{p['std']:.4g}"
        lines.append(f"| {g['rank']} | {g['model']} | {p['n']} | {p['mean']:.5g} | {std} | {p['min']:.5g} | "
                     f"{p['max']:.5g} |")
    best = comparison["best"]
    if best:
        lines += ["", f"Best: **{best['model']}** ({best['confidence']}).", ""] + [f"- {r}" for r in best["reasons"]]
        lines += ["", f"Representative run: `{best['representative_run']}`", f"Next: {best['next_step']}"]
    if comparison["excluded"]:
        lines += ["", "Not compared:"] + [f"- {e['run_name']}: {e['reason']}" for e in comparison["excluded"][:20]]
    if comparison["warnings"]:
        lines += ["", "Warnings:"] + [f"- {w}" for w in comparison["warnings"]]
    return "\n".join(lines) + "\n"


def write_comparison(comparison, output_dir):
    """Write the four files into a new or empty folder. Returns their paths."""
    if not comparison["groups"]:
        raise ComparisonError("nothing to write: no comparable run")
    out = Path(output_dir)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ComparisonError(f"output folder must be new or empty: {out}")
    out.mkdir(parents=True, exist_ok=True)
    texts = {
        "comparison.json": json.dumps(comparison, indent=2, ensure_ascii=False, default=str) + "\n",
        "best_run.json": json.dumps(comparison["best"], indent=2, ensure_ascii=False) + "\n",
        "comparison.md": comparison_markdown(comparison),
        "comparison_evidence.csv": evidence_text(comparison),
    }
    for name, text in texts.items():
        (out / name).write_bytes(text.encode("utf-8"))
    return [str(out / name) for name in FILES]
