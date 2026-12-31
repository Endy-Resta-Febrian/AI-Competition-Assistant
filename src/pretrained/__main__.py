"""Command line: python -m src.pretrained {models,fetch,allowed,extract,compare,predict}"""
import argparse
import sys

from src.pretrained.models import MODELS, TEXT_MODELS, load
from src.pretrained.store import (
    MODELS_DIR,
    add_permission_arguments,
    fetch,
    require_permission,
    save_permission,
)


def _labels(a):
    if a.labels:
        return {"file": a.labels, "id_column": a.id_column, "label_columns": a.label_column, "group_column": a.group_column}
    if a.id_column or a.label_column or a.group_column:
        raise ValueError("--id-column, --label-column and --group-column belong to --labels.")
    return None


def _extract(a):
    from src.pretrained.extract import run_extract
    permission = require_permission(MODELS[a.model].repo, a.pretrained_policy, a.policy,
                                    a.accept_conditions, a.models_dir)
    media = "images" if a.images else "videos" if a.videos else "audio"
    run_extract(a.images or a.videos or a.audio, a.output, a.model, media,
                a.labeled, a.classes, a.group_from_folder, a.windows if a.audio else a.frames, a.weights, a.batch_size,
                a.workers, a.device, loader=lambda name, weights: load(name, weights, a.models_dir), labels=_labels(a))
    save_permission(a.output, permission)


def _repo(name):
    known = {**MODELS, **TEXT_MODELS}
    return known[name].repo if name in known else name


def _fetch(a):
    fetch(_repo(a.model), a.models_dir, a.revision, a.execute, a.max_gb)


def _allowed(a):
    result = require_permission(_repo(a.model), policy=a.policy, accept_conditions=a.accept_conditions,
                                models_dir=a.models_dir)
    print(f"{result['status']}: {result['summary']}")


def _compare(a):
    from src.pretrained.classify import run_compare
    run_compare(a.features, a.output, a.metric, a.positive, a.folds, a.repeats, a.seed)


def _predict(a):
    from src.pretrained.classify import run_predict
    run_predict(a.run, a.features, a.output, a.sample, a.label_values)


def _models(_):
    for name, m in {**MODELS, **TEXT_MODELS}.items():
        print(f"{name:<16}{m.kind:<7}{m.repo:<44}{m.license}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m src.pretrained", description=__doc__)
    steps = p.add_subparsers(dest="step", required=True)
    steps.add_parser("models", help="list the supported models").set_defaults(call=_models)
    f = steps.add_parser("fetch", help="download one version of a model for use without internet")
    f.add_argument("--model", required=True, help="a name from 'models', or owner/name on the Hub")
    f.add_argument("--revision", help="40-character commit; default is the newest")
    f.add_argument("--execute", action="store_true", help="really download; without it only the plan is shown")
    f.add_argument("--max-gb", type=float, help="refuse a larger download")
    f.set_defaults(call=_fetch)
    r = steps.add_parser("allowed", help="check a fetched model against the competition policy file")
    r.add_argument("--model", required=True)
    r.add_argument("--policy", required=True)
    r.add_argument("--accept-conditions", action="store_true")
    r.set_defaults(call=_allowed)
    e = steps.add_parser("extract", help="save one feature vector per image, video or sound file")
    source = e.add_mutually_exclusive_group(required=True)
    source.add_argument("--images", help="folder with images")
    source.add_argument("--videos", help="folder with videos, or with one folder of frames per video")
    source.add_argument("--audio", help="folder with sound files")
    e.add_argument("--model", required=True, choices=tuple(MODELS))
    e.add_argument("--output", required=True, help="new folder, or an interrupted run")
    e.add_argument("--labeled", action="store_true", help="the first folder level is the class (train)")
    e.add_argument("--labels", help="CSV file with an id and a label per item, instead of class folders (train)")
    e.add_argument("--id-column", help="--labels: column with the file names (default: found by itself)")
    e.add_argument("--label-column", nargs="+",
                   help="--labels: column with the class, or the 0/1 columns of all classes (default: the only other column)")
    e.add_argument("--group-column", help="--labels: person, patient or scene; a group stays in one fold")
    e.add_argument("--classes", nargs="+", help="allowed classes (default: all)")
    e.add_argument("--group-from-folder", action="store_true",
                   help="videos and audio: <class>/<group>/<file>; a group stays in one fold")
    e.add_argument("--frames", type=int, default=16, help="frames per video")
    e.add_argument("--windows", type=int, default=6, help="audio: most windows heard per file")
    e.add_argument("--weights", help="local model folder, used without internet")
    add_permission_arguments(e)
    e.add_argument("--batch-size", type=int)
    e.add_argument("--workers", type=int, default=4)
    e.add_argument("--device", default="auto")
    e.set_defaults(call=_extract)
    for s in (f, r, e):
        s.add_argument("--models-dir", default=MODELS_DIR, help="folder of the fetched models")
    c = steps.add_parser("compare", help="score feature sets on the same folds and keep the best")
    c.add_argument("--features", nargs="+", required=True, help="output folders of extract (train)")
    c.add_argument("--output", required=True, help="new folder")
    c.add_argument("--metric", default="macro_f1", choices=("macro_f1", "accuracy", "f1"))
    c.add_argument("--positive", help="class of the metric f1")
    c.add_argument("--folds", type=int, default=5)
    c.add_argument("--repeats", type=int, help="default 3 for less than 2000 items, else 1")
    c.add_argument("--seed", type=int, default=42)
    c.set_defaults(call=_compare)
    q = steps.add_parser("predict", help="write a submission")
    q.add_argument("--run", required=True, help="output folder of compare")
    q.add_argument("--features", nargs="+", required=True, help="output folders of extract (test)")
    q.add_argument("--output", required=True, help="new CSV file")
    q.add_argument("--sample", help="sample submission of the organizers")
    q.add_argument("--label-values", nargs="+", help="values to write, in alphabetical class order")
    q.set_defaults(call=_predict)
    a = p.parse_args(argv)
    try:
        a.call(a)
    except (ValueError, OSError, RuntimeError, ImportError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    from src.run_log import tracker
    sys.exit(tracker.run("src.pretrained", main))
