"""Command line: python -m src.pretrained {models,extract,compare,predict}"""
import argparse
import sys

from src.pretrained.models import MODELS


def _extract(a):
    from src.pretrained.extract import run_extract
    if a.pretrained_policy != "allowed":
        raise ValueError("This uses a pretrained model. Check the competition rules, "
                         "then add --pretrained-policy allowed.")
    run_extract(a.images or a.videos, a.output, a.model, "images" if a.images else "videos",
                a.labeled, a.classes, a.group_from_folder, a.frames, a.weights, a.batch_size,
                a.workers, a.device)


def _compare(a):
    from src.pretrained.classify import run_compare
    run_compare(a.features, a.output, a.metric, a.positive, a.folds, a.repeats, a.seed)


def _predict(a):
    from src.pretrained.classify import run_predict
    run_predict(a.run, a.features, a.output, a.sample, a.label_values)


def _models(_):
    for name, m in MODELS.items():
        print(f"{name:<14}{m.kind:<7}{m.repo:<44}{m.license}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m src.pretrained", description=__doc__)
    steps = p.add_subparsers(dest="step", required=True)
    steps.add_parser("models", help="list the supported models").set_defaults(call=_models)
    e = steps.add_parser("extract", help="save one feature vector per image or video")
    source = e.add_mutually_exclusive_group(required=True)
    source.add_argument("--images", help="folder with images")
    source.add_argument("--videos", help="folder with videos, or with one folder of frames per video")
    e.add_argument("--model", required=True, choices=tuple(MODELS))
    e.add_argument("--output", required=True, help="new folder, or an interrupted run")
    e.add_argument("--labeled", action="store_true", help="the first folder level is the class (train)")
    e.add_argument("--classes", nargs="+", help="allowed class folders (default: all)")
    e.add_argument("--group-from-folder", action="store_true",
                   help="videos: <class>/<group>/<video>; a group stays in one fold")
    e.add_argument("--frames", type=int, default=16, help="frames per video")
    e.add_argument("--weights", help="local model folder, used without internet")
    e.add_argument("--pretrained-policy", default="unknown", choices=("allowed", "forbidden", "unknown"),
                   help="'allowed' only if the competition rules permit pretrained models")
    e.add_argument("--batch-size", type=int)
    e.add_argument("--workers", type=int, default=4)
    e.add_argument("--device", default="auto")
    e.set_defaults(call=_extract)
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
    sys.exit(main())
