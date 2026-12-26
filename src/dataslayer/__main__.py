"""Command line: python -m src.dataslayer {frames,pose,clip,train,predict}"""
import argparse
import sys
from pathlib import Path

from src.dataslayer.videos import SEQUENCE, default_workers

WORK = "data/processed"
UNLIKE_TRAIN = 0.10     # warn above this share of test values outside the training range


def folder(work, step, split):
    name = {"frames": "dataslayer_frames", "pose": "dataslayer_pose_rapat", "clip": "dataslayer_clip"}[step]
    return Path(work) / (name if split == "train" else f"{name}_{split}")


def _extract(args):
    out = folder(args.work, args.step, args.split)
    if args.step == "clip":
        from src.dataslayer import clip
        count = clip.extract(folder(args.work, "frames", args.split), out)
        print(f"Embeddings of {count} videos: {out}")
        return 0
    options = {"workers": args.workers or default_workers()}
    if args.step == "pose":
        from src.dataslayer import pose as step
        options["frames_dir"] = folder(args.work, "frames", args.split)
    else:
        from src.dataslayer import frames as step
    rows = step.extract(args.root, out, args.split, args.limit, **options)
    failed = sum(r["status"] != "ok" for r in rows)
    print(f"{len(rows) - failed} of {len(rows)} videos ready, {failed} failed: {out}")
    return 3 if failed else 0


def _tables(args, split, blocks, by_clip):
    from src.dataslayer.features import load_table
    steps = {"motion": "frames", "pose": "pose", "clip": "clip"}
    chosen = {f"{steps[b]}_dir": folder(args.work, steps[b], split) for b in blocks}
    return load_table(**chosen, by_clip=by_clip)


def _train(args):
    from src.dataslayer import clip, frames, model, pose
    index = {"motion": ("frames", frames.INDEX), "pose": ("pose", pose.INDEX), "clip": ("clip", clip.INDEX)}
    blocks = [b for b, (step, name) in index.items() if (folder(args.work, step, "train") / name).is_file()]
    if not blocks:
        raise FileNotFoundError(f"No extracted features in {args.work}; run frames and pose first")
    print("Feature blocks found: " + ", ".join(blocks))
    videos, features = _tables(args, "train", blocks, args.for_sequences)
    meta = model.train(videos, features, args.output, args.metric, by_clip=args.for_sequences)
    print("\n" + model.report_text(meta))
    print(f"Model: {args.output}")
    return 0


def _predict(args):
    from src.dataslayer import model, submission
    if Path(args.output).exists():
        raise FileExistsError(f"{args.output} exists; choose a new name")
    labels_map = submission.parse_labels(args.labels) if args.labels else None
    fitted, meta = model.load_model(args.model)
    by_clip = meta.get("by_clip", False)
    videos, features = _tables(args, "test", meta["blocks"], by_clip)
    if "pose" in meta["blocks"] and not by_clip and videos["jenis"].eq(SEQUENCE).any():
        raise ValueError("The test clips are folders of pictures without a frame rate, and this model measures "
                         "time in seconds; train again with --for-sequences")
    for block in meta["blocks"]:
        columns = [c for c in meta["columns"] if c.startswith(f"{block}:")]
        missing = int(features.reindex(columns=columns).isna().all(axis=1).sum())
        if missing:
            print(f"WARNING: {missing} of {len(videos)} videos have no {block} features; typical values are used")
    if videos["sudut"].eq("").any() and "view:side" in meta["columns"]:
        print("WARNING: the camera view is unknown for some videos (the name does not start with front_ or side_)")
    for block, share in model.outside_range(meta, features).items():
        print(f"{block}: {share:.1%} of the test values are outside the usual training range")
        if share > UNLIKE_TRAIN:
            print(f"WARNING: the {block} features of the test clips differ from training; "
                  "the score can be lower than in the training report")
    labels, probability = model.predict(fitted, meta, features)
    table = submission.build(videos["video"].tolist(), labels, args.sample, labels_map)
    submission.save(table, args.output)
    share = float((labels == model.POSITIVE).mean())
    print(f"{len(table)} rows: {args.output}\nPredicted {model.POSITIVE}: {share:.1%} "
          f"(train {meta['train_share_cheat']:.1%}); mean probability {probability.mean():.3f}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m src.dataslayer", description=__doc__)
    parser.add_argument("--work", default=WORK, help=f"folder of the extracted data (default {WORK})")
    steps = parser.add_subparsers(dest="step", required=True)
    for name, text in (("frames", "16 frames per video"), ("pose", "body pose, run it with .venv_pose"),
                       ("clip", "CLIP embeddings of the frames (optional)")):
        p = steps.add_parser(name, help=text)
        p.add_argument("--split", choices=("train", "test"), required=True)
        if name != "clip":
            p.add_argument("--root", required=True, help="folder with the videos, or folders of pictures, of this split")
            p.add_argument("--limit", type=int, default=0, help="only this many videos, as a trial")
            p.add_argument("--workers", type=int, default=0,
                           help="videos processed at the same time (default: half of the CPU threads, at most 4)")
        p.set_defaults(run=_extract)
    p = steps.add_parser("train", help="compare models per subject and save the best")
    p.add_argument("--output", required=True, help="new or empty folder")
    p.add_argument("--metric", choices=("f1", "macro_f1"), default="f1", help="f1 of cheat, or the mean of both classes")
    p.add_argument("--for-sequences", action="store_true",
                   help="for test clips that are folders of pictures: time as a share of the clip, no camera view")
    p.set_defaults(run=_train)
    p = steps.add_parser("predict", help="write a submission for the test videos")
    p.add_argument("--model", required=True)
    p.add_argument("--output", required=True, help="new CSV file")
    p.add_argument("--sample", help="sample submission: its ids, order and column names are used")
    p.add_argument("--labels", help="label values, for example cheat=1,normal=0")
    p.set_defaults(run=_predict)
    args = parser.parse_args(argv)
    try:
        return args.run(args)
    except (ValueError, OSError, RuntimeError, ImportError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    from src.run_log import tracker
    sys.exit(tracker.run("src.dataslayer", main))
