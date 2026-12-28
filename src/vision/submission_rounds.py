"""Three submissions a day: every round changes one thing and keeps it only when it helps.

    python -m src.vision.submission_rounds prepare --train Train --test Test --classes Aman Rusak Lainnya --work runs/rounds
    python -m src.vision.submission_rounds next --work runs/rounds --track dinov2 --pretrained-policy allowed
    python -m src.vision.submission_rounds next --work runs/rounds --track siglip2 --pretrained-policy allowed
    python -m src.vision.submission_rounds blend --work runs/rounds
    python -m src.vision.submission_rounds status --work runs/rounds

``prepare`` makes smaller copies of the images and one set of folds. ``next``
trains the next trial of a track on those folds and writes its submission. The
trial becomes the new starting point when its out-of-fold macro F1 is higher
by ``MIN_GAIN``. After the listed trials every round adds another seed.
``blend`` averages the best runs of all tracks from their saved probabilities.

Without ``--test``, ``prepare`` puts a fifth of the train images aside as a practice
test set. ``status`` then shows a public score on 30% of it, like a leaderboard, and
the private score on the rest only with ``--reveal-private``.

A track can run on another computer: copy the work folder there after ``prepare``,
keep the same relative path, and copy the folder back before ``blend``. The
fold*.pt files are not needed for that.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from src.vision import fold_finetune as ff

SHORT_SIDE = 512
MIN_GAIN = 0.001
PRACTICE, PRACTICE_PARTS, PUBLIC_SHARE = "practice_labels.csv", 5, 0.3
CLEAN = "clean"             # value of label_changes that is replaced by a new list

BASE = {"backbone": "dinov2", "image_size": 224, "unfreeze_blocks": 2, "epochs": 8,
        "seed": 42, "label_changes": None}
# (name, settings that differ from the best trial so far)
TRACKS = {
    "dinov2": [("base", {}), ("clean", {"label_changes": CLEAN}), ("detail", {"image_size": 392}),
               ("deeper", {"unfreeze_blocks": 4}), ("longer", {"epochs": 12}),
               ("clean_again", {"label_changes": CLEAN}),
               ("large", {"backbone": "facebook/dinov2-large"})],
    "siglip2": [("base", {"backbone": "siglip2"}), ("clean", {"label_changes": CLEAN}),
                ("detail", {"backbone": "google/siglip2-base-patch16-384", "image_size": 384}),
                ("deeper", {"unfreeze_blocks": 4}), ("longer", {"epochs": 12}),
                ("clean_again", {"label_changes": CLEAN}), ("deeper_still", {"unfreeze_blocks": 6})],
}


# ------------------------------------------------------------------- prepare

def shrink(source, target, short_side=SHORT_SIDE):
    """Upright RGB copy whose short side is at most ``short_side``; False when unreadable."""
    from PIL import Image, ImageOps
    try:
        with Image.open(source) as image:
            image.draft("RGB", (short_side * 2, short_side * 2))
            image = ImageOps.exif_transpose(image).convert("RGB")
        scale = short_side / min(image.size)
        if scale < 1:
            image = image.resize([max(1, round(v * scale)) for v in image.size],
                                 Image.Resampling.LANCZOS)
        options = {"quality": 95} if target.suffix.lower() != ".png" else {}
        image.save(target, **options)
        return True
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        target.unlink(missing_ok=True)
        return False


def class_of(file, folder, classes):
    """The deepest folder named after a class, else a file name such as Aman_00001.jpg."""
    names = {c.lower(): c for c in classes}
    found = [names[p.lower()] for p in file.relative_to(folder).parts[:-1] if p.lower() in names]
    return found[-1] if found else names.get(file.stem.split("_")[0].lower())


def hold_out(work, classes, log=print):
    """Move a fifth of the prepared train images to the test folder; keeps copies of a photo together."""
    import numpy as np
    files, labels, _, _ = ff.scan_labeled(work / "train", classes)
    log("No test folder: a fifth of the train images becomes the practice test set")
    _, part = ff.make_folds(files, labels, ff.FoldConfig(folds=PRACTICE_PARTS), log)
    order = np.random.default_rng(0).permutation(np.nonzero(part == 0)[0])
    y = np.array(labels)
    public = set()
    for c in classes:                       # the same class mix in both parts
        own = [i for i in order if y[i] == c]
        public.update(own[:round(PUBLIC_SHARE * len(own))])
    (work / "test").mkdir(parents=True, exist_ok=True)
    listed = []
    for number, i in enumerate(order, 1):
        target = work / "test" / f"test_{number:05d}{files[i].suffix.lower()}"
        files[i].replace(target)
        listed.append([target.name, labels[i], "public" if i in public else "private", files[i].name])
    ff._write_csv(work / PRACTICE, ["file", "label", "part", "original"], listed)


def practice_scores(work, submission):
    """{"public": macro F1, "private": macro F1} on the practice test set, or None."""
    import numpy as np
    path = Path(work) / PRACTICE
    if not path.exists():
        return None
    classes = _work(work)[1]["classes"]
    with path.open(encoding="utf-8", newline="") as handle:
        truth = list(csv.DictReader(handle))
    with Path(submission).open(encoding="utf-8", newline="") as handle:
        given = {row[0]: row[1] for row in list(csv.reader(handle))[1:]}
    result = {}
    for part in ("public", "private"):
        rows = [t for t in truth if t["part"] == part]
        y, predicted = (np.array([classes.index(v) for v in values]) for values in (
            [t["label"] for t in rows], [given[t["file"]] for t in rows]))
        result[part] = ff.scores(y, predicted, classes)["macro_f1"]
    return result


def run_prepare(train, test, work, classes, sample=None, folds=5, log=print):
    from PIL import Image
    train, work = Path(train), Path(work)
    if sample and not test:
        raise ValueError("--sample needs --test.")
    if (work / "work.json").exists():
        raise FileExistsError(f"{work} is prepared already.")
    jobs, skipped, taken = [], 0, set()
    for file in ff.list_images(train):
        label = class_of(file, train, classes)
        if label is None:
            skipped += 1
            continue
        target = work / "train" / label / file.name
        while target in taken:
            target = target.with_name(f"{target.stem}_b{target.suffix}")
        taken.add(target)
        jobs.append((file, target, label))
    missing = set(classes) - {label for *_, label in jobs}
    if missing:
        raise ValueError(f"No image for class(es): {sorted(missing)}")
    tests = [(f, work / "test" / f.name) for f in ff.list_images(test)] if test else []
    if len({t.name.lower() for _, t in tests}) != len(tests):
        raise ValueError("Two test images share one file name.")
    for folder in {t.parent for _, t, *_ in [*jobs, *tests]}:
        folder.mkdir(parents=True, exist_ok=True)
    log(f"{len(jobs)} train and {len(tests)} test images; {skipped} train images have no class")
    with ThreadPoolExecutor(4) as pool:
        good = list(pool.map(lambda j: shrink(*j[:2]), jobs))
        good_tests = list(pool.map(lambda j: shrink(*j), tests))
    bad = [str(j[0]) for j, ok in zip(jobs, good) if not ok]
    for (file, target), ok in zip(tests, good_tests):
        if not ok:              # the submission needs an answer for every image
            Image.new("RGB", (224, 224), (127, 127, 127)).save(target)
            bad.append(str(file))
    if bad:
        log(f"WARNING: {len(bad)} unreadable, see unreadable.csv; test images became plain grey")
    ff._write_csv(work / "unreadable.csv", ["file"], [[b] for b in bad])
    if not test:
        hold_out(work, classes, log)
    files, labels, classes, _ = ff.scan_labeled(work / "train", classes)
    log(f"{dict(Counter(labels))}; looking for copies of one photo ...")
    groups, numbers = ff.make_folds(files, labels, ff.FoldConfig(folds=folds), log)
    (work / "folds").mkdir(exist_ok=True)
    ff._write_csv(work / "folds" / "folds.csv", ["file", "label", "group", "fold"],
                  zip(files, labels, groups, numbers))
    conflicts = ff.copies_with_other_labels(files, labels, groups)
    ff._write_csv(work / "copies_with_other_labels.csv", ["group", "file", "label"], conflicts)
    log(f"{len(conflicts)} copies have different labels, see copies_with_other_labels.csv")
    if sample:
        (work / "sample.csv").write_bytes(Path(sample).read_bytes())
        ff.submission_table([t for _, t in tests], [classes[0]] * len(tests), work / "sample.csv")
    (work / "work.json").write_text(json.dumps(
        {"classes": classes, "folds": folds, "counts": dict(Counter(labels))}, indent=2), encoding="utf-8")
    log(f"Ready: {work}")


# -------------------------------------------------------------------- rounds

def read_trials(work, track):
    path = Path(work) / f"track_{track}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def save_trials(work, track, trials):
    path = Path(work) / f"track_{track}.json"
    draft = path.with_suffix(".tmp")
    draft.write_text(json.dumps(trials, indent=2), encoding="utf-8")
    draft.replace(path)


def best_trial(trials):
    """The kept trial with the newest settings; seeds do not change the settings."""
    kept = [t for t in trials if t["kept"] and not t["seed_only"]]
    return kept[-1] if kept else None


def next_trial(track, trials):
    """(name, settings, seed_only) of the round after ``trials``."""
    best, planned = best_trial(trials), TRACKS[track]
    start = best["settings"] if best else BASE
    if len(trials) < len(planned):
        name, change = planned[len(trials)]
        return name, {**start, **change}, False
    seed = BASE["seed"] + 1 + sum(t["seed_only"] for t in trials)
    return f"seed{seed}", {**start, "seed": seed}, True


def _call(arguments):
    """One logged command of ``fold_finetune``."""
    from src.run_log import tracker
    if tracker.run("src.vision.fold_finetune", ff.main, [str(a) for a in arguments]):
        raise RuntimeError(f"fold_finetune {arguments[0]} failed, see the message above. "
                           "The same command continues where it stopped.")


def oof_score(run):
    report = json.loads((Path(run) / "report.json").read_text(encoding="utf-8"))
    return max(report["out_of_fold"]["macro_f1"], report["out_of_fold_tuned"]["macro_f1"])


def _work(work):
    work = Path(work)
    if not (work / "work.json").exists():
        raise FileNotFoundError(f"Run prepare first: {work}")
    return work, json.loads((work / "work.json").read_text(encoding="utf-8"))


def _submission(work, stem):
    """Path for a new submission; an unfinished one of an interrupted round is removed."""
    path = work / "submissions" / f"{stem}.csv"
    path.parent.mkdir(exist_ok=True)
    if not path.with_name(f"{stem}_probabilities.csv").exists():
        path.unlink(missing_ok=True)
    return path


def run_next(work, track, permission, batch_size=16, workers=4, device="auto", log=print):
    work, info = _work(work)
    trials = read_trials(work, track)
    name, settings, seed_only = next_trial(track, trials)
    stem = f"{track}_{len(trials) + 1:02d}_{name}"
    run, best = work / "runs" / stem, best_trial(trials)
    changes = settings["label_changes"]
    if changes == CLEAN:
        path = work / "label_changes" / f"{stem}.csv"
        if not path.exists():
            smallest = min(info["counts"], key=info["counts"].get)
            ff.run_clean(work / "runs" / best["name"], path, keep=[smallest], log=log)
        changes = settings["label_changes"] = path.as_posix()
        log(f"Check {path} by eye if you like; a continued run needs the same list.")
    log(f"Round {stem}: {settings}")
    options = ["--batch-size", batch_size, "--workers", workers, "--device", device]
    if not (run / "report.json").exists():
        _call(["train", "--images", work / "train", "--output", run, "--classes", *info["classes"],
               "--folds", info["folds"], "--same-folds-as", work / "folds",
               "--backbone", settings["backbone"], "--image-size", settings["image_size"],
               "--unfreeze-blocks", settings["unfreeze_blocks"], "--epochs", settings["epochs"],
               "--seed", settings["seed"], *(["--label-changes", changes] if changes else []),
               *options, *permission])
    output = _submission(work, stem)
    if not output.exists():
        sample = ["--sample", work / "sample.csv"] if (work / "sample.csv").exists() else []
        _call(["predict", "--run", run, "--images", work / "test", "--output", output, *sample, *options])
    score = oof_score(run)
    kept = seed_only or best is None or score >= best["score"] + MIN_GAIN
    trials.append({"name": stem, "settings": settings, "score": score, "kept": kept,
                   "seed_only": seed_only})
    save_trials(work, track, trials)
    before = f", best so far {best['score']:.4f}" if best else ""
    log(f"Out-of-fold macro F1 {score:.4f}{before}: "
        + ("extra seed for the blend" if seed_only else "kept" if kept else "not kept")
        + f"\nSubmit: {output}")
    return trials[-1]


def run_decide(work, trial, keep, log=print):
    """Keep or drop a trial by hand, for example when the leaderboard disagrees."""
    work, _ = _work(work)
    for track in TRACKS:
        trials = read_trials(work, track)
        for t in trials:
            if t["name"] == trial:
                t["kept"] = keep
                if best_trial(trials) is None:
                    raise ValueError("One trial of a track must stay.")
                save_trials(work, track, trials)
                log(f"{trial}: {'kept' if keep else 'dropped'}; the next round of {track} "
                    f"starts from {best_trial(trials)['name']}")
                return
    raise ValueError(f"No trial named {trial}; see status.")


def blend_members(work):
    """The best run of every track, then runs that differ from it only by the seed."""
    firsts, seeds = [], []
    for track in TRACKS:
        trials = read_trials(work, track)
        best = best_trial(trials)
        if best:
            firsts.append(best)
            seeds += [t for t in trials if t["seed_only"] and t["kept"]
                      and {**t["settings"], "seed": 0} == {**best["settings"], "seed": 0}]
    seeds.sort(key=lambda t: -t["score"])
    return [t["name"] for t in firsts + seeds][:ff.MAX_RUNS]


def _read_probabilities(path):
    import numpy as np
    with path.open(encoding="utf-8", newline="") as handle:
        header, *rows = list(csv.reader(handle))
    return header[1:], [r[0] for r in rows], np.array([[float(v) for v in r[1:]] for r in rows])


def run_blend(work, log=print):
    import numpy as np
    work, info = _work(work)
    names = blend_members(work)
    if len(names) < 2:
        raise ValueError("A blend needs finished rounds of two tracks, or extra seeds.")
    number = 1
    while (work / "runs" / f"blend_{number:02d}" / "report.json").exists() and \
            (work / "submissions" / f"blend_{number:02d}_probabilities.csv").exists():
        number += 1
    stem = f"blend_{number:02d}"
    run = work / "runs" / stem
    if not (run / "report.json").exists():
        ff.run_blend([work / "runs" / n for n in names], run, log)
    report = json.loads((run / "report.json").read_text(encoding="utf-8"))
    tables, files = [], None
    for member in report["members"]:
        name = Path(member.replace("\\", "/")).name
        classes, found, table = _read_probabilities(work / "submissions" / f"{name}_probabilities.csv")
        if classes != report["classes"] or (files is not None and found != files):
            raise ValueError(f"The test probabilities of {name} are of other images or classes.")
        files = found
        tables.append(table)
    mean = np.mean(tables, axis=0)
    chosen = (mean * np.array(report["class_weights"])).argmax(1)
    output = _submission(work, stem)
    sample = work / "sample.csv"
    ff.write_submission(ff.submission_table(files, [report["classes"][i] for i in chosen],
                                            sample if sample.exists() else None), output)
    ff._write_csv(output.with_name(f"{stem}_probabilities.csv"), ["file", *report["classes"]],
                  ([f, *[f"{v:.6f}" for v in row]] for f, row in zip(files, mean)))
    log(f"Submit: {output}")
    return report


def run_status(work, reveal_private=False, log=print):
    work, _ = _work(work)

    def board(name):
        path = work / "submissions" / f"{name}.csv"
        found = practice_scores(work, path) if path.exists() else None
        if not found:
            return ""
        return f"  public {found['public']:.4f}" + (
            f"  private {found['private']:.4f}" if reveal_private else "")
    for track in TRACKS:
        trials = read_trials(work, track)
        best = best_trial(trials)
        for t in trials:
            mark = "best" if t is best else "kept" if t["kept"] else "-"
            log(f"{t['score']:.4f}  {mark:<5} {t['name']}{board(t['name'])}")
        name, *_ = next_trial(track, trials)
        log(f"        next  {track}: {name}")
    for path in sorted((work / "runs").glob("blend_*/report.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        log(f"{report['macro_f1_choice_on_other_folds']:.4f}  blend {path.parent.name}: "
            + " + ".join(Path(m.replace(chr(92), "/")).name for m in report["members"])
            + board(path.parent.name))


def main(argv=None):
    from src.pretrained.store import add_permission_arguments
    p = argparse.ArgumentParser(description="Rounds of training and submission for image classes.")
    commands = p.add_subparsers(dest="command", required=True)
    r = commands.add_parser("prepare", help="small copies of the images and one set of folds")
    r.add_argument("--train", required=True)
    r.add_argument("--test", help="without it, a fifth of the train images becomes a practice test set")
    r.add_argument("--classes", nargs="+", required=True)
    r.add_argument("--sample", help="sample submission of the organizers")
    r.add_argument("--folds", type=int, default=5)
    n = commands.add_parser("next", help="train the next trial of a track and write its submission")
    n.add_argument("--track", required=True, choices=TRACKS)
    n.add_argument("--batch-size", type=int, default=16)
    n.add_argument("--workers", type=int, default=4)
    n.add_argument("--device", default="auto")
    add_permission_arguments(n)
    d = commands.add_parser("decide", help="keep or drop a trial by hand")
    d.add_argument("--trial", required=True)
    d.add_argument("--use", required=True, choices=("yes", "no"))
    s = commands.add_parser("status", help="all rounds and what comes next")
    s.add_argument("--reveal-private", action="store_true",
                   help="also show the private score of the practice test set; look once, at the end")
    for c in (r, n, d, s, commands.add_parser("blend", help="average the best runs of all tracks")):
        c.add_argument("--work", required=True, help="working folder")
    a = p.parse_args(argv)
    try:
        if a.command == "prepare":
            run_prepare(a.train, a.test, a.work, a.classes, a.sample, a.folds)
        elif a.command == "next":
            permission = ["--pretrained-policy", a.pretrained_policy]
            if a.policy:
                permission += ["--policy", a.policy]
            if a.accept_conditions:
                permission.append("--accept-conditions")
            run_next(a.work, a.track, permission, a.batch_size, a.workers, a.device)
        elif a.command == "decide":
            run_decide(a.work, a.trial, a.use == "yes")
        elif a.command == "blend":
            run_blend(a.work)
        else:
            run_status(a.work, a.reveal_private)
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
