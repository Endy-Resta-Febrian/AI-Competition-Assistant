"""Panoptic segments: COCO RLE, annotation files, Panoptic Quality, submission checks.

    python -m src.vision.panoptic inspect --annotations train/annotation.csv --images train/images --stuff 1
    python -m src.vision.panoptic check --submission submission.csv --sample sample_submission.csv --images test/images --categories 1 2 3 4 --stuff 1

A segment is ``{"category_id": 1, "segmentation": {"size": [height, width], "counts": [...]}}``.
``counts`` is uncompressed COCO RLE: run lengths column by column, starting with
the pixels outside the mask.

*Stuff* classes have at most one segment per image. For *thing* classes every
separate part is its own segment, so segments can be made from a class map by
connected components. ``inspect`` measures what that costs: it rebuilds the
segments of the training annotation from their own class map and scores them.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

FIELD_LIMIT = 2 ** 31 - 1       # RLE of a large picture is longer than the 131072 of csv
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff")
CONNECTIVITY = (4, 8)


# ----------------------------------------------------------------------- RLE

def encode_rle(mask):
    """Uncompressed COCO ``counts`` of a 2D mask."""
    pixels = (np.asarray(mask) > 0).T.reshape(-1)
    edges = np.flatnonzero(pixels[1:] != pixels[:-1]) + 1
    counts = np.diff(np.concatenate(([0], edges, [pixels.size]))).tolist()
    return [0, *counts] if pixels.size and pixels[0] else counts


def decode_rle(segmentation):
    """Boolean mask of ``{"size": [height, width], "counts": [...]}``."""
    if not isinstance(segmentation, dict) or not {"size", "counts"} <= set(segmentation):
        raise ValueError("segmentation must be an object with size and counts")
    size, counts = segmentation["size"], segmentation["counts"]
    if isinstance(counts, str):
        raise ValueError("counts is compressed RLE; a list of numbers is expected")
    if not (isinstance(size, list) and len(size) == 2 and all(type(n) is int and n > 0 for n in size)):
        raise ValueError(f"size must be [height, width], not {size}")
    if not isinstance(counts, list) or not all(type(n) is int and n >= 0 for n in counts):
        raise ValueError("counts must be a list of whole numbers from 0")
    if sum(counts) != size[0] * size[1]:
        raise ValueError(f"counts add up to {sum(counts)}, the size {size} has {size[0] * size[1]} pixels")
    values = np.arange(len(counts)) % 2 == 1
    return np.repeat(values, counts).reshape(size[1], size[0]).T


# --------------------------------------------------------------------- files

def _rows(path):
    csv.field_size_limit(FIELD_LIMIT)
    with open(path, encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


def read_annotations(path, id_column="image_id"):
    """``{image id: [segment, ...]}`` in file order.

    One row per image with a JSON list in ``segments``, or one row per segment
    with ``category_id`` and ``segmentation`` (or ``size`` and ``counts``).
    """
    header, rows = _rows(path)
    if id_column not in header:
        raise ValueError(f"{path} has no column {id_column!r}: {header}")
    lists = next((c for c in ("segments", "annotations", "annotation") if c in header), None)
    single = "category_id" in header and ("segmentation" in header or {"size", "counts"} <= set(header))
    if not lists and not single:
        raise ValueError(f"{path} needs the column segments, or category_id and segmentation: {header}")
    found = {}
    for number, row in enumerate(rows, start=2):
        name = row[id_column]
        try:
            if lists:
                if name in found:
                    raise ValueError(f"{name} is listed twice")
                segments = json.loads(row[lists] or "[]")
                if not isinstance(segments, list):
                    raise ValueError(f"{lists} is not a list")
            else:
                shape = json.loads(row["segmentation"]) if "segmentation" in header else {
                    "size": json.loads(row["size"]), "counts": json.loads(row["counts"])}
                segments = [{"category_id": int(row["category_id"]), "segmentation": shape}]
            for s in segments:
                if not isinstance(s, dict) or type(s.get("category_id")) is not int:
                    raise ValueError("a segment has no whole number as category_id")
                decode_rle(s.get("segmentation"))
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{path} line {number}: {exc}") from exc
        found.setdefault(name, []).extend(segments)
    return found


def find_images(folder):
    """``{name with and without suffix: path}`` of the pictures in ``folder``."""
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Folder not found: {folder}")
    files = sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
    if not files:
        raise ValueError(f"No image found in {folder}")
    stems = Counter(p.stem for p in files)
    return {key: p for p in files for key in ({p.name, p.stem} if stems[p.stem] == 1 else {p.name})}


def image_size(path):
    """(height, width) as stored. EXIF rotation is not applied, masks follow the stored pixels."""
    from PIL import Image
    with Image.open(path) as image:
        return image.height, image.width


# ------------------------------------------------------- segments and classes

def class_map(segments, categories, size):
    """Class number per pixel: 0 is no segment, 1.. is the position in ``categories``."""
    result = np.zeros(size, np.uint8)
    for s in segments:
        if s["category_id"] not in categories:
            raise ValueError(f"category_id {s['category_id']} is not one of {list(categories)}")
        mask = decode_rle(s["segmentation"])
        if mask.shape != tuple(size):
            raise ValueError(f"the mask is {mask.shape[0]} x {mask.shape[1]}, the image {size[0]} x {size[1]} "
                             "(height x width); an EXIF rotation can cause this")
        result[mask] = categories.index(s["category_id"]) + 1
    return result


def split_segments(classes, categories, stuff, connectivity=8, confidence=None, rules=None):
    """Segments ``(category_id, mask, share of the image, confidence)`` of a class map.

    ``rules`` gives ``{category_id: (smallest share, lowest confidence)}``; a
    segment below either is left out.
    """
    from scipy import ndimage
    if connectivity not in CONNECTIVITY:
        raise ValueError("connectivity must be 4 or 8")
    structure = np.ones((3, 3)) if connectivity == 8 else None
    found = []
    for number, category in enumerate(categories, start=1):
        member = classes == number
        if not member.any():
            continue
        if category in stuff:
            parts, count, boxes = member, 1, [(slice(None), slice(None))]
        else:
            parts, count = ndimage.label(member, structure)
            boxes = ndimage.find_objects(parts)
        least, sure = (rules or {}).get(category, (0.0, 0.0))
        for i in range(1, count + 1):
            box = boxes[i - 1]
            inside = parts[box] == i
            share = float(inside.sum() / classes.size)
            trust = float(confidence[box][inside].mean()) if confidence is not None else 1.0
            if share < least or trust < sure:
                continue
            mask = np.zeros(classes.shape, bool)
            mask[box] = inside
            found.append((category, mask, share, trust))
    return found


def to_json(segments):
    """The competition format of ``split_segments``."""
    return [{"category_id": int(c), "segmentation": {"size": list(m.shape), "counts": encode_rle(m)}}
            for c, m, *_ in segments]


# ----------------------------------------------------------- Panoptic Quality

def match_segments(predicted, truth):
    """IoU of every predicted ``(category, mask)`` with its partner, 0.0 without one.

    Masks of one image do not overlap, so an IoU above 0.5 can happen only once
    per segment and the pairs are unique.
    """
    result = [0.0] * len(predicted)
    taken = set()
    for i, (category, mask, *_) in enumerate(predicted):
        area = np.count_nonzero(mask)
        for j, (other, reference, *_) in enumerate(truth):
            if other != category or j in taken:
                continue
            common = np.count_nonzero(mask & reference)
            iou = float(common / (area + np.count_nonzero(reference) - common))
            if iou > 0.5:
                result[i] = iou
                taken.add(j)
                break
    return result


def panoptic_quality(predicted, truth_counts):
    """PQ from ``[(category, iou), ...]`` and ``{category: number of true segments}``.

    The mean over the classes that occur in the prediction or the truth, and 1
    when neither has a segment.
    """
    classes = {}
    for category in sorted({c for c, _ in predicted} | {c for c, n in truth_counts.items() if n}):
        ious = [iou for c, iou in predicted if c == category]
        tp = sum(1 for iou in ious if iou > 0.5)
        fp, fn = len(ious) - tp, truth_counts.get(category, 0) - tp
        total = sum(iou for iou in ious if iou > 0.5)
        classes[category] = {"pq": total / (tp + fp / 2 + fn / 2), "sq": total / tp if tp else 0.0,
                             "rq": tp / (tp + fp / 2 + fn / 2), "tp": tp, "fp": fp, "fn": fn}
    pq = float(np.mean([v["pq"] for v in classes.values()])) if classes else 1.0
    return {"pq": pq, "classes": classes}


def score_images(pairs):
    """PQ over ``(predicted segments, true segments)`` of all images together."""
    rows, counts = [], Counter()
    for predicted, truth in pairs:
        rows += [(s[0], iou) for s, iou in zip(predicted, match_segments(predicted, truth))]
        counts.update(s[0] for s in truth)
    return panoptic_quality(rows, counts)


def true_segments(segments):
    return [(s["category_id"], decode_rle(s["segmentation"])) for s in segments]


# ------------------------------------------------------------------- inspect

def inspect(annotations, stuff, categories=None, images=None, log=print):
    """Counts of the training annotation and the best PQ that connected components allow."""
    if not annotations:
        raise ValueError("The annotation file has no rows.")
    counts = Counter(s["category_id"] for v in annotations.values() for s in v)
    categories = sorted(categories or counts)
    if set(counts) - set(categories) or set(stuff) - set(categories):
        raise ValueError(f"The annotation has {sorted(counts)} and stuff is {list(stuff)}; "
                         f"both must be among {categories}.")
    names = find_images(images) if images is not None else {}
    missing = [n for n in annotations if n not in names] if images is not None else []
    overlap, repeated, best = 0, 0, {c: [] for c in CONNECTIVITY}
    present, shares = Counter(), {c: [] for c in categories}
    for name, segments in annotations.items():
        if not segments:
            continue
        size = tuple(segments[0]["segmentation"]["size"])
        if name in names and image_size(names[name]) != size:
            raise ValueError(f"{name}: the annotation says {size}, the image is {image_size(names[name])} "
                             "(height, width); an EXIF rotation can cause this")
        truth = true_segments(segments)
        classes = class_map(segments, categories, size)
        overlap += int(sum(np.count_nonzero(m) for _, m in truth) > np.count_nonzero(classes))
        present.update({c for c, _ in truth})
        repeated += any(n > 1 for c, n in Counter(c for c, _ in truth).items() if c in stuff)
        for c, mask in truth:
            shares[c].append(np.count_nonzero(mask) / mask.size)
        for c in CONNECTIVITY:
            parts = split_segments(classes, categories, stuff, c)
            best[c] += [((s[0], iou)) for s, iou in zip(parts, match_segments(parts, truth))]
    ceiling = {c: panoptic_quality(best[c], counts) for c in CONNECTIVITY}
    connectivity = max(reversed(CONNECTIVITY), key=lambda c: ceiling[c]["pq"])
    report = {"images": len(annotations), "categories": categories, "stuff": sorted(stuff),
              "segments": {c: counts[c] for c in categories}, "images_with": {c: present[c] for c in categories},
              "median_share": {c: float(np.median(v)) if v else 0.0 for c, v in shares.items()},
              "images_without_segments": sum(not v for v in annotations.values()),
              "missing_images": missing, "images_with_overlap": overlap, "images_with_repeated_stuff": repeated,
              "connectivity": connectivity, "ceiling": ceiling[connectivity]}
    log(f"{len(annotations)} images, {report['images_without_segments']} without a segment, "
        f"{len(missing)} without a picture")
    for c in categories:
        log(f"  class {c} ({'stuff' if c in stuff else 'thing'}): {counts[c]} segments in {present[c]} images, "
            f"median {report['median_share'][c]:.2%} of the image")
    log(f"Best PQ that separate parts allow: {ceiling[connectivity]['pq']:.4f} "
        f"({connectivity} neighbours per pixel)")
    if ceiling[connectivity]["pq"] < 0.95:
        log("WARNING: objects of one class touch each other, or parts of one object are apart. "
            "Splitting by connected parts loses score here.")
    if overlap or repeated:
        log(f"WARNING: {overlap} images have overlapping masks, {repeated} have a stuff class more than once")
    return report


# --------------------------------------------------------------------- check

def segment_problems(text, size=None, categories=None, stuff=()):
    """What is wrong with one ``segments`` cell; an empty list when nothing is."""
    try:
        segments = json.loads(text)
    except ValueError:
        return ["not JSON"]
    if not isinstance(segments, list):
        return ["not a JSON list"]
    problems, covered, seen = [], None, Counter()
    for s in segments:
        try:
            if not isinstance(s, dict):
                raise ValueError("a segment is not an object")
            category = s.get("category_id")
            if type(category) is not int or (categories and category not in categories):
                raise ValueError(f"unknown category_id {category!r}")
            mask = decode_rle(s.get("segmentation"))
        except ValueError as exc:
            problems.append(str(exc))
            continue
        seen[category] += 1
        size = size or mask.shape
        if mask.shape != tuple(size):
            problems.append(f"the mask size {list(mask.shape)} is not {list(size)}")
            continue
        if not mask.any():
            problems.append("an empty mask")
        if covered is None:
            covered = np.zeros(mask.shape, bool)
        if (covered & mask).any():
            problems.append("masks overlap")
        covered |= mask
    problems += [f"stuff class {c} has {n} segments" for c, n in seen.items() if c in stuff and n > 1]
    return list(dict.fromkeys(problems))


def check_submission(submission, sample, images=None, categories=None, stuff=(), id_column="image_id"):
    """``[(image id or "file", problem), ...]`` of a panoptic submission."""
    header, rows = _rows(submission)
    wanted_header, wanted = _rows(sample)
    if header != wanted_header or not {id_column, "segments"} <= set(header):
        return [("file", f"the columns are {header}, the sample has {wanted_header}")]
    if [r[id_column] for r in rows] != [r[id_column] for r in wanted]:
        return [("file", f"the ids or their order differ from the sample ({len(rows)} rows, "
                         f"the sample has {len(wanted)})")]
    names = find_images(images) if images is not None else {}
    found = []
    for row in rows:
        name = row[id_column]
        if images is not None and name not in names:
            found.append((name, "no picture with this name"))
            continue
        size = image_size(names[name]) if names else None
        found += [(name, p) for p in segment_problems(row["segments"], size, categories, stuff)]
    return found


def main(argv=None):
    p = argparse.ArgumentParser(description="Panoptic annotations and submissions.")
    commands = p.add_subparsers(dest="command", required=True)
    i = commands.add_parser("inspect", help="count the segments and measure the best reachable PQ")
    i.add_argument("--annotations", required=True)
    c = commands.add_parser("check", help="check a submission against the sample and the pictures")
    c.add_argument("--submission", required=True)
    c.add_argument("--sample", required=True)
    for q in (i, c):
        q.add_argument("--images", help="folder with the pictures; also checks the mask sizes")
        q.add_argument("--categories", nargs="+", type=int)
        q.add_argument("--stuff", nargs="*", type=int, default=[], help="classes with one segment per image")
    a = p.parse_args(argv)
    try:
        if a.command == "inspect":
            inspect(read_annotations(a.annotations), a.stuff, a.categories, a.images)
            return 0
        problems = check_submission(a.submission, a.sample, a.images, a.categories, a.stuff)
    except (ValueError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    for name, problem in problems[:20]:
        print(f"{name}: {problem}")
    print(f"FAIL: {len(problems)} problem(s)" if problems else "PASS")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
