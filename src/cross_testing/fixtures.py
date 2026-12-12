"""Deterministic synthetic datasets for every catalog scenario (Stage 17, Phase 17.1).

``make_fixtures`` writes one folder per scenario into a NEW folder:

- ``train.csv`` (id, features, target), ``test.csv`` (id, features, no target)
- ``sample_submission.csv`` (id and a placeholder target)
- ``media/`` for image (PNG), audio (WAV) and video (AVI) scenarios
- ``scoring/test_truth.csv``: the test answers, for the scorer of a later phase
  ONLY. The system under test must never read it (Phase 17.3 checks this).
- ``scenario.json``: the scenario and the role of every file

and ``cross_manifest.json`` at the top with the SHA-256 of every file.

Same seed, same bytes, on every machine: only integer and IEEE arithmetic
(+, -, *, /) and Python's Mersenne Twister are used, PNG data is stored
uncompressed (zlib level 0) and no time goes into a file. ``check_fixtures``
verifies the hashes and, with ``deep=True``, rebuilds the files in memory
and compares them. Standard library only; no network; nothing outside the
new folder is written.
"""

import csv
import hashlib
import io
import json
import random
import re
import shutil
import struct
import wave
import zlib
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

from src.cross_testing import catalog as cat

FIXTURES_SCHEMA = "aica-cross-fixtures/1"
GENERATOR_VERSION = 1
MANIFEST_FILE = "cross_manifest.json"
DEFAULT_SEED = 17
MAX_FILES = 5000
ROLES = ("train", "test", "sample_submission", "truth", "media", "scenario")
ABSOLUTE = re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]:[\\/]|(?<![\w.:/-])/(?:home|Users|mnt|root|tmp|var|etc|opt)/|(?<![\w\\])\\\\[A-Za-z0-9_.-]+\\[A-Za-z0-9_$.-]+")


class FixtureError(ValueError):
    """Fixtures cannot be written or read."""


def _canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
                          .encode("utf-8")).hexdigest()


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _rng(seed, scenario_id):
    return random.Random(int(seed) * 1000003 + zlib.crc32(scenario_id.encode("utf-8")))


def _f(value):
    return f"{value:.4f}"


# ------------------------------------------------------------------ media writers

def _png(width, height, rows):
    """rows: list of bytes (width*3 RGB each). Stored deflate blocks keep the bytes the same everywhere."""
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
    raw = b"".join(b"\x00" + bytes(row) for row in rows)
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 0)) + chunk(b"IEND", b"")


def _wav(samples, rate=8000):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(b"".join(struct.pack("<h", s) for s in samples))
    return buffer.getvalue()


def _avi(frames, width, height, fps=10):
    """Uncompressed planar YUV 4:2:0 (I420) AVI, the raw format OpenCV writes itself.

    frames: list of bytes, each a top-down Y plane (width*height) then U and V planes
    (width/2 * height/2 each). Width and height must be even.
    """
    size = width * height * 3 // 2
    def ck(fourcc, data):
        pad = b"\x00" if len(data) % 2 else b""
        return fourcc + struct.pack("<I", len(data)) + data + pad
    def lst(kind, data):
        return b"LIST" + struct.pack("<I", len(data) + 4) + kind + data
    avih = struct.pack("<IIIIIIIIII4I", 1000000 // fps, size * fps, 0, 0x10, len(frames), 0, 1, size, width, height, 0, 0, 0, 0)
    strh = struct.pack("<4s4sIHHIIIIIIII4h", b"vids", b"I420", 0, 0, 0, 0, 1, fps, 0, len(frames), size, 0xFFFFFFFF, 0,
                       0, 0, width, height)
    strf = struct.pack("<IiiHH4sIiiII", 40, width, height, 1, 12, b"I420", size, 0, 0, 0, 0)
    hdrl = lst(b"hdrl", ck(b"avih", avih) + lst(b"strl", ck(b"strh", strh) + ck(b"strf", strf)))
    movi_body, index, offset = b"", b"", 4
    for frame in frames:
        if len(frame) != size:
            raise FixtureError("video frame has the wrong size")
        movi_body += ck(b"00dc", frame)
        index += b"00dc" + struct.pack("<III", 0x10, offset, size)
        offset += 8 + size + (size % 2)
    body = b"AVI " + hdrl + lst(b"movi", movi_body) + ck(b"idx1", index)
    return b"RIFF" + struct.pack("<I", len(body)) + body


# ------------------------------------------------------------------ table generators
# Each returns (feature_columns, train_rows, test_rows, media) where a row is
# {"id": ..., feature: ..., target: ...} and media maps a relative path to bytes.

def _split(scenario, rows):
    n = scenario["train_rows"]
    return rows[:n], rows[n:n + scenario["test_rows"]]


def _ids(scenario, prefix):
    return [f"{prefix}{i:05d}" for i in range(scenario["train_rows"] + scenario["test_rows"])]


def _gen_tab_binary_basic(s, rng):
    rows = []
    for rid in _ids(s, "r"):
        x = [rng.random() * 10 for _ in range(4)]
        score = x[0] + 0.5 * x[1] - x[2] + (rng.random() - 0.5) * 2
        rows.append({"id": rid, "x1": _f(x[0]), "x2": _f(x[1]), "x3": _f(x[2]), "x4": _f(x[3]),
                     s["target"]: "1" if score > 2.5 else "0"})
    return ["x1", "x2", "x3", "x4"], *_split(s, rows), {}


def _gen_tab_multiclass_basic(s, rng):
    rows = []
    for i, rid in enumerate(_ids(s, "r")):
        c = i % 3
        feats = {f"f{k}": _f(c * 2 + rng.random() * 2.5 + k * 0.1) for k in range(1, 5)}
        rows.append(dict({"id": rid}, **feats, **{s["target"]: s["classes"][c]}))
    rng.shuffle(rows)
    return ["f1", "f2", "f3", "f4"], *_split(s, rows), {}


def _gen_tab_regression_basic(s, rng):
    rows = []
    for i, rid in enumerate(_ids(s, "r")):
        a, b, c = rng.random() * 5, rng.random() * 3, rng.random() * 8
        y = 3 * a + 2 * b - c + (rng.random() - 0.5)
        if i % 37 == 5:
            y *= 10
        rows.append({"id": rid, "area": _f(a), "rooms": _f(b), "age": _f(c), s["target"]: _f(y)})
    return ["area", "rooms", "age"], *_split(s, rows), {}


def _gen_tab_binary_missing(s, rng):
    rows = []
    for rid in _ids(s, "c"):
        tenure = rng.randint(0, 60)
        monthly = 20 + rng.random() * 80
        plan = rng.choice(["basic", "plus", "pro"])
        region = rng.choice(["north", "south", "east", "west"])
        churn = (tenure < 12 and monthly > 50) or rng.random() < 0.1
        row = {"id": rid, "tenure": str(tenure), "monthly": _f(monthly), "plan": plan, "region": region}
        for col in ("monthly", "plan", "region"):
            if rng.random() < 0.12:
                row[col] = ""
        row[s["target"]] = s["classes"][1] if churn else s["classes"][0]
        rows.append(row)
    return ["tenure", "monthly", "plan", "region"], *_split(s, rows), {}


def _gen_tab_multiclass_imbalanced(s, rng):
    total = s["train_rows"] + s["test_rows"]
    weights = (0.5, 0.28, 0.15)
    counts = [int(total * w) for w in weights]
    counts.append(total - sum(counts))
    labels = [k for k, n in enumerate(counts) for _ in range(n)]
    rng.shuffle(labels)
    rows = []
    for rid, c in zip(_ids(s, "g"), labels):
        rows.append({"id": rid, "score": _f(c * 1.5 + rng.random() * 2), "hours": _f(c + rng.random() * 3),
                     "absent": str(rng.randint(0, 9 - 2 * c)), s["target"]: s["classes"][c]})
    return ["score", "hours", "absent"], *_split(s, rows), {}


def _gen_tab_regression_messy(s, rng):
    rows = []
    ids = _ids(s, "m")
    for i, rid in enumerate(ids):
        if i >= 10 and i % 13 == 0 and i < s["train_rows"]:
            dup = dict(rows[i - 10])
            dup["id"] = rid
            rows.append(dup)
            continue
        x1, x2 = rng.random() * 4, rng.random() * 6
        cat_value = rng.choice(["a", "b", "c"])
        y = 2 * x1 - 0.5 * x2 + {"a": 0.0, "b": 1.0, "c": 2.0}[cat_value] + (rng.random() - 0.5) * 0.4
        rows.append({"id": rid, "x1": _f(x1), "x2": _f(x2), "group": cat_value, "constant": "same",
                     "code": f"C{rng.randint(0, 9999999):07d}", s["target"]: _f(y)})
    return ["x1", "x2", "group", "constant", "code"], *_split(s, rows), {}


POSITIVE = ("great", "excellent", "lovely", "fast", "helpful", "perfect", "happy")
NEGATIVE = ("bad", "slow", "broken", "awful", "rude", "late", "disappointing")
NEUTRAL = ("the product", "the delivery", "the service", "this shop", "the app", "the staff")


def _gen_text_binary_sentiment(s, rng):
    rows = []
    for rid in _ids(s, "t"):
        positive = rng.random() < 0.5
        words = POSITIVE if positive else NEGATIVE
        text = f"{rng.choice(NEUTRAL).capitalize()} was {rng.choice(words)} and {rng.choice(words)}."
        if rng.random() < 0.3:
            text += f" Really {rng.choice(words)}!"
        rows.append({"id": rid, "text": text, s["target"]: s["classes"][1] if positive else s["classes"][0]})
    return ["text"], *_split(s, rows), {}


TOPIC_WORDS = {
    "ekonomi": ("harga", "pasar", "rupiah", "inflasi", "ekspor", "caf\u00e9 baru", "bank sentral"),
    "olahraga": ("sepak bola", "pemain", "gol", "pertandingan", "atlet", "na\u00efve tactics", "juara"),
    "teknologi": ("aplikasi", "ponsel", "jaringan", "data", "kecerdasan buatan", "r\u00e9sum\u00e9 digital", "cip"),
}


def _gen_text_multiclass_unicode(s, rng):
    rows = []
    for i, rid in enumerate(_ids(s, "u")):
        topic = s["classes"][i % 3]
        words = TOPIC_WORDS[topic]
        if i % 9 == 4:
            text = rng.choice(words)
        else:
            text = f"Berita {rng.choice(words)}: {rng.choice(words)} dan {rng.choice(words)} \u2014 {rng.choice(words)}."
        rows.append({"id": rid, "text": text, s["target"]: topic})
    rng.shuffle(rows)
    return ["text"], *_split(s, rows), {}


COLOURS = {"red": (200, 30, 30), "green": (30, 170, 40), "blue": (30, 50, 200)}


def _image(rng, base, size=16):
    out = []
    for _ in range(size):
        row = bytearray()
        for _ in range(size):
            for channel in base:
                row.append(max(0, min(255, channel + rng.randint(-25, 25))))
        out.append(bytes(row))
    return _png(size, size, out)


def _gen_image_multiclass_shapes(s, rng):
    rows, media = [], {}
    for i, rid in enumerate(_ids(s, "img")):
        label = s["classes"][i % 3]
        path = f"media/{rid}.png"
        media[path] = _image(rng, COLOURS[label])
        rows.append({"id": rid, "image_path": path, s["target"]: label})
    rng.shuffle(rows)
    return ["image_path"], *_split(s, rows), media


def _tone(rng, period, length=2000, amplitude=8000):
    half = period // 2
    samples = []
    for n in range(length):
        phase = n % period
        level = phase if phase < half else period - phase
        value = (level * 4 * amplitude) // period - amplitude
        samples.append(max(-32768, min(32767, value + rng.randint(-400, 400))))
    return _wav(samples)


def _gen_audio_binary_tones(s, rng):
    rows, media = [], {}
    for i, rid in enumerate(_ids(s, "aud")):
        label = s["classes"][i % 2]
        path = f"media/{rid}.wav"
        media[path] = _tone(rng, 16 if label == "high" else 40)
        rows.append({"id": rid, "audio_path": path, s["target"]: label})
    rng.shuffle(rows)
    return ["audio_path"], *_split(s, rows), media


def _clip(rng, direction, size=16, frames=8):
    out = []
    chroma = bytes([128]) * ((size // 2) * (size // 2))
    for k in range(frames):
        luma = bytearray()
        dot_x, dot_y = (2 + k, 8) if direction == "across" else (8, 2 + k)
        for y in range(size):
            for x in range(size):
                if abs(x - dot_x) <= 1 and abs(y - dot_y) <= 1:
                    luma.append(235)
                else:
                    luma.append(20 + rng.randint(0, 10))
        out.append(bytes(luma) + chroma + chroma)
    return _avi(out, size, size)


def _gen_video_binary_motion(s, rng):
    rows, media = [], {}
    for i, rid in enumerate(_ids(s, "vid")):
        label = s["classes"][i % 2]
        path = f"media/{rid}.avi"
        media[path] = _clip(rng, label)
        rows.append({"id": rid, "video_path": path, s["target"]: label})
    rng.shuffle(rows)
    return ["video_path"], *_split(s, rows), media


def _gen_multimodal_binary(s, rng):
    rows, media = [], {}
    for i, rid in enumerate(_ids(s, "mm")):
        label = i % 2
        age = 20 + rng.randint(0, 40) + 10 * label
        colour = "red" if label else "blue"
        path = f"media/{rid}.png"
        media[path] = _image(rng, COLOURS[colour])
        note = f"Customer note: {rng.choice(POSITIVE if label else NEGATIVE)} experience."
        row = {"id": rid, "age": str(age), "note": note, "image_path": path, s["target"]: str(label)}
        if rng.random() < 0.1:
            row["age"] = ""
        rows.append(row)
    rng.shuffle(rows)
    return ["age", "note", "image_path"], *_split(s, rows), media


GENERATORS = {
    "tab-binary-basic": _gen_tab_binary_basic,
    "tab-multiclass-basic": _gen_tab_multiclass_basic,
    "tab-regression-basic": _gen_tab_regression_basic,
    "tab-binary-missing": _gen_tab_binary_missing,
    "tab-multiclass-imbalanced": _gen_tab_multiclass_imbalanced,
    "tab-regression-messy": _gen_tab_regression_messy,
    "text-binary-sentiment": _gen_text_binary_sentiment,
    "text-multiclass-unicode": _gen_text_multiclass_unicode,
    "image-multiclass-shapes": _gen_image_multiclass_shapes,
    "audio-binary-tones": _gen_audio_binary_tones,
    "video-binary-motion": _gen_video_binary_motion,
    "multimodal-binary": _gen_multimodal_binary,
}


# ------------------------------------------------------------------ building

def _csv(columns, rows):
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=columns, lineterminator="\n", extrasaction="raise")
    writer.writeheader()
    for row in rows:
        writer.writerow({c: row[c] for c in columns})
    return buffer.getvalue().encode("utf-8")


def _placeholder(scenario):
    return scenario["classes"][0] if scenario["classes"] else "0.0"


def build_scenario_files(scenario, seed=DEFAULT_SEED):
    """All files of one scenario in memory: {relative path: (role, bytes)}. Writes nothing."""
    generator = GENERATORS.get(scenario["id"])
    if generator is None:
        raise FixtureError(f"no generator for scenario {scenario['id']!r}")
    rng = _rng(seed, scenario["id"])
    features, train, test, media = generator(scenario, rng)
    sid, target, key = scenario["id"], scenario["target"], scenario["id_column"]
    files = {
        f"{sid}/train.csv": ("train", _csv([key] + features + [target], train)),
        f"{sid}/test.csv": ("test", _csv([key] + features, test)),
        f"{sid}/sample_submission.csv": ("sample_submission",
                                         _csv([key, target], [{key: r[key], target: _placeholder(scenario)} for r in test])),
        f"{sid}/scoring/test_truth.csv": ("truth", _csv([key, target], test)),
    }
    for path, data in sorted(media.items()):
        files[f"{sid}/{path}"] = ("media", data)
    info = {
        "schema": FIXTURES_SCHEMA,
        "scenario": scenario,
        "seed": int(seed),
        "feature_columns": features,
        "files": {p[len(sid) + 1:]: role for p, (role, _) in sorted(files.items())},
        "note": "scoring/test_truth.csv is for the scorer only; the system under test must not read it.",
    }
    files[f"{sid}/scenario.json"] = ("scenario", (json.dumps(info, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    return files


def _select(scenario_ids):
    if not scenario_ids:
        return [cat.get_scenario(s["id"]) for s in cat.SCENARIOS]
    seen, out = set(), []
    for sid in scenario_ids:
        if sid in seen:
            continue
        seen.add(sid)
        out.append(cat.get_scenario(sid))
    return out


def plan_fixtures(scenario_ids=None, seed=DEFAULT_SEED):
    """Build every file in memory and return (manifest without time, {path: bytes}). Writes nothing."""
    problems = cat.validate_catalog()
    if problems:
        raise FixtureError("catalog not valid: " + "; ".join(problems))
    scenarios = _select(scenario_ids)
    blobs, entries = {}, []
    for scenario in scenarios:
        for path, (role, data) in sorted(build_scenario_files(scenario, seed).items()):
            blobs[path] = data
            entries.append({"path": path, "role": role, "scenario": scenario["id"], "bytes": len(data), "sha256": _sha(data)})
    entries.sort(key=lambda e: e["path"])
    if len(entries) > MAX_FILES:
        raise FixtureError(f"too many files ({len(entries)} > {MAX_FILES})")
    core = {"schema": FIXTURES_SCHEMA, "generator_version": GENERATOR_VERSION, "seed": int(seed),
            "scenarios": [s["id"] for s in scenarios], "files": entries}
    manifest = dict(core, phase=cat.PHASE_17_1, fixtures_sha256=_canonical(core),
                    totals={"scenarios": len(scenarios), "files": len(entries), "bytes": sum(e["bytes"] for e in entries)})
    return manifest, blobs


def make_fixtures(output_dir, scenario_ids=None, seed=DEFAULT_SEED):
    """Write the fixtures into a NEW folder (refused if it exists). Returns the manifest."""
    output = Path(output_dir)
    if output.exists():
        raise FixtureError(f"output folder already exists (choose a new one): {output}")
    manifest, blobs = plan_fixtures(scenario_ids, seed)
    manifest["created_at"] = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.parent / f".{output.name}.partial"
    if staging.exists():
        raise FixtureError(f"a partial folder from an earlier run exists, remove it first: {staging}")
    try:
        staging.mkdir()
        for path, data in blobs.items():
            target = staging.joinpath(*PurePosixPath(path).parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with open(target, "wb") as handle:
                handle.write(data)
        with open(staging / MANIFEST_FILE, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(manifest, handle, indent=2, sort_keys=True)
            handle.write("\n")
        staging.rename(output)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return manifest


def read_manifest(fixtures_dir):
    path = Path(fixtures_dir) / MANIFEST_FILE
    if not path.is_file():
        raise FixtureError(f"no {MANIFEST_FILE} in {fixtures_dir}")
    try:
        with open(path, encoding="utf-8") as handle:
            manifest = json.load(handle)
    except (OSError, ValueError) as error:
        raise FixtureError(f"cannot read {MANIFEST_FILE}: {error}") from error
    if not isinstance(manifest, dict) or manifest.get("schema") != FIXTURES_SCHEMA:
        raise FixtureError(f"{MANIFEST_FILE} is not a {FIXTURES_SCHEMA} manifest")
    return manifest


def _safe_relative(path):
    if not isinstance(path, str) or not path or "\\" in path:
        return False
    parts = PurePosixPath(path).parts
    return not PurePosixPath(path).is_absolute() and ".." not in parts and ":" not in parts[0]


def check_fixtures(fixtures_dir, deep=False):
    """Verify a fixtures folder (reads only). Returns a report with verdict PASS or FAIL."""
    root = Path(fixtures_dir)
    problems, warnings = [], []
    report = {"schema": FIXTURES_SCHEMA, "fixtures": root.name, "deep": bool(deep), "problems": problems, "warnings": warnings}
    try:
        manifest = read_manifest(root)
    except FixtureError as error:
        problems.append(str(error))
        report["verdict"] = "FAIL"
        return report
    entries = manifest.get("files")
    if not isinstance(entries, list):
        problems.append("manifest has no file list")
        report["verdict"] = "FAIL"
        return report
    core = {k: manifest.get(k) for k in ("schema", "generator_version", "seed", "scenarios", "files")}
    if _canonical(core) != manifest.get("fixtures_sha256"):
        problems.append("fixtures_sha256 does not match the manifest content")
    listed = set()
    for entry in entries:
        path = entry.get("path") if isinstance(entry, dict) else None
        if not _safe_relative(path):
            problems.append(f"unsafe path in manifest: {path!r}")
            continue
        listed.add(path)
        if entry.get("role") not in ROLES:
            problems.append(f"{path}: unknown role {entry.get('role')!r}")
        target = root.joinpath(*PurePosixPath(path).parts)
        if not target.is_file():
            problems.append(f"missing: {path}")
            continue
        with open(target, "rb") as handle:
            data = handle.read()
        if _sha(data) != entry.get("sha256"):
            problems.append(f"changed: {path}")
            continue
        if entry.get("role") in ("train", "test", "sample_submission", "truth", "scenario"):
            text = data.decode("utf-8", errors="replace")
            if ABSOLUTE.search(text):
                problems.append(f"absolute path inside: {path}")
    found = set()
    for item in root.rglob("*"):
        if item.is_file():
            rel = item.relative_to(root).as_posix()
            if rel != MANIFEST_FILE:
                found.add(rel)
    for extra in sorted(found - listed):
        problems.append(f"not in manifest: {extra}")
    for sid in manifest.get("scenarios") or []:
        try:
            cat.get_scenario(sid)
        except cat.CatalogError:
            warnings.append(f"scenario no longer in the catalog: {sid}")
    if deep and not problems:
        try:
            fresh, _ = plan_fixtures(manifest.get("scenarios"), manifest.get("seed", DEFAULT_SEED))
            if fresh["fixtures_sha256"] != manifest.get("fixtures_sha256"):
                problems.append("rebuilt in memory, the files differ (generator or catalog changed since they were written)")
        except (FixtureError, cat.CatalogError) as error:
            problems.append(f"cannot rebuild: {error}")
    report.update({
        "fixtures_sha256": manifest.get("fixtures_sha256"),
        "seed": manifest.get("seed"),
        "scenarios": list(manifest.get("scenarios") or []),
        "files": len(entries),
        "verdict": "FAIL" if problems else "PASS",
    })
    return report


def render_check(report):
    lines = [f"Fixtures check: {report['verdict']}  ({report.get('files', 0)} files, "
             f"{len(report.get('scenarios', []))} scenarios, seed {report.get('seed')}, deep={report['deep']})"]
    if report.get("fixtures_sha256"):
        lines.append(f"fixtures_sha256: {report['fixtures_sha256']}")
    lines += [f"  FAIL  {p}" for p in report["problems"][:50]]
    if len(report["problems"]) > 50:
        lines.append(f"  ... and {len(report['problems']) - 50} more")
    lines += [f"  WARN  {w}" for w in report["warnings"]]
    return "\n".join(lines)
