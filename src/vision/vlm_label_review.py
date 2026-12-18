"""Stage 5 add-on: suggest-only image label review with a local vision LLM.

The model (default: Qwen3-VL 8B Instruct in LM Studio) looks at one image at
a time and proposes a class.  Nothing here edits the original labels:

* the labels CSV is only opened for reading;
* results go to NEW files in ``output_dir`` (suggestions CSV, audit JSONL,
  summary JSON), and existing results are never overwritten (use resume);
* every row that is not a plain agreement is marked ``needs_human_review``.

A person decides which suggestions to accept.  Usage::

    python -m src.vision.vlm_label_review check --probe
    python -m src.vision.vlm_label_review review --labels data/x/labels.csv \
        --images data/x/images --out reports/vlm_label_review/x --limit 50

Settings live in ``config/vision_labeling.json`` (separate from ``app.json``;
the chat model and the agent model are not touched).
"""

import argparse
import base64
import csv
import hashlib
import io
import json
import mimetypes
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from src.router.factory import validate_local_base_url

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "config" / "vision_labeling.json"

DEFAULT_CONFIG = {
    "provider": "lm_studio",
    "base_url": "http://localhost:1235/v1",
    "model": "qwen3-vl-8b-instruct",
    "timeout_seconds": 180,
    "temperature": 0.0,
    "max_tokens": 160,
    "max_image_side": 768,
    "batch_size": 8,
    "max_images_per_run": 200,
    "min_confidence": 0.7,
    "use_json_schema": True,
}

SUGGESTIONS_FILE = "label_review_suggestions.csv"
AUDIT_FILE = "label_review_audit.jsonl"
SUMMARY_FILE = "label_review_summary.json"
UNCERTAIN = "uncertain"
SUGGESTION_COLUMNS = [
    "row_index", "image", "original_label", "suggested_label",
    "confidence", "status", "needs_human_review", "reason",
    "image_sha256", "model",
]
IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".gif",
                              ".tif", ".tiff", ".webp"})
_MAX_RAW_AUDIT_CHARS = 2000
# 32x32 solid red PNG, used by ``check --probe`` to prove the model sees images.
_PROBE_PNG = ("iVBORw0KGgoAAAANSUhEUgAAACAAAAAgCAIAAAD8GO2jAAAAKklEQVR4nGO4IyJC"
              "U8QwasGoBaMWjFowasGoBaMWjFowasGoBaMWDBULAJ3LED3QqzauAAAAAElFTkSu"
              "QmCC")


# ---------------------------------------------------------------- config
def _number(value, name, low, high, integer=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"vision_labeling.{name} must be a number.")
    if integer and int(value) != value:
        raise ValueError(f"vision_labeling.{name} must be a whole number.")
    if not low <= value <= high:
        raise ValueError(f"vision_labeling.{name} must be between {low} and {high}.")
    return int(value) if integer else float(value)


def load_vision_labeling_config(path=None, overrides=None):
    """Return the validated config (defaults + file + overrides)."""
    config = dict(DEFAULT_CONFIG)
    config_path = Path(path) if path is not None else CONFIG_PATH
    if config_path.exists():
        with config_path.open("r", encoding="utf-8-sig") as handle:
            loaded = json.load(handle)
        if not isinstance(loaded, dict):
            raise ValueError("vision_labeling config must be a JSON object.")
        config.update({k: v for k, v in loaded.items() if not k.startswith("_")})
    if overrides:
        config.update({k: v for k, v in overrides.items() if v is not None})

    if config["provider"] != "lm_studio":
        raise ValueError("vision_labeling.provider must be 'lm_studio'.")
    config["base_url"] = validate_local_base_url(config["base_url"])
    if not isinstance(config["model"], str) or not config["model"].strip():
        raise ValueError("vision_labeling.model must be a non-empty string.")
    config["model"] = config["model"].strip()
    config["timeout_seconds"] = _number(config["timeout_seconds"], "timeout_seconds", 5, 1800)
    config["temperature"] = _number(config["temperature"], "temperature", 0, 2)
    config["max_tokens"] = _number(config["max_tokens"], "max_tokens", 16, 2048, True)
    config["max_image_side"] = _number(config["max_image_side"], "max_image_side", 64, 2048, True)
    config["batch_size"] = _number(config["batch_size"], "batch_size", 1, 64, True)
    config["max_images_per_run"] = _number(config["max_images_per_run"], "max_images_per_run", 1, 100000, True)
    config["min_confidence"] = _number(config["min_confidence"], "min_confidence", 0, 1)
    if not isinstance(config["use_json_schema"], bool):
        raise ValueError("vision_labeling.use_json_schema must be true or false.")
    return config


# ---------------------------------------------------------------- client
class VisionLabelClient:
    """Minimal OpenAI-compatible client for a local LM Studio vision model."""

    def __init__(self, base_url, model, timeout=180, temperature=0.0,
                 max_tokens=160, use_json_schema=True):
        self.base_url = validate_local_base_url(base_url)
        self.model = model
        self.timeout = timeout
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.use_json_schema = use_json_schema

    @classmethod
    def from_config(cls, config):
        return cls(config["base_url"], config["model"], config["timeout_seconds"],
                   config["temperature"], config["max_tokens"], config["use_json_schema"])

    def _request(self, endpoint, payload=None):
        data = None
        headers = {}
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        request = Request(f"{self.base_url}/{endpoint}", data=data, headers=headers)
        try:
            with urlopen(request, timeout=self.timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"LM Studio HTTP error {error.code}: {detail[:500]}") from error
        except URLError as error:
            raise ConnectionError(f"Cannot connect to LM Studio: {error}") from error

    def list_models(self):
        result = self._request("models")
        return [item.get("id") for item in result.get("data", []) if isinstance(item, dict)]

    def complete(self, messages, json_schema=None):
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stream": False,
        }
        if json_schema is not None and self.use_json_schema:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "label_review", "strict": True, "schema": json_schema},
            }
        try:
            result = self._request("chat/completions", payload)
        except RuntimeError:
            if "response_format" not in payload:
                raise
            payload.pop("response_format")  # older servers: plain prompt only
            result = self._request("chat/completions", payload)
        try:
            content = result["choices"][0]["message"].get("content")
        except (KeyError, IndexError, TypeError, AttributeError) as error:
            raise RuntimeError("LM Studio returned an invalid completion.") from error
        return content if isinstance(content, str) else ""


# ---------------------------------------------------------------- images
def encode_image(path, max_side):
    """Return (data_uri, sha256_of_original_file). Downscales with Pillow if present."""
    raw = Path(path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    try:
        from PIL import Image
    except ImportError:
        Image = None
    if Image is not None:
        with Image.open(io.BytesIO(raw)) as image:
            image = image.convert("RGB")
            image.thumbnail((max_side, max_side))
            buffer = io.BytesIO()
            image.save(buffer, format="JPEG", quality=90)
        payload, mime = buffer.getvalue(), "image/jpeg"
    else:
        if len(raw) > 4 * 1024 * 1024:
            raise ValueError("image over 4 MB and Pillow is not installed to downscale it")
        payload = raw
        mime = mimetypes.guess_type(str(path))[0] or "image/png"
    return f"data:{mime};base64,{base64.b64encode(payload).decode('ascii')}", digest


# ---------------------------------------------------------------- prompt + parsing
def answer_schema(class_names):
    return {
        "type": "object",
        "properties": {
            "label": {"type": "string", "enum": list(class_names) + [UNCERTAIN]},
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
            "reason": {"type": "string", "maxLength": 200},
        },
        "required": ["label", "confidence", "reason"],
        "additionalProperties": False,
    }


def build_messages(class_names, data_uri):
    classes = ", ".join(class_names)
    instruction = (
        "You review image classification labels. Look at the image and choose the ONE "
        f"class that fits best from this list: {classes}. If none fits or you cannot tell, "
        f"answer \"{UNCERTAIN}\". Reply with JSON only: "
        "{\"label\": \"<class>\", \"confidence\": <0..1>, \"reason\": \"<max 20 words>\"}."
    )
    return [
        {"role": "system", "content": "You are a careful image annotator. Answer with JSON only."},
        {"role": "user", "content": [
            {"type": "text", "text": instruction},
            {"type": "image_url", "image_url": {"url": data_uri}},
        ]},
    ]


def parse_vlm_answer(text, class_names):
    """Return {label, confidence, reason, parse_ok}; never raises."""
    cleaned = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()
    match = re.search(r"\{.*\}", cleaned, flags=re.S)
    data = None
    if match:
        try:
            data = json.loads(match.group(0))
        except ValueError:
            data = None
    if not isinstance(data, dict):
        return {"label": UNCERTAIN, "confidence": 0.0, "reason": "unparseable answer", "parse_ok": False}
    by_lower = {str(name).lower(): name for name in class_names}
    label = by_lower.get(str(data.get("label", "")).strip().lower(), UNCERTAIN)
    try:
        confidence = float(data.get("confidence", 0))
    except (TypeError, ValueError):
        confidence = 0.0
    if confidence != confidence:  # NaN
        confidence = 0.0
    confidence = min(max(confidence, 0.0), 1.0)
    reason = " ".join(str(data.get("reason", "")).split())[:200]
    return {"label": label, "confidence": confidence, "reason": reason, "parse_ok": True}


def classify_status(original_label, answer, min_confidence):
    if answer["label"] == UNCERTAIN:
        return UNCERTAIN
    if answer["label"] == original_label:
        return "agree"
    if answer["confidence"] >= min_confidence:
        return "suggest_fix"
    return "disagree_low_confidence"


# ---------------------------------------------------------------- data
def read_label_table(labels_csv, image_col, label_col):
    with Path(labels_csv).open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        for column in (image_col, label_col):
            if column not in fields:
                raise ValueError(f"column '{column}' not in {labels_csv} (columns: {fields})")
        return [{"row_index": index, "image": (row.get(image_col) or "").strip(),
                 "label": (row.get(label_col) or "").strip()}
                for index, row in enumerate(reader)]


def _sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _resolve_image(images_root, relative):
    root = Path(images_root).resolve()
    candidate = (root / relative).resolve()
    if candidate != root and root not in candidate.parents:
        raise ValueError("image path escapes the images folder")
    if candidate.suffix.lower() not in IMAGE_EXTENSIONS:
        raise ValueError(f"not an image extension: {candidate.suffix}")
    if not candidate.is_file():
        raise FileNotFoundError("image file not found")
    return candidate


# ---------------------------------------------------------------- review
def review_labels(labels_csv, images_root, output_dir, *, config=None, client=None,
                  image_col="image", label_col="label", classes=None, limit=None,
                  resume=False, progress=None):
    """Ask the vision model about each image and write suggestion files.

    Returns the summary dict. The labels CSV and the images are never modified.
    """
    config = config or load_vision_labeling_config()
    labels_csv = Path(labels_csv).resolve()
    output_dir = Path(output_dir).resolve()
    out_paths = {name: output_dir / name for name in (SUGGESTIONS_FILE, AUDIT_FILE, SUMMARY_FILE)}
    if labels_csv in out_paths.values():
        raise ValueError("output would overwrite the labels file; choose another --out folder")
    if not resume and any(path.exists() for path in out_paths.values()):
        raise FileExistsError(f"results already exist in {output_dir}; use --resume or a new --out folder")

    labels_sha_before = _sha256_file(labels_csv)
    rows = read_label_table(labels_csv, image_col, label_col)
    class_names = list(classes) if classes else sorted({r["label"] for r in rows if r["label"]})
    if len(class_names) < 2:
        raise ValueError("need at least 2 classes (from --classes or the label column)")
    if UNCERTAIN in class_names:
        raise ValueError(f"'{UNCERTAIN}' cannot be a class name")

    done = set()
    if resume and out_paths[SUGGESTIONS_FILE].exists():
        with out_paths[SUGGESTIONS_FILE].open("r", encoding="utf-8", newline="") as handle:
            done = {int(r["row_index"]) for r in csv.DictReader(handle)}
    cap = config["max_images_per_run"] if limit is None else min(int(limit), config["max_images_per_run"])
    todo = [r for r in rows if r["row_index"] not in done][:cap]

    client = client or VisionLabelClient.from_config(config)
    schema = answer_schema(class_names)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_header = not out_paths[SUGGESTIONS_FILE].exists()
    counts = {}
    started = time.monotonic()
    batch = []

    def flush(sugg_handle, audit_handle):
        writer = csv.DictWriter(sugg_handle, fieldnames=SUGGESTION_COLUMNS)
        for suggestion, audit in batch:
            writer.writerow(suggestion)
            audit_handle.write(json.dumps(audit, ensure_ascii=False) + "\n")
        sugg_handle.flush()
        audit_handle.flush()
        batch.clear()

    with out_paths[SUGGESTIONS_FILE].open("a", encoding="utf-8", newline="") as sugg_handle, \
            out_paths[AUDIT_FILE].open("a", encoding="utf-8") as audit_handle:
        if write_header:
            csv.DictWriter(sugg_handle, fieldnames=SUGGESTION_COLUMNS).writeheader()
        for position, row in enumerate(todo, 1):
            audit = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                     "row_index": row["row_index"], "image": row["image"],
                     "original_label": row["label"], "model": config["model"]}
            suggestion = {"row_index": row["row_index"], "image": row["image"],
                          "original_label": row["label"], "suggested_label": "",
                          "confidence": "", "status": "error", "needs_human_review": "yes",
                          "reason": "", "image_sha256": "", "model": config["model"]}
            t0 = time.monotonic()
            try:
                image_path = _resolve_image(images_root, row["image"])
                data_uri, digest = encode_image(image_path, config["max_image_side"])
                suggestion["image_sha256"] = audit["image_sha256"] = digest
                raw = client.complete(build_messages(class_names, data_uri), schema)
                audit["raw_response"] = raw[:_MAX_RAW_AUDIT_CHARS]
                answer = parse_vlm_answer(raw, class_names)
                status = classify_status(row["label"], answer, config["min_confidence"])
                if not answer["parse_ok"]:
                    status = "error"
                suggestion.update({"suggested_label": answer["label"],
                                   "confidence": f"{answer['confidence']:.2f}",
                                   "status": status, "reason": answer["reason"],
                                   "needs_human_review": "no" if status == "agree" else "yes"})
            except ConnectionError:
                raise
            except Exception as error:  # one bad image must not stop the run
                suggestion["reason"] = f"{type(error).__name__}: {error}"[:200]
                audit["error"] = suggestion["reason"]
            audit["status"] = suggestion["status"]
            audit["elapsed_seconds"] = round(time.monotonic() - t0, 2)
            counts[suggestion["status"]] = counts.get(suggestion["status"], 0) + 1
            batch.append((suggestion, audit))
            if len(batch) >= config["batch_size"]:
                flush(sugg_handle, audit_handle)
            if progress:
                progress(position, len(todo), suggestion)
        flush(sugg_handle, audit_handle)

    if _sha256_file(labels_csv) != labels_sha_before:
        raise RuntimeError("labels file changed during the run (by another program?)")

    summary = {
        "module": "vision.vlm_label_review",
        "mode": "suggest_only",
        "model": config["model"],
        "labels_csv": str(labels_csv),
        "labels_csv_sha256": labels_sha_before,
        "labels_csv_unchanged": True,
        "classes": class_names,
        "rows_total": len(rows),
        "rows_reviewed_this_run": len(todo),
        "rows_reviewed_total": len(done) + len(todo),
        "status_counts_this_run": counts,
        "min_confidence": config["min_confidence"],
        "seconds": round(time.monotonic() - started, 1),
        "outputs": {name: str(path) for name, path in out_paths.items()},
        "note": "Suggestions only. Original labels were not changed; review rows with needs_human_review=yes.",
    }
    out_paths[SUMMARY_FILE].write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


# ---------------------------------------------------------------- check
def check_model(config=None, client=None, probe=False):
    config = config or load_vision_labeling_config()
    client = client or VisionLabelClient.from_config(config)
    report = {"base_url": config["base_url"], "model": config["model"]}
    models = client.list_models()
    report["models_available"] = models
    report["model_found"] = config["model"] in models
    if probe and report["model_found"]:
        messages = [{"role": "user", "content": [
            {"type": "text", "text": "What is the main color of this image? Answer with one word."},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + _PROBE_PNG}},
        ]}]
        answer = client.complete(messages)
        report["probe_answer"] = answer.strip()[:100]
        report["vision_ok"] = "red" in answer.lower()
    return report


# ---------------------------------------------------------------- CLI
def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m src.vision.vlm_label_review",
                                     description="Suggest-only image label review with a local vision LLM.")
    parser.add_argument("--config", default=None, help="path to vision_labeling.json")
    parser.add_argument("--model", default=None, help="override the model id")
    parser.add_argument("--no-switch", action="store_true",
                        help="do not load/unload LM Studio models (config/models.json)")
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("check", help="check LM Studio and the vision model")
    check.add_argument("--probe", action="store_true", help="send a tiny red test image")
    review = sub.add_parser("review", help="review labels and write suggestions")
    review.add_argument("--labels", required=True)
    review.add_argument("--images", required=True)
    review.add_argument("--out", required=True)
    review.add_argument("--image-col", default="image")
    review.add_argument("--label-col", default="label")
    review.add_argument("--classes", default=None, help="comma separated; default: from the label column")
    review.add_argument("--limit", type=int, default=None)
    review.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)

    from src.router.model_manager import profile_model_id, switch_for_task
    config = load_vision_labeling_config(args.config, {"model": args.model or profile_model_id("vision")})
    try:
        if not args.no_switch:
            print(switch_for_task("vision", model_id=config["model"]))
        if args.command == "check":
            report = check_model(config, probe=args.probe)
            print(json.dumps(report, indent=2, ensure_ascii=False))
            if not report["model_found"]:
                print(f"Model '{config['model']}' is not loaded. Load it in LM Studio, or set 'model' "
                      "in config/vision_labeling.json to one of models_available.")
                return 1
            if args.probe and not report.get("vision_ok"):
                print("The model answered but did not see the image. In LM Studio the model needs the "
                      "eye (vision) icon; re-download it with its mmproj file.")
                return 1
            return 0

        def progress(i, n, s):
            print(f"[{i}/{n}] {s['status']:<24} {s['image']} -> {s['suggested_label']} {s['confidence']}")

        classes = [c.strip() for c in args.classes.split(",") if c.strip()] if args.classes else None
        summary = review_labels(args.labels, args.images, args.out, config=config,
                                image_col=args.image_col, label_col=args.label_col,
                                classes=classes, limit=args.limit, resume=args.resume,
                                progress=progress)
        print(json.dumps({k: summary[k] for k in ("rows_reviewed_this_run", "rows_reviewed_total",
                                                  "status_counts_this_run", "outputs", "note")},
                         indent=2, ensure_ascii=False))
        return 0
    except (ConnectionError, FileExistsError, ValueError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
