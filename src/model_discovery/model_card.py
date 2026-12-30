"""Normalised model-card records (Stage 10, Phase 10.1).

A ``ModelCardRecord`` is one model as seen by discovery, whatever the
source: the Hugging Face Hub metadata API (``normalize_hub_model``) or a
local folder that already holds the weights (``local_source``). The
record keeps only metadata: task / pipeline tag, architecture, license
text, files and sizes, revision, gated status, popularity, a rough
hardware estimate, and whether the weights are already on this machine.

Nothing here interprets the license or decides whether a model may be
used in a competition. ``competition_status`` is always ``UNKNOWN`` in
Phase 10.1, and UNKNOWN is never permission (see docs/ROADMAP.md,
Competition Compliance). License interpretation is Phase 10.3, the
competition policy is Phase 10.4, and the hardware fit check is
Phase 10.5.
"""

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

PHASE = "10.1"

SOURCE_HUGGINGFACE = "huggingface"
SOURCE_LOCAL = "local"
SOURCES = (SOURCE_HUGGINGFACE, SOURCE_LOCAL)

# Competition policy values (ROADMAP, Competition Compliance). Phase 10.1
# only stores UNKNOWN; the policy itself is NOT implemented here.
POLICY_ALLOWED = "ALLOWED"
POLICY_PROHIBITED = "PROHIBITED"
POLICY_RESTRICTED = "RESTRICTED"
POLICY_UNKNOWN = "UNKNOWN"
POLICY_STATUSES = (POLICY_ALLOWED, POLICY_PROHIBITED, POLICY_RESTRICTED, POLICY_UNKNOWN)
COMPETITION_NOTE_NOT_EVALUATED = (
    "Competition policy not evaluated (planned for Phase 10.4). "
    "UNKNOWN is not permission to use this model."
)

GATED_NONE = "none"
GATED_AUTO = "auto"
GATED_MANUAL = "manual"
GATED_UNKNOWN = "unknown"

WEIGHT_EXTENSIONS = {
    ".safetensors": "safetensors",
    ".bin": "pytorch_bin",
    ".pt": "pytorch",
    ".pth": "pytorch",
    ".ckpt": "checkpoint",
    ".h5": "keras_h5",
    ".keras": "keras",
    ".msgpack": "flax",
    ".onnx": "onnx",
    ".gguf": "gguf",
    ".tflite": "tflite",
    ".pb": "tensorflow_pb",
    ".ot": "rust_ot",
    ".mlmodel": "coreml",
}
# Preferred format for the weight-size estimate (avoids counting the same
# weights twice when a repository ships several formats).
WEIGHT_FORMAT_PREFERENCE = (
    "safetensors", "pytorch_bin", "pytorch", "checkpoint", "onnx",
    "keras_h5", "keras", "flax", "tensorflow_pb", "gguf", "tflite",
    "rust_ot", "coreml",
)

BYTES_PER_PARAMETER = {
    "F64": 8, "F32": 4, "BF16": 2, "F16": 2, "F8_E4M3": 1, "F8_E5M2": 1,
    "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1,
}
MEMORY_OVERHEAD = 1.2
GPU_RECOMMENDED_ABOVE_GB = 2.0

# Hugging Face pipeline tag -> modality. Unknown tags map to "other".
PIPELINE_TAG_MODALITY = {
    "image-classification": "image",
    "object-detection": "image",
    "image-segmentation": "image",
    "zero-shot-image-classification": "image",
    "zero-shot-object-detection": "image",
    "depth-estimation": "image",
    "image-feature-extraction": "image",
    "image-to-image": "image",
    "keypoint-detection": "image",
    "mask-generation": "image",
    "unconditional-image-generation": "image",
    "text-classification": "text",
    "token-classification": "text",
    "zero-shot-classification": "text",
    "question-answering": "text",
    "table-question-answering": "tabular",
    "summarization": "text",
    "translation": "text",
    "text-generation": "text",
    "text2text-generation": "text",
    "fill-mask": "text",
    "feature-extraction": "text",
    "sentence-similarity": "text",
    "text-ranking": "text",
    "audio-classification": "audio",
    "automatic-speech-recognition": "audio",
    "audio-to-audio": "audio",
    "text-to-speech": "audio",
    "text-to-audio": "audio",
    "voice-activity-detection": "audio",
    "video-classification": "video",
    "text-to-video": "video",
    "image-to-video": "video",
    "tabular-classification": "tabular",
    "tabular-regression": "tabular",
    "time-series-forecasting": "tabular",
    "image-text-to-text": "multimodal",
    "image-to-text": "multimodal",
    "text-to-image": "multimodal",
    "visual-question-answering": "multimodal",
    "document-question-answering": "multimodal",
    "video-text-to-text": "multimodal",
    "any-to-any": "multimodal",
    "audio-text-to-text": "multimodal",
}
MODALITIES = ("image", "text", "audio", "video", "tabular", "multimodal")


class ModelCardError(ValueError):
    """Raised for metadata that cannot be turned into a record."""


def utc_now_iso():
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def modality_for_pipeline_tag(tag):
    if not tag:
        return None
    return PIPELINE_TAG_MODALITY.get(str(tag).strip().lower(), "other")


def weight_format_for_path(path):
    name = str(path).replace("\\", "/").rsplit("/", 1)[-1].lower()
    for extension, kind in WEIGHT_EXTENSIONS.items():
        if name.endswith(extension):
            return kind
    return None


def _as_tuple(value):
    """Strings, lists, and None -> tuple of non-empty, de-duplicated strings."""
    if value is None:
        return ()
    if isinstance(value, (str, int, float)):
        values = [value]
    elif isinstance(value, (list, tuple, set)):
        values = list(value)
    else:
        return ()
    seen = []
    for item in values:
        if item is None or isinstance(item, (dict, list, tuple)):
            continue
        text = str(item).strip()
        if text and text not in seen:
            seen.append(text)
    return tuple(seen)


def _as_int(value):
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if isinstance(value, float) and value == value and value >= 0:
        return int(value)
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return None


@dataclass(frozen=True)
class ModelFile:
    path: str
    size_bytes: int | None = None
    weight_format: str | None = None

    @property
    def is_weight(self):
        return self.weight_format is not None


@dataclass(frozen=True)
class HardwareEstimate:
    """Rough memory estimate for inference. Not a fit check (Phase 10.5)."""

    parameter_count: int | None = None
    parameter_source: str = "none"
    dtype: str | None = None
    weight_bytes: int | None = None
    weight_bytes_source: str = "none"
    estimated_memory_gb: float | None = None
    gpu_recommended: bool | None = None
    confidence: str = "none"
    basis: str = "no parameter count and no weight file sizes"


def estimate_hardware(parameter_counts=None, files=()):
    """Estimate inference memory from safetensors parameter counts or file sizes.

    ``parameter_counts`` is a mapping dtype -> count (as reported by the
    Hub ``safetensors.parameters`` field). Memory = bytes of the weights x
    1.2 overhead. Activations, batch size, and sequence length are not
    included, so the confidence is ``low`` at best.
    """
    counts = {}
    if isinstance(parameter_counts, dict):
        for dtype, count in parameter_counts.items():
            number = _as_int(count)
            if number:
                counts[str(dtype).upper()] = number
    if counts:
        total = sum(counts.values())
        weight_bytes = sum(n * BYTES_PER_PARAMETER.get(d, 4) for d, n in counts.items())
        dtype = max(counts, key=counts.get)
        memory = round(weight_bytes * MEMORY_OVERHEAD / 1e9, 3)
        unknown = [d for d in counts if d not in BYTES_PER_PARAMETER]
        basis = "safetensors parameter count x bytes per dtype x %.1f overhead" % MEMORY_OVERHEAD
        if unknown:
            basis += "; unknown dtypes counted as 4 bytes: " + ", ".join(sorted(unknown))
        return HardwareEstimate(
            parameter_count=total, parameter_source="safetensors_metadata", dtype=dtype,
            weight_bytes=weight_bytes, weight_bytes_source="parameter_count",
            estimated_memory_gb=memory, gpu_recommended=memory > GPU_RECOMMENDED_ABOVE_GB,
            confidence="low", basis=basis,
        )
    by_format = {}
    for item in files:
        if item.weight_format and item.size_bytes:
            by_format[item.weight_format] = by_format.get(item.weight_format, 0) + item.size_bytes
    for kind in WEIGHT_FORMAT_PREFERENCE:
        if kind in by_format:
            weight_bytes = by_format[kind]
            memory = round(weight_bytes * MEMORY_OVERHEAD / 1e9, 3)
            return HardwareEstimate(
                weight_bytes=weight_bytes, weight_bytes_source="file_sizes:" + kind,
                estimated_memory_gb=memory, gpu_recommended=memory > GPU_RECOMMENDED_ABOVE_GB,
                confidence="low",
                basis="size of %s weight files x %.1f overhead (dtype unknown)" % (kind, MEMORY_OVERHEAD),
            )
    return HardwareEstimate()


def normalize_gated(value):
    if value is False or value is None:
        return GATED_NONE if value is False else GATED_UNKNOWN
    if value is True:
        return GATED_AUTO
    text = str(value).strip().lower()
    if text in ("false", "none", ""):
        return GATED_NONE
    if text in (GATED_AUTO, GATED_MANUAL):
        return text
    if text == "true":
        return GATED_AUTO
    return GATED_UNKNOWN


def extract_license(card_data, tags):
    """Return (license text or None, source). The text is not interpreted."""
    card_data = card_data if isinstance(card_data, dict) else {}
    values = _as_tuple(card_data.get("license"))
    if values:
        text = " OR ".join(v.lower() for v in values)
        name = card_data.get("license_name")
        if text == "other" and isinstance(name, str) and name.strip():
            text = "other:" + name.strip().lower()
        return text, "card_data"
    from_tags = [t.split(":", 1)[1].strip().lower() for t in tags
                 if t.lower().startswith("license:") and t.split(":", 1)[1].strip()]
    if from_tags:
        return " OR ".join(dict.fromkeys(from_tags)), "tags"
    return None, "missing"


def _tag_values(tags, prefix):
    return tuple(dict.fromkeys(
        t.split(":", 1)[1].strip() for t in tags
        if t.lower().startswith(prefix + ":") and t.split(":", 1)[1].strip()
    ))


def read_base_models(card_data, tags):
    """(repo ids of the base models, how the model was made from them or None).

    The Hub repeats a base model in tags such as
    ``base_model:finetune:owner/name``; the relation is not part of the id.
    """
    names, relation = [], card_data.get("base_model_relation")
    for value in _as_tuple(card_data.get("base_model")) + _tag_values(tags, "base_model"):
        head, _, rest = str(value).partition(":")
        if rest:
            relation, value = relation or head, rest
        names.append(value)
    return _as_tuple(names), str(relation).lower() if relation and names else None


@dataclass(frozen=True)
class ModelCardRecord:
    source: str
    repo_id: str
    revision: str | None = None
    requested_revision: str | None = None
    url: str | None = None
    author: str | None = None
    pipeline_tag: str | None = None
    modality: str | None = None
    library_name: str | None = None
    architectures: tuple = ()
    model_type: str | None = None
    license: str | None = None
    license_source: str = "missing"
    base_models: tuple = ()
    base_model_relation: str | None = None
    datasets: tuple = ()
    languages: tuple = ()
    tags: tuple = ()
    gated: str = GATED_UNKNOWN
    private: bool | None = None
    disabled: bool | None = None
    downloads: int | None = None
    likes: int | None = None
    created_at: str | None = None
    last_modified: str | None = None
    files: tuple = ()
    weight_formats: tuple = ()
    has_safetensors: bool = False
    hardware: HardwareEstimate = field(default_factory=HardwareEstimate)
    weights_available_locally: bool = False
    local_path: str | None = None
    competition_status: str = POLICY_UNKNOWN
    competition_note: str = COMPETITION_NOTE_NOT_EVALUATED
    warnings: tuple = ()
    retrieved_at: str | None = None
    from_cache: bool = False
    phase: str = PHASE

    def __post_init__(self):
        if self.source not in SOURCES:
            raise ModelCardError(f"unknown source: {self.source!r}")
        if not self.repo_id:
            raise ModelCardError("repo_id is empty")
        if self.competition_status not in POLICY_STATUSES:
            raise ModelCardError(f"unknown competition status: {self.competition_status!r}")

    @property
    def is_usable_for_competition(self):
        """Always False unless a verified policy said ALLOWED (never in 10.1)."""
        return self.competition_status == POLICY_ALLOWED

    def to_dict(self):
        data = asdict(self)
        data["files"] = [asdict(f) for f in self.files]
        for key in ("architectures", "base_models", "datasets", "languages",
                    "tags", "weight_formats", "warnings"):
            data[key] = list(data[key])
        return data

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict):
            raise ModelCardError("record must be a dict")
        values = dict(data)
        values["files"] = tuple(
            ModelFile(path=str(f.get("path")), size_bytes=_as_int(f.get("size_bytes")),
                      weight_format=f.get("weight_format"))
            for f in values.get("files") or () if isinstance(f, dict)
        )
        hardware = values.get("hardware")
        values["hardware"] = HardwareEstimate(**hardware) if isinstance(hardware, dict) else HardwareEstimate()
        for key in ("architectures", "base_models", "datasets", "languages",
                    "tags", "weight_formats", "warnings"):
            values[key] = tuple(values.get(key) or ())
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in values.items() if k in known})

    def with_local_weights(self, local_path):
        values = {k: getattr(self, k) for k in self.__dataclass_fields__}
        values["weights_available_locally"] = True
        values["local_path"] = str(local_path)
        return ModelCardRecord(**values)


def files_from_siblings(siblings):
    files = []
    for sibling in siblings or ():
        if not isinstance(sibling, dict):
            continue
        name = sibling.get("rfilename") or sibling.get("path")
        if not isinstance(name, str) or not name:
            continue
        size = _as_int(sibling.get("size"))
        lfs = sibling.get("lfs")
        if size is None and isinstance(lfs, dict):
            size = _as_int(lfs.get("size"))
        files.append(ModelFile(path=name, size_bytes=size, weight_format=weight_format_for_path(name)))
    return tuple(sorted(files, key=lambda f: f.path))


def normalize_hub_model(raw, *, requested_revision=None, retrieved_at=None,
                        from_cache=False, endpoint="https://huggingface.co"):
    """Turn one Hugging Face ``/api/models`` JSON object into a record.

    Missing or malformed fields become ``None`` / empty values plus a
    warning; the function never guesses a license or a task.
    """
    if not isinstance(raw, dict):
        raise ModelCardError("model metadata must be a JSON object")
    repo_id = raw.get("id") or raw.get("modelId")
    if not isinstance(repo_id, str) or not repo_id.strip():
        raise ModelCardError("model metadata has no id")
    repo_id = repo_id.strip()
    warnings = []
    tags = _as_tuple(raw.get("tags"))
    card_data = raw.get("cardData") if isinstance(raw.get("cardData"), dict) else {}
    config = raw.get("config") if isinstance(raw.get("config"), dict) else {}

    pipeline_tag = raw.get("pipeline_tag")
    pipeline_tag = pipeline_tag.strip().lower() if isinstance(pipeline_tag, str) and pipeline_tag.strip() else None
    if pipeline_tag is None:
        warnings.append("no pipeline_tag: task is unknown")

    license_text, license_source = extract_license(card_data, tags)
    if license_text is None:
        warnings.append("no license in model card or tags")

    files = files_from_siblings(raw.get("siblings"))
    if not files:
        warnings.append("file list not available (request model info for files)")
    elif any(f.is_weight and f.size_bytes is None for f in files):
        warnings.append("weight file sizes not available")
    weight_formats = tuple(sorted({f.weight_format for f in files if f.weight_format}))

    safetensors = raw.get("safetensors") if isinstance(raw.get("safetensors"), dict) else {}
    hardware = estimate_hardware(safetensors.get("parameters"), files)

    gated = normalize_gated(raw.get("gated")) if "gated" in raw else GATED_UNKNOWN
    if gated in (GATED_AUTO, GATED_MANUAL):
        warnings.append(f"gated model ({gated}): access must be requested; terms not checked")
    revision = raw.get("sha") if isinstance(raw.get("sha"), str) and raw.get("sha") else None
    if revision is None:
        warnings.append("no commit sha: revision cannot be pinned")
    if raw.get("disabled") is True:
        warnings.append("model is disabled on the Hub")

    base_models, relation = read_base_models(card_data, tags)
    datasets = _as_tuple(card_data.get("datasets")) or _tag_values(tags, "dataset")
    languages = _as_tuple(card_data.get("language"))
    architectures = _as_tuple(config.get("architectures"))
    model_type = config.get("model_type") if isinstance(config.get("model_type"), str) else None
    library = raw.get("library_name") if isinstance(raw.get("library_name"), str) else None
    author = raw.get("author") if isinstance(raw.get("author"), str) else (
        repo_id.split("/", 1)[0] if "/" in repo_id else None)

    return ModelCardRecord(
        source=SOURCE_HUGGINGFACE,
        repo_id=repo_id,
        revision=revision,
        requested_revision=requested_revision,
        url=f"{endpoint.rstrip('/')}/{repo_id}",
        author=author,
        pipeline_tag=pipeline_tag,
        modality=modality_for_pipeline_tag(pipeline_tag),
        library_name=library,
        architectures=architectures,
        model_type=model_type,
        license=license_text,
        license_source=license_source,
        base_models=base_models,
        base_model_relation=relation,
        datasets=datasets,
        languages=languages,
        tags=tags,
        gated=gated,
        private=raw.get("private") if isinstance(raw.get("private"), bool) else None,
        disabled=raw.get("disabled") if isinstance(raw.get("disabled"), bool) else None,
        downloads=_as_int(raw.get("downloads")),
        likes=_as_int(raw.get("likes")),
        created_at=raw.get("createdAt") if isinstance(raw.get("createdAt"), str) else None,
        last_modified=raw.get("lastModified") if isinstance(raw.get("lastModified"), str) else None,
        files=files,
        weight_formats=weight_formats,
        has_safetensors="safetensors" in weight_formats,
        hardware=hardware,
        warnings=tuple(warnings),
        retrieved_at=retrieved_at or utc_now_iso(),
        from_cache=bool(from_cache),
    )
