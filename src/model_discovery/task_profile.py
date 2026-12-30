"""Task profiles and query planning for model discovery (Stage 10, Phase 10.2).

A ``DiscoveryTaskProfile`` describes the competition task with a few
generic values: modality, task, class count, sample count, input size,
language, multilabel, and a memory budget. It can be built by hand or
from a Stage 3-9 profile / summary dict (``task_profile_from_mapping``),
which only copies these generic values.

``plan_queries`` turns a profile into Hub queries: one query per
pipeline tag without keywords (most downloaded models for the task) and
up to ``max_family_queries`` queries with an architecture family
keyword (for example ``efficientnet``) chosen for the task and the data
size. Only pipeline tags and family names from the fixed tables below
are sent; class names, sample counts, column names, paths, and language
are never put in a query. Every query is validated again by
``build_queries`` (Phase 10.1 privacy guard).
"""

import re
from dataclasses import asdict, dataclass

from src.model_discovery.hub_client import (
    TASK_ALIASES,
    DiscoveryQueryError,
    build_queries,
    resolve_pipeline_tags,
)
from src.model_discovery.model_card import MODALITIES, PIPELINE_TAG_MODALITY

PHASE_10_2 = "10.2"
LANGUAGE_PATTERN = re.compile(r"^[a-z]{2,3}$")
SMALL_DATA_SAMPLES = 2000
MEDIUM_DATA_SAMPLES = 20000

# Project task names (Stages 4-9) -> canonical task. Values with an
# underscore prefix such as "text_classification" carry the modality.
TASK_NAME_ALIASES = {
    "classification": "classification", "binary": "classification",
    "multiclass": "classification", "multilabel": "classification",
    "binary_classification": "classification", "multiclass_classification": "classification",
    "regression": "regression",
    "detection": "detection", "object_detection": "detection",
    "segmentation": "segmentation", "semantic_segmentation": "segmentation",
    "instance_segmentation": "segmentation",
    "asr": "asr", "speech_recognition": "asr", "transcription": "asr",
    "ner": "ner", "token_classification": "ner",
    "feature_extraction": "feature_extraction", "embedding": "feature_extraction",
    "forecasting": "forecasting", "time_series_forecasting": "forecasting",
    "vqa": "vqa", "captioning": "captioning",
}
MODALITY_ALIASES = {
    "image": "image", "vision": "image", "images": "image", "cv": "image",
    "text": "text", "nlp": "text",
    "audio": "audio", "speech": "audio",
    "video": "video",
    "tabular": "tabular", "table": "tabular", "csv": "tabular",
    "multimodal": "multimodal",
}

# Hub pipeline tags whose models are useful starting points for a task
# even if the tag differs (for example a fill-mask BERT fine-tuned for
# text classification). Used by the ranking (partial task match).
RELATED_PIPELINE_TAGS = {
    "image-classification": ("image-feature-extraction", "zero-shot-image-classification"),
    "object-detection": ("zero-shot-object-detection",),
    "image-segmentation": ("mask-generation",),
    "text-classification": ("fill-mask", "feature-extraction", "sentence-similarity",
                            "zero-shot-classification"),
    "token-classification": ("fill-mask", "feature-extraction"),
    "audio-classification": ("feature-extraction", "automatic-speech-recognition"),
    "automatic-speech-recognition": ("audio-classification",),
    "video-classification": ("image-classification", "image-feature-extraction"),
    "tabular-classification": ("tabular-regression",),
    "tabular-regression": ("tabular-classification",),
    "zero-shot-image-classification": ("image-text-to-text", "image-feature-extraction"),
    "image-text-to-text": ("zero-shot-image-classification", "visual-question-answering"),
}
# Tasks where the last layer is replaced by a new one for the competition labels.
# A general model is the starting point there; a classifier that was finished for
# other labels is not.
NEW_HEAD_TASKS = ("classification", "regression", "ner")

# General models that are always looked up for such a task, besides the search:
# the Hub lists them under other task tags than the finished classifiers.
KNOWN_BACKBONES = {
    "image": ("facebook/dinov2-base", "google/siglip2-base-patch16-224", "facebook/dinov2-small",
              "timm/convnext_tiny.in12k_ft_in1k"),
    "text": ("microsoft/deberta-v3-base", "answerdotai/ModernBERT-base", "FacebookAI/roberta-base"),
    "audio": ("MIT/ast-finetuned-audioset-10-10-0.4593", "openai/whisper-small", "facebook/w2v-bert-2.0",
              "facebook/wav2vec2-xls-r-300m", "facebook/hubert-base-ls960"),
    "video": ("facebook/vjepa2-vitl-fpc64-256", "MCG-NJU/videomae-base", "microsoft/xclip-base-patch32"),
}
MULTILINGUAL_BACKBONES = ("FacebookAI/xlm-roberta-base", "microsoft/mdeberta-v3-base")
LANGUAGE_BACKBONES = {"id": ("indobenchmark/indobert-base-p1", "LazarusNLP/NusaBERT-base",
                             "indolem/indobert-base-uncased")}
# Tag under which the Hub lists the general models, for one more search.
BACKBONE_TAGS = {"image": "image-feature-extraction", "text": "fill-mask"}

# Extra task aliases not in Phase 10.1 (regression on images/audio/video
# uses the classification models as backbones).
EXTRA_TASK_TAGS = {
    ("image", "regression"): ("image-classification", "image-feature-extraction"),
    ("audio", "regression"): ("audio-classification",),
    ("video", "regression"): ("video-classification",),
}

# Architecture families per (modality, task): (small-data list, large-data list).
# Names must pass the Phase 10.1 keyword guard.
ARCHITECTURE_FAMILIES = {
    ("image", "classification"): (("mobilenet", "efficientnet", "resnet", "convnext"),
                                  ("convnext", "vit", "efficientnet", "swin", "deit")),
    ("image", "regression"): (("efficientnet", "resnet", "convnext"), ("convnext", "vit", "efficientnet")),
    ("image", "detection"): (("yolo", "detr", "rt-detr"), ("rt-detr", "detr", "yolo")),
    ("image", "segmentation"): (("segformer", "deeplab", "unet"), ("segformer", "mask2former", "upernet")),
    ("text", "classification"): (("distilbert", "minilm", "deberta"), ("deberta", "roberta", "bert")),
    ("text", "regression"): (("distilbert", "minilm", "deberta"), ("deberta", "roberta", "bert")),
    ("text", "ner"): (("distilbert", "bert"), ("deberta", "roberta", "bert")),
    ("text", "feature_extraction"): (("minilm", "e5", "bge"), ("e5", "bge", "mpnet")),
    ("audio", "classification"): (("ast", "wav2vec2", "hubert"), ("ast", "beats", "wav2vec2", "hubert")),
    ("audio", "regression"): (("wav2vec2", "hubert"), ("wav2vec2", "hubert", "wavlm")),
    ("audio", "asr"): (("whisper", "wav2vec2"), ("whisper", "wav2vec2")),
    ("video", "classification"): (("videomae", "x-clip"), ("videomae", "timesformer", "vivit")),
    ("video", "regression"): (("videomae",), ("videomae", "timesformer")),
    ("tabular", "classification"): (("tabpfn",), ("tabpfn",)),
    ("tabular", "regression"): (("tabpfn",), ("tabpfn",)),
    ("multimodal", "classification"): (("clip", "siglip"), ("siglip", "clip", "blip")),
    ("multimodal", "vqa"): (("blip", "paligemma"), ("paligemma", "llava", "blip")),
    ("multimodal", "captioning"): (("blip", "git"), ("blip", "git")),
}
# Non-English text: multilingual families first; a few language-specific ones.
MULTILINGUAL_FAMILIES = ("xlm-roberta", "mdeberta", "labse")
LANGUAGE_FAMILIES = {"id": ("indobert",), "ar": ("arabert",), "zh": ("chinese-roberta",)}

# Family name -> substrings looked for in architectures / model_type / repo id.
FAMILY_TOKENS = {
    "mobilenet": ("mobilenet",), "efficientnet": ("efficientnet",), "resnet": ("resnet",),
    "convnext": ("convnext",), "vit": ("vit", "visiontransformer"), "swin": ("swin",),
    "deit": ("deit",), "yolo": ("yolo",), "detr": ("detr",), "rt-detr": ("rtdetr", "rt-detr"),
    "segformer": ("segformer",), "deeplab": ("deeplab",), "unet": ("unet",),
    "mask2former": ("mask2former",), "upernet": ("upernet",),
    "distilbert": ("distilbert",), "minilm": ("minilm",), "deberta": ("deberta",),
    "roberta": ("roberta",), "bert": ("bert",), "e5": ("e5-", "/e5"), "bge": ("bge",),
    "mpnet": ("mpnet",), "xlm-roberta": ("xlm-roberta", "xlmroberta"), "mdeberta": ("mdeberta",),
    "labse": ("labse",), "indobert": ("indobert",), "arabert": ("arabert",),
    "chinese-roberta": ("chinese-roberta",),
    "ast": ("audiospectrogram", "/ast-", "ast-finetuned"), "wav2vec2": ("wav2vec2",),
    "hubert": ("hubert",), "beats": ("beats",), "wavlm": ("wavlm",), "whisper": ("whisper",),
    "videomae": ("videomae",), "timesformer": ("timesformer",), "vivit": ("vivit",),
    "x-clip": ("xclip", "x-clip"), "tabpfn": ("tabpfn",), "clip": ("clip",), "siglip": ("siglip",),
    "blip": ("blip",), "paligemma": ("paligemma",), "llava": ("llava",), "git": ("/git-", "gitfor"),
}


# Hub pipeline tag -> (modality, canonical task), from the Phase 10.1 aliases.
HUB_TAG_TASKS = {}
for (_modality, _task), _tags in TASK_ALIASES.items():
    if len(_tags) == 1 and _modality != "multimodal":
        HUB_TAG_TASKS.setdefault(_tags[0], (_modality, TASK_NAME_ALIASES.get(_task, _task)))


class TaskProfileError(ValueError):
    """Raised for a profile that cannot be used for discovery."""


def _positive_int(value, name):
    if value is None:
        return None
    if isinstance(value, bool):
        raise TaskProfileError(f"{name} must be a positive integer")
    try:
        number = int(value)
    except (TypeError, ValueError) as error:
        raise TaskProfileError(f"{name} must be a positive integer") from error
    if number <= 0 or number != float(value):
        raise TaskProfileError(f"{name} must be a positive integer")
    return number


def _positive_float(value, name):
    if value is None:
        return None
    if isinstance(value, bool):
        raise TaskProfileError(f"{name} must be a positive number")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise TaskProfileError(f"{name} must be a positive number") from error
    if not number > 0 or number == float("inf"):
        raise TaskProfileError(f"{name} must be a positive number")
    return number


def normalize_task_name(modality, task):
    """Return (modality, canonical task) from project names like text_classification."""
    if modality is not None:
        modality = MODALITY_ALIASES.get(str(modality).strip().lower())
        if modality is None:
            raise TaskProfileError(f"unknown modality; use one of {MODALITIES}")
    text = str(task or "").strip().lower().replace("-", "_").replace(" ", "_")
    if not text:
        raise TaskProfileError("task is empty")
    for prefix, prefix_modality in (("image_", "image"), ("vision_", "image"), ("text_", "text"),
                                    ("nlp_", "text"), ("audio_", "audio"), ("video_", "video"),
                                    ("tabular_", "tabular"), ("multimodal_", "multimodal")):
        rest = text[len(prefix):]
        if text.startswith(prefix) and rest in TASK_NAME_ALIASES:
            if modality is not None and modality != prefix_modality:
                raise TaskProfileError(f"task {task!r} does not match modality {modality!r}")
            return prefix_modality, TASK_NAME_ALIASES[rest]
    hub_tag = text.replace("_", "-")
    if hub_tag in PIPELINE_TAG_MODALITY:
        canonical = HUB_TAG_TASKS.get(hub_tag)
        if canonical and (modality is None or modality == canonical[0]):
            return canonical
        return modality or PIPELINE_TAG_MODALITY[hub_tag], hub_tag
    if text not in TASK_NAME_ALIASES:
        raise TaskProfileError(f"unknown task {task!r}")
    if modality is None:
        raise TaskProfileError(f"task {task!r} needs a modality")
    return modality, TASK_NAME_ALIASES[text]


@dataclass(frozen=True)
class DiscoveryTaskProfile:
    modality: str
    task: str
    num_classes: int | None = None
    num_samples: int | None = None
    multilabel: bool = False
    image_size: tuple | None = None
    language: str | None = None
    memory_budget_gb: float | None = None
    max_parameters: int | None = None
    notes: tuple = ()

    def __post_init__(self):
        if self.modality not in MODALITIES:
            raise TaskProfileError(f"unknown modality {self.modality!r}")
        if self.language is not None and not LANGUAGE_PATTERN.match(self.language):
            raise TaskProfileError("language must be an ISO 639 code such as 'en' or 'id'")

    @property
    def data_size(self):
        if self.num_samples is None:
            return "unknown"
        if self.num_samples < SMALL_DATA_SAMPLES:
            return "small"
        if self.num_samples < MEDIUM_DATA_SAMPLES:
            return "medium"
        return "large"

    @property
    def preferred_max_parameters(self):
        """Explicit limit, else a soft preference from the data size."""
        if self.max_parameters is not None:
            return self.max_parameters
        return {"small": 100_000_000, "medium": 350_000_000}.get(self.data_size)

    def pipeline_tags(self):
        if self.task in PIPELINE_TAG_MODALITY:
            return (self.task,)
        extra = EXTRA_TASK_TAGS.get((self.modality, self.task))
        if extra:
            return extra
        return resolve_pipeline_tags(self.task, self.modality)

    @property
    def needs_new_head(self):
        return self.task in NEW_HEAD_TASKS and self.modality in KNOWN_BACKBONES

    def backbones(self):
        """Repo ids of the general models for this task."""
        if not self.needs_new_head:
            return ()
        if self.modality == "text" and self.language and self.language != "en":
            return LANGUAGE_BACKBONES.get(self.language, ()) + MULTILINGUAL_BACKBONES
        return KNOWN_BACKBONES[self.modality]

    def architecture_families(self):
        lists = ARCHITECTURE_FAMILIES.get((self.modality, self.task))
        if lists is None:
            return ()
        families = lists[0] if self.data_size in ("small", "unknown") else lists[1]
        if self.modality == "text" and self.language and self.language != "en":
            language_specific = LANGUAGE_FAMILIES.get(self.language, ())
            families = language_specific + MULTILINGUAL_FAMILIES + families
        return tuple(dict.fromkeys(families))

    def to_dict(self):
        data = asdict(self)
        data["image_size"] = list(self.image_size) if self.image_size else None
        data["notes"] = list(self.notes)
        data["data_size"] = self.data_size
        data["preferred_max_parameters"] = self.preferred_max_parameters
        return data


def build_task_profile(modality, task, num_classes=None, num_samples=None, multilabel=False,
                       image_size=None, language=None, memory_budget_gb=None,
                       max_parameters=None, gpu_vram_mb=None):
    modality, task = normalize_task_name(modality, task)
    notes = []
    budget = _positive_float(memory_budget_gb, "memory_budget_gb")
    if budget is None and gpu_vram_mb is not None:
        budget = round(_positive_float(gpu_vram_mb, "gpu_vram_mb") / 1024, 2)
        notes.append("memory budget taken from GPU VRAM")
    if image_size is not None:
        try:
            size = tuple(int(v) for v in image_size)
        except (TypeError, ValueError) as error:
            raise TaskProfileError("image_size must be (height, width)") from error
        if len(size) != 2 or min(size) <= 0:
            raise TaskProfileError("image_size must be (height, width)")
        image_size = size
    if language is not None:
        language = str(language).strip().lower() or None
    return DiscoveryTaskProfile(
        modality=modality, task=task,
        num_classes=_positive_int(num_classes, "num_classes"),
        num_samples=_positive_int(num_samples, "num_samples"),
        multilabel=bool(multilabel), image_size=image_size, language=language,
        memory_budget_gb=budget, max_parameters=_positive_int(max_parameters, "max_parameters"),
        notes=tuple(notes),
    )


def _first(mapping, *keys):
    for key in keys:
        value = mapping.get(key)
        if value is not None and value != "":
            return value
    return None


def task_profile_from_mapping(data):
    """Build a profile from a Stage 3-9 profile / summary / spec dict.

    Only generic values are read (modality, task, counts, image size,
    language, multilabel, memory). Everything else in the dict is
    ignored, so dataset content never reaches discovery.
    """
    if not isinstance(data, dict):
        raise TaskProfileError("profile must be a dict")
    modality = _first(data, "modality", "data_modality", "primary_modality")
    task = _first(data, "task", "task_type", "problem_type", "competition_task")
    num_classes = _first(data, "num_classes", "n_classes", "class_count", "number_of_classes")
    if num_classes is None and isinstance(data.get("classes"), (list, tuple)):
        num_classes = len(data["classes"]) or None
    if num_classes is None and isinstance(data.get("label_distribution"), dict):
        num_classes = len(data["label_distribution"]) or None
    num_samples = _first(data, "num_samples", "n_samples", "sample_count", "n_rows",
                         "row_count", "num_rows", "train_samples")
    image_size = _first(data, "image_size", "median_image_size")
    if image_size is None and data.get("height") and data.get("width"):
        image_size = (data["height"], data["width"])
    language = _first(data, "language", "detected_language", "text_language")
    return build_task_profile(
        modality, task, num_classes=num_classes, num_samples=num_samples,
        multilabel=bool(data.get("multilabel") or data.get("multi_label")),
        image_size=image_size, language=language,
        memory_budget_gb=_first(data, "memory_budget_gb"),
        max_parameters=_first(data, "max_parameters"),
        gpu_vram_mb=_first(data, "gpu_vram_mb"),
    )


@dataclass(frozen=True)
class QueryPlan:
    profile: DiscoveryTaskProfile
    queries: tuple = ()
    rationale: tuple = ()
    families: tuple = ()
    expected_pipeline_tags: tuple = ()
    related_pipeline_tags: tuple = ()
    backbones: tuple = ()

    def to_dict(self):
        return {"phase": PHASE_10_2, "profile": self.profile.to_dict(),
                "queries": [q.to_dict() for q in self.queries], "rationale": list(self.rationale),
                "families": list(self.families),
                "expected_pipeline_tags": list(self.expected_pipeline_tags),
                "related_pipeline_tags": list(self.related_pipeline_tags),
                "backbones": list(self.backbones)}


def plan_queries(profile, max_family_queries=3, limit=20, sort="downloads"):
    """Return a ``QueryPlan`` (validated queries + reasons) for a profile."""
    if not isinstance(profile, DiscoveryTaskProfile):
        raise TaskProfileError("profile must be a DiscoveryTaskProfile")
    if isinstance(max_family_queries, bool) or not isinstance(max_family_queries, int) \
            or not 0 <= max_family_queries <= 5:
        raise TaskProfileError("max_family_queries must be 0 to 5")
    tags = profile.pipeline_tags()
    related = tuple(dict.fromkeys(t for tag in tags for t in RELATED_PIPELINE_TAGS.get(tag, ())
                                  if t not in tags))
    families = profile.architecture_families()
    queries = []
    rationale = []
    for tag in tags:
        queries.extend(build_queries(tag, sort=sort, limit=limit))
        rationale.append(f"{tag}: top models by {sort}")
    for family in families[:max_family_queries]:
        try:
            queries.extend(build_queries(tags[0], keywords=[family], sort=sort, limit=limit))
        except DiscoveryQueryError:
            continue
        rationale.append(f"{tags[0]} + '{family}': family suited to {profile.data_size} data")
    backbones = profile.backbones()
    if backbones and max_family_queries:
        tag = BACKBONE_TAGS.get(profile.modality)
        if tag and tag not in tags:
            words = families[:1] if profile.language in LANGUAGE_FAMILIES else ()
            queries.extend(build_queries(tag, keywords=words, sort=sort, limit=limit))
            rationale.append(" + ".join([tag, *(f"'{w}'" for w in words)]) + ": general models to train further")
        rationale.append("looked up by name: " + ", ".join(backbones))
    if profile.language and profile.modality == "text":
        rationale.append(f"language '{profile.language}' is used for ranking only, not sent")
    return QueryPlan(profile=profile, queries=tuple(queries), rationale=tuple(rationale),
                     families=families, expected_pipeline_tags=tags, related_pipeline_tags=related,
                     backbones=backbones if max_family_queries else ())


def match_families(record, families=None):
    """Return the family names (from FAMILY_TOKENS) a record belongs to."""
    haystack = " ".join([record.repo_id, record.model_type or "", *record.architectures]).lower()
    haystack_compact = haystack.replace("_", "").replace(" ", "")
    names = families if families is not None else FAMILY_TOKENS.keys()
    found = []
    for name in names:
        tokens = FAMILY_TOKENS.get(name, (name,))
        if any(token in haystack or token in haystack_compact for token in tokens):
            found.append(name)
    # "bert" also matches distilbert / roberta / deberta; keep the most specific.
    if "bert" in found and any(f in found for f in ("distilbert", "roberta", "deberta", "xlm-roberta",
                                                   "mdeberta", "indobert", "arabert")):
        found.remove("bert")
    for general, specific in (("clip", "x-clip"), ("roberta", "xlm-roberta"), ("vit", "vivit"),
                              ("deberta", "mdeberta")):
        if general in found and specific in found:
            found.remove(general)
    return tuple(found)
