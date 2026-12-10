"""Offline model knowledge base (Stage 11, Phase 11.2).

Two curated, offline tables. Nothing is fetched from the network.

* ``FAMILY_PROFILES``: architecture families that Stage 10 can discover
  (the family names of ``src.model_discovery.task_profile``), with the
  modality and tasks they suit, a typical parameter range, typical input,
  a speed tier, the data sizes they usually suit, strengths, weaknesses,
  and practical notes. Used to annotate a recommended model and to warn,
  for example, when a data-hungry family is picked for a small dataset.
* ``BASELINES``: methods that need NO pretrained weights (gradient
  boosting, linear models on TF-IDF, MFCC + classical models, a small CNN
  trained from scratch, ...). They give a score floor to beat, and they
  are the fallback when the competition policy prohibits pretrained
  models. Where this project already has a module for a baseline, its
  path is named (``project_module``).

The tables are rules of thumb collected at delivery time (December
2026), not benchmark results. Parameter ranges are typical published
sizes of the common checkpoints. Evidence from your own experiments
(Phase 11.4) outranks these hints.
"""

import re
from dataclasses import asdict, dataclass

PHASE_11_2 = "11.2"
SPEED_TIERS = ("fast", "medium", "slow")
DATA_SIZES = ("small", "medium", "large")


class KnowledgeError(ValueError):
    """Invalid knowledge-base query."""


@dataclass(frozen=True)
class FamilyProfile:
    family: str
    modality: str
    tasks: tuple
    params_m: tuple            # (typical smallest, typical largest) in millions
    typical_input: str
    speed: str
    data_sizes: tuple          # data sizes the family usually suits
    strengths: tuple
    weaknesses: tuple
    notes: tuple = ()
    tokens: tuple = ()         # extra substrings for matching (besides the family name)

    def to_dict(self):
        data = asdict(self)
        for key in ("tasks", "params_m", "data_sizes", "strengths", "weaknesses", "notes", "tokens"):
            data[key] = list(data[key])
        return data


@dataclass(frozen=True)
class Baseline:
    baseline_id: str
    name: str
    modality: str
    tasks: tuple
    data_sizes: tuple
    speed: str
    dependencies: tuple
    description: str
    strengths: tuple
    weaknesses: tuple
    project_module: str | None = None
    priority: int = 50         # lower = suggested first

    def to_dict(self):
        data = asdict(self)
        for key in ("tasks", "data_sizes", "dependencies", "strengths", "weaknesses"):
            data[key] = list(data[key])
        data["requires_pretrained"] = False
        return data


def _f(family, modality, tasks, params_m, typical_input, speed, data_sizes, strengths, weaknesses,
       notes=(), tokens=()):
    return FamilyProfile(family, modality, tuple(tasks), tuple(params_m), typical_input, speed,
                         tuple(data_sizes), tuple(strengths), tuple(weaknesses), tuple(notes), tuple(tokens))


ALL_SIZES = DATA_SIZES
SMALL_MEDIUM = ("small", "medium")
MEDIUM_LARGE = ("medium", "large")

FAMILY_PROFILES = {p.family: p for p in (
    # ---------------------------------------------------------------- image
    _f("mobilenet", "image", ("classification", "regression"), (2, 6), "224x224 RGB", "fast", ALL_SIZES,
       ("very small and fast; trains on CPU or a small GPU", "good first baseline for small data"),
       ("lower accuracy ceiling than larger CNNs or transformers",),
       ("v3-small / v3-large and v2 checkpoints are common; use ImageNet normalisation",)),
    _f("efficientnet", "image", ("classification", "regression"), (5, 66), "224-600 px (grows with b0..b7)",
       "medium", ALL_SIZES,
       ("strong accuracy per parameter", "b0-b3 fit modest GPUs"),
       ("larger variants need high resolution and memory", "depthwise convolutions can be slow on CPU"),
       ("start with b0 at 224 px; raise resolution only if validation improves",)),
    _f("resnet", "image", ("classification", "regression"), (11, 60), "224x224 RGB", "medium", ALL_SIZES,
       ("robust, well understood, many checkpoints", "fine-tunes reliably with plain SGD or AdamW"),
       ("less accurate than ConvNeXt / EfficientNet at the same size",),
       ("resnet-18/34 for small data, resnet-50 as the classic default",)),
    _f("convnext", "image", ("classification", "regression"), (28, 200), "224x224 RGB (384 for some)",
       "medium", MEDIUM_LARGE,
       ("modern CNN with transformer-level accuracy", "works well with standard augmentation"),
       ("tiny is already about 28M parameters", "can overfit very small datasets"),
       ("convnext-tiny is a strong default for medium data",)),
    _f("vit", "image", ("classification", "regression"), (5, 630), "224x224 RGB, 16x16 patches", "medium",
       MEDIUM_LARGE,
       ("excellent when pretrained on large data", "scales well with data and resolution"),
       ("data hungry: tends to overfit small datasets without strong augmentation",
        "memory grows quickly with resolution"),
       ("prefer CNNs below about 2,000 images unless the checkpoint is strongly pretrained",),
       ("visiontransformer",)),
    _f("deit", "image", ("classification", "regression"), (5, 86), "224x224 RGB", "medium", SMALL_MEDIUM,
       ("ViT trained to be data efficient", "small and tiny variants are light"),
       ("still a transformer: benefits from augmentation",)),
    _f("swin", "image", ("classification", "regression", "detection", "segmentation"), (28, 200),
       "224 or 384 px", "slow", MEDIUM_LARGE,
       ("hierarchical transformer, strong for dense tasks",),
       ("heavier and slower than CNNs of similar accuracy",)),
    _f("yolo", "image", ("detection", "segmentation"), (3, 70), "640x640", "fast", ALL_SIZES,
       ("fast real-time detection", "simple training recipes"),
       ("check the license: several YOLO releases use AGPL-3.0", "checkpoints often outside transformers"),
       ("license of the exact release matters for the competition policy",)),
    _f("detr", "image", ("detection",), (41, 60), "about 800 px shorter side", "slow", MEDIUM_LARGE,
       ("end-to-end detection, no anchors or NMS",),
       ("slow convergence; needs many epochs or more data",)),
    _f("rt-detr", "image", ("detection",), (20, 76), "640x640", "medium", ALL_SIZES,
       ("real-time DETR variant with faster convergence",),
       ("newer: fewer fine-tuning examples available",), (), ("rtdetr",)),
    _f("segformer", "image", ("segmentation",), (4, 85), "512x512", "medium", ALL_SIZES,
       ("efficient semantic segmentation", "b0-b2 are light"),
       ("instance segmentation needs another family",)),
    _f("deeplab", "image", ("segmentation",), (5, 60), "512x512", "medium", ALL_SIZES,
       ("classic semantic segmentation, stable training",), ("older; often beaten by SegFormer",)),
    _f("unet", "image", ("segmentation",), (2, 40), "256-512 px", "fast", SMALL_MEDIUM,
       ("works with little data", "can be trained from scratch"),
       ("plain U-Net has a weaker encoder than pretrained backbones",)),
    _f("mask2former", "image", ("segmentation",), (44, 216), "512-1024 px", "slow", MEDIUM_LARGE,
       ("one model for semantic, instance and panoptic segmentation",), ("heavy; needs a large GPU",)),
    _f("upernet", "image", ("segmentation",), (60, 230), "512x512", "slow", MEDIUM_LARGE,
       ("strong decoder for transformer / ConvNeXt backbones",), ("heavy",)),
    # ---------------------------------------------------------------- text
    _f("distilbert", "text", ("classification", "regression", "ner"), (66, 66), "up to 512 tokens", "fast",
       ALL_SIZES, ("about 60% faster than BERT-base with most of its accuracy",),
       ("English checkpoints by default; check the language",)),
    _f("minilm", "text", ("classification", "regression", "feature_extraction"), (22, 33), "up to 512 tokens",
       "fast", ALL_SIZES, ("very small; strong sentence embeddings",), ("lower ceiling for fine-tuning",)),
    _f("bert", "text", ("classification", "regression", "ner"), (110, 340), "up to 512 tokens", "medium",
       ALL_SIZES, ("the reference encoder; many language variants",), ("beaten by RoBERTa / DeBERTa",)),
    _f("roberta", "text", ("classification", "regression", "ner"), (125, 355), "up to 512 tokens", "medium",
       MEDIUM_LARGE, ("robust English encoder",), ("English only",)),
    _f("deberta", "text", ("classification", "regression", "ner"), (44, 435), "up to 512 tokens", "slow",
       MEDIUM_LARGE, ("top accuracy on many text classification benchmarks",),
       ("slower and more memory than BERT-base; fp16 can be unstable for some versions",),
       ("deberta-v3-small / base are the usual competition starting points",)),
    _f("xlm-roberta", "text", ("classification", "regression", "ner"), (270, 560), "up to 512 tokens", "slow",
       MEDIUM_LARGE, ("multilingual (about 100 languages), including Indonesian",),
       ("large vocabulary makes it heavy",), (), ("xlmroberta",)),
    _f("mdeberta", "text", ("classification", "regression", "ner"), (280, 280), "up to 512 tokens", "slow",
       MEDIUM_LARGE, ("multilingual DeBERTa-v3",), ("heavy embeddings",)),
    _f("indobert", "text", ("classification", "regression", "ner"), (110, 340), "up to 512 tokens", "medium",
       ALL_SIZES, ("pretrained on Indonesian text",), ("several unrelated projects use the name; check the card",)),
    _f("labse", "text", ("feature_extraction", "classification"), (470, 470), "up to 512 tokens", "slow",
       MEDIUM_LARGE, ("language-agnostic sentence embeddings",), ("heavy for fine-tuning",)),
    _f("e5", "text", ("feature_extraction",), (33, 560), "up to 512 tokens", "medium", ALL_SIZES,
       ("strong embeddings; multilingual variants exist",), ("needs the query/passage prefixes",),
       (), ("e5-", "/e5")),
    _f("bge", "text", ("feature_extraction",), (33, 560), "up to 512 tokens", "medium", ALL_SIZES,
       ("strong retrieval embeddings",), ("mostly English / Chinese except bge-m3",)),
    _f("mpnet", "text", ("feature_extraction", "classification"), (110, 110), "up to 512 tokens", "medium",
       ALL_SIZES, ("solid sentence embeddings",), ("English",)),
    # ---------------------------------------------------------------- audio
    _f("ast", "audio", ("classification", "regression"), (86, 87), "log-mel spectrogram, about 10 s", "slow",
       MEDIUM_LARGE, ("strong audio classification (AudioSet)",), ("heavy; fixed input length",),
       (), ("audiospectrogram", "/ast-", "ast-finetuned")),
    _f("wav2vec2", "audio", ("classification", "regression", "asr"), (95, 317), "16 kHz waveform", "medium",
       ALL_SIZES, ("good speech representations; many languages",), ("speech focused; weaker on music / events",)),
    _f("hubert", "audio", ("classification", "regression"), (95, 317), "16 kHz waveform", "medium", ALL_SIZES,
       ("strong speech features",), ("speech focused",)),
    _f("wavlm", "audio", ("classification", "regression"), (95, 317), "16 kHz waveform", "medium", MEDIUM_LARGE,
       ("robust to noise and speakers",), ("speech focused",)),
    _f("beats", "audio", ("classification",), (90, 90), "16 kHz waveform", "slow", MEDIUM_LARGE,
       ("strong general audio events",), ("fewer ready-made checkpoints",)),
    _f("whisper", "audio", ("asr", "classification"), (39, 1550), "16 kHz, 30 s windows", "slow", ALL_SIZES,
       ("robust multilingual speech recognition",), ("large variants need a big GPU", "30 s window")),
    # ---------------------------------------------------------------- video
    _f("videomae", "video", ("classification", "regression"), (22, 630), "16 frames x 224 px", "slow",
       MEDIUM_LARGE, ("strong self-supervised video features",), ("memory heavy; few frames per clip",)),
    _f("timesformer", "video", ("classification",), (121, 121), "8 frames x 224 px", "slow", MEDIUM_LARGE,
       ("divided space-time attention",), ("heavy",)),
    _f("vivit", "video", ("classification",), (89, 89), "32 frames x 224 px", "slow", ("large",),
       ("pure transformer video model",), ("data and memory hungry",)),
    _f("x-clip", "video", ("classification",), (87, 200), "8 frames x 224 px", "slow", SMALL_MEDIUM,
       ("video-text model; useful for small labelled data",), ("needs class names as text prompts",),
       (), ("xclip",)),
    # ---------------------------------------------------------------- tabular
    _f("tabpfn", "tabular", ("classification", "regression"), (7, 30), "up to about 10,000 rows, 500 features",
       "fast", ("small",), ("strong on small tables without tuning",),
       ("row / feature limits; check the version's limits and license",)),
    # ---------------------------------------------------------------- multimodal
    _f("clip", "multimodal", ("classification", "feature_extraction"), (150, 430), "224 px image + text",
       "medium", ALL_SIZES, ("zero-shot classification; good image-text features",),
       ("text tower limited to 77 tokens",)),
    _f("siglip", "multimodal", ("classification", "feature_extraction"), (200, 880), "224-384 px image + text",
       "medium", ALL_SIZES, ("often better than CLIP at the same size",), ("larger checkpoints are heavy",)),
    _f("blip", "multimodal", ("captioning", "vqa", "classification"), (220, 470), "384 px image + text", "slow",
       MEDIUM_LARGE, ("captioning and VQA",), ("heavy for fine-tuning",)),
    _f("git", "multimodal", ("captioning", "vqa"), (130, 700), "224-384 px image + text", "slow", MEDIUM_LARGE,
       ("simple generative image-to-text",), ("heavy",), (), ("/git-", "gitfor")),
    _f("paligemma", "multimodal", ("vqa", "captioning"), (2900, 3000), "224-896 px image + text", "slow",
       ("large",), ("strong VQA",), ("about 3B parameters; Gemma license terms",)),
    _f("llava", "multimodal", ("vqa", "captioning"), (7000, 34000), "336 px image + text", "slow", ("large",),
       ("general visual chat",), ("very large; license depends on the base LLM",)),
)}

# "bert" also matches distilbert / roberta / deberta ...; keep the most specific match.
SPECIFIC_OVER_GENERAL = (("bert", ("distilbert", "roberta", "deberta", "xlm-roberta", "mdeberta", "indobert")),
                         ("roberta", ("xlm-roberta",)), ("deberta", ("mdeberta",)), ("vit", ("vivit",)),
                         ("clip", ("x-clip",)), ("detr", ("rt-detr",)))


def _b(baseline_id, name, modality, tasks, data_sizes, speed, dependencies, description, strengths, weaknesses,
       project_module=None, priority=50):
    return Baseline(baseline_id, name, modality, tuple(tasks), tuple(data_sizes), speed, tuple(dependencies),
                    description, tuple(strengths), tuple(weaknesses), project_module, priority)


BASELINES = (
    # tabular
    _b("tab_gbdt", "Gradient boosting (LightGBM / CatBoost)", "tabular", ("classification", "regression"),
       ALL_SIZES, "fast", ("lightgbm", "catboost"),
       "Gradient-boosted trees on the cleaned feature table, early stopping on the validation fold.",
       ("usually the strongest tabular baseline", "handles mixed types and missing values"),
       ("needs care with leakage and high-cardinality ids",),
       "src/training (classification_trainer.py, regression_trainer.py)", 10),
    _b("tab_rf", "Random forest", "tabular", ("classification", "regression"), SMALL_MEDIUM, "fast",
       ("scikit-learn",), "Random forest with default depth limits.",
       ("robust with little tuning",), ("lower ceiling than boosting",), "src/training", 20),
    _b("tab_linear", "Logistic / ridge regression", "tabular", ("classification", "regression"), ALL_SIZES,
       "fast", ("scikit-learn",), "Scaled linear model; a sanity floor.",
       ("fast, hard to overfit",), ("misses interactions",), "src/training", 30),
    # text
    _b("text_tfidf_lr", "TF-IDF + logistic regression", "text", ("classification",), ALL_SIZES, "fast",
       ("scikit-learn",), "Word and character n-gram TF-IDF with logistic regression.",
       ("strong floor for short texts", "seconds to train on CPU"), ("no semantics beyond n-grams",),
       "src/nlp/text_baseline.py", 10),
    _b("text_tfidf_svm", "TF-IDF + linear SVM", "text", ("classification",), ALL_SIZES, "fast",
       ("scikit-learn",), "Linear SVM on TF-IDF n-grams.", ("often best linear text model",),
       ("no probabilities without calibration",), "src/nlp/text_baseline.py", 20),
    _b("text_tfidf_ridge", "TF-IDF + ridge regression", "text", ("regression",), ALL_SIZES, "fast",
       ("scikit-learn",), "Ridge regression on TF-IDF n-grams.", ("simple regression floor",),
       ("linear only",), None, 20),
    _b("text_crf", "Token features + linear tagger", "text", ("ner",), SMALL_MEDIUM, "fast", ("scikit-learn",),
       "Per-token features (word shape, affixes, neighbours) with a linear classifier.",
       ("no pretrained weights",), ("far below transformer NER",), None, 30),
    # image
    _b("img_small_cnn", "Small CNN trained from scratch", "image", ("classification", "regression"), ALL_SIZES,
       "medium", ("torch",), "A few conv blocks with batch norm and strong augmentation, random init.",
       ("no pretrained weights", "fast on a small GPU"), ("needs more data than fine-tuning",), None, 10),
    _b("img_features_gbdt", "Hand-crafted features + gradient boosting", "image", ("classification", "regression"),
       SMALL_MEDIUM, "fast", ("numpy", "scikit-learn", "lightgbm"),
       "Colour histograms, simple texture / edge statistics and image size features into gradient boosting.",
       ("CPU only", "explains what the images differ in"), ("weak on fine-grained classes",), None, 20),
    _b("img_unet_scratch", "U-Net from scratch", "image", ("segmentation",), ALL_SIZES, "medium", ("torch",),
       "Plain U-Net with random init and heavy augmentation.", ("works with few masks",),
       ("weaker than pretrained encoders",), None, 10),
    _b("img_det_scratch", "Detector from scratch (small backbone)", "image", ("detection",), MEDIUM_LARGE, "slow",
       ("torch",), "A light one-stage detector with a random-init backbone.", ("no pretrained weights",),
       ("needs many epochs and data",), None, 20),
    # audio
    _b("audio_mfcc_gbdt", "MFCC / spectral statistics + LightGBM", "audio", ("classification", "regression"),
       ALL_SIZES, "fast", ("numpy", "scikit-learn", "lightgbm"),
       "Summary statistics of MFCC and spectral features into gradient boosting or linear models.",
       ("CPU only, quick", "already in this project"), ("loses temporal detail",),
       "src/audio/audio_baseline.py", 10),
    _b("audio_logmel_cnn", "Log-mel CNN from scratch", "audio", ("classification",), MEDIUM_LARGE, "medium",
       ("torch",), "Small 2-D CNN on log-mel spectrograms with SpecAugment.", ("keeps time-frequency structure",),
       ("needs a GPU for speed",), "src/audio/audio_neural.py", 20),
    # video
    _b("video_frame_stats_gbdt", "Frame / temporal statistics + gradient boosting", "video",
       ("classification", "regression"), ALL_SIZES, "fast", ("numpy", "scikit-learn"),
       "Per-frame colour and motion statistics pooled over time into a classical model.",
       ("CPU only",), ("weak on fine actions",), "src/video/video_baseline.py", 10),
    # multimodal
    _b("mm_late_fusion", "Per-modality baselines + late fusion", "multimodal",
       ("classification", "regression"), ALL_SIZES, "fast", ("scikit-learn",),
       "Train the non-pretrained baseline of each modality, then average or stack their predictions.",
       ("reuses the single-modality baselines",), ("no cross-modal interaction",),
       "src/multimodal/multimodal_fusion.py", 10),
)


# ---------------------------------------------------------------------------
# queries
# ---------------------------------------------------------------------------

def _tokens(profile):
    return (profile.family,) + tuple(profile.tokens)


def _token_position(token, text):
    """Position of a family token in text, or None. Short names (vit, ast, git,
    bert, e5, ...) must start a word, so "fastvit" is not "ast" and
    "indobert" is not "bert"."""
    if len(token.strip("/-")) <= 4:
        hit = re.search(r"(?<![a-z0-9])" + re.escape(token), text)
        return hit.start() if hit else None
    for candidate in (text, text.replace("_", "").replace(" ", "")):
        index = candidate.find(token)
        if index >= 0:
            return index
    return None


# Text encoders whose architecture class is shared by many specialised
# checkpoints (IndoBERT, E5, BGE, LaBSE use BertModel, ...): the repo id is
# more informative than the class name for these.
GENERIC_ARCHITECTURES = ("bert", "roberta", "deberta", "xlm-roberta", "mpnet")


def _best_in(text):
    found = {}
    for name, profile in FAMILY_PROFILES.items():
        positions = [p for p in (_token_position(t, text) for t in _tokens(profile)) if p is not None]
        if positions:
            found[name] = min(positions)
    for general, specifics in SPECIFIC_OVER_GENERAL:
        if general in found and any(s in found for s in specifics):
            del found[general]
    if not found:
        return None
    return FAMILY_PROFILES[min(found, key=lambda name: (found[name], -len(name), name))]


def match_family(repo_id, architectures=(), model_type=None):
    """Return the most specific ``FamilyProfile`` for a model, or None.

    The architecture class names / model_type decide first; the repo id
    wins when it names a specialisation of that family (``indobert`` over
    ``bert``, ``mdeberta`` over ``deberta``) or when the class is a generic
    text encoder. Within one text the family named first wins, so
    ``facebook/detr-resnet-50`` is DETR, not ResNet.
    """
    if not isinstance(repo_id, str):
        raise KnowledgeError("repo_id must be a string")
    arch_text = " ".join([model_type or ""] + [a for a in architectures or () if isinstance(a, str)]).lower()
    by_arch = _best_in(arch_text) if arch_text.strip() else None
    by_repo = _best_in(repo_id.lower())
    if by_arch is None or by_repo is None or by_arch.family == by_repo.family:
        return by_arch or by_repo
    if by_arch.family in by_repo.family:
        return by_repo
    if by_arch.family in GENERIC_ARCHITECTURES and by_repo.modality == by_arch.modality:
        return by_repo
    return by_arch


def family_notes(profile, modality=None, task=None, data_size=None):
    """Cautions when a family does not suit the task or the data size."""
    if profile is None:
        return ["architecture family not in the Phase 11.2 knowledge base"]
    notes = []
    if modality and profile.modality != modality:
        notes.append(f"family {profile.family} is a {profile.modality} family, the task is {modality}")
    if task and task not in profile.tasks:
        notes.append(f"family {profile.family} is not a usual choice for {task} "
                     f"(usual: {', '.join(profile.tasks)})")
    if data_size in DATA_SIZES and data_size not in profile.data_sizes:
        notes.append(f"family {profile.family} usually suits {'/'.join(profile.data_sizes)} data; "
                     f"this dataset is {data_size}: " + "; ".join(profile.weaknesses[:1]))
    return notes


def knowledge_for(repo_id, architectures=(), model_type=None):
    profile = match_family(repo_id, architectures, model_type)
    if profile is None:
        return None
    return {"family": profile.family, "params_m": list(profile.params_m), "typical_input": profile.typical_input,
            "speed": profile.speed, "data_sizes": list(profile.data_sizes),
            "strengths": list(profile.strengths), "weaknesses": list(profile.weaknesses),
            "notes": list(profile.notes)}


def list_families(modality=None, task=None):
    items = [p for p in FAMILY_PROFILES.values()
             if (modality is None or p.modality == modality) and (task is None or task in p.tasks)]
    return sorted(items, key=lambda p: (p.modality, p.family))


def recommend_baselines(modality, task, data_size=None, limit=3):
    """Non-pretrained baselines for a task, best first."""
    if not isinstance(modality, str) or not isinstance(task, str):
        raise KnowledgeError("modality and task must be strings")
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
        raise KnowledgeError("limit must be an integer >= 0")
    items = [b for b in BASELINES if b.modality == modality and task in b.tasks]

    def key(b):
        fits = data_size not in DATA_SIZES or data_size in b.data_sizes
        return (0 if fits else 1, b.priority, b.baseline_id)

    return sorted(items, key=key)[:limit]


def baseline_dicts(modality, task, data_size=None, limit=3):
    result = []
    for b in recommend_baselines(modality, task, data_size, limit):
        data = b.to_dict()
        if data_size in DATA_SIZES and data_size not in b.data_sizes:
            data["note"] = f"usually suits {'/'.join(b.data_sizes)} data; this dataset is {data_size}"
        result.append(data)
    return result
