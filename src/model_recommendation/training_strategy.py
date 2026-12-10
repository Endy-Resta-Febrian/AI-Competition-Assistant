"""Training strategy per recommended model (Stage 11, Phase 11.3).

``plan_training`` turns a recommendation (model, suggested mode, hardware
verdict, family profile) plus the task (modality, task, data size,
number of samples and classes) and the hardware from the Stage 10 report
into a starting training plan:

* how to train: full fine-tuning, frozen backbone + new head, or
  features + a classical model when only inference fits;
* device and precision (fp16 / bf16 on GPU, fp32 on CPU);
* batch size and gradient accumulation from the memory headroom;
* optimiser, learning-rate range, schedule, warm-up, weight decay;
* epochs and early stopping from the data size;
* input size (from the family profile) and augmentation hints;
* validation scheme (stratified k-fold for small data, hold-out
  otherwise) and class-imbalance hints;
* a rough time estimate (6 x parameters x input units per sample per
  epoch for training, 2 x for a forward pass, divided by an assumed
  effective device speed).

These are rules of thumb to START from, not tuned values. The time
estimate is an order of magnitude only (confidence low): the assumed
device speed can be changed (``gpu_tflops`` / ``cpu_tflops``).
Nothing is trained here (Stage 13). Standard library only.
"""

from dataclasses import asdict, dataclass, field

PHASE_11_3 = "11.3"

DEFAULT_GPU_TFLOPS = 8.0      # effective, mixed precision, consumer GPU
DEFAULT_CPU_TFLOPS = 0.2      # effective, fp32, desktop CPU

# Target (effective) batch size per modality.
TARGET_BATCH = {"image": 32, "text": 16, "audio": 8, "video": 4, "multimodal": 16, "tabular": 256}
# Input "units" per sample used for the compute estimate (tokens / patches / frames x patches).
INPUT_UNITS = {"image": 196, "text": 256, "audio": 500, "video": 1568, "multimodal": 250, "tabular": 1}
TRANSFORMER_FAMILIES = {
    "vit", "deit", "swin", "detr", "rt-detr", "segformer", "mask2former", "upernet", "distilbert", "minilm",
    "bert", "roberta", "deberta", "xlm-roberta", "mdeberta", "indobert", "labse", "e5", "bge", "mpnet", "ast",
    "wav2vec2", "hubert", "wavlm", "beats", "whisper", "videomae", "timesformer", "vivit", "x-clip", "clip",
    "siglip", "blip", "git", "paligemma", "llava",
}
EPOCHS = {  # (full fine-tune range, head-only range)
    "small": ((15, 40), (30, 60)),
    "medium": ((8, 20), (15, 30)),
    "large": ((3, 8), (5, 15)),
    "unknown": ((5, 20), (10, 30)),
}
AUGMENTATION = {
    ("image", "classification"): ["random resized crop", "horizontal flip (if the classes allow it)",
                                   "colour jitter", "RandAugment or TrivialAugment", "mixup / cutmix for larger data"],
    ("image", "regression"): ["random resized crop (mild)", "flip only if it does not change the target",
                              "colour jitter (mild)"],
    ("image", "detection"): ["random scale and crop with box clipping", "horizontal flip", "colour jitter",
                             "mosaic (YOLO-style) for small objects"],
    ("image", "segmentation"): ["same geometric transform on image and mask", "random scale and crop",
                                "flip", "colour jitter on the image only"],
    ("text", None): ["usually none; optional back-translation or EDA for very small data",
                     "keep the tokenizer of the checkpoint"],
    ("audio", None): ["SpecAugment (time / frequency masking)", "random gain", "time shift",
                      "background noise mixing", "resample everything to the model's rate (often 16 kHz)"],
    ("video", None): ["random temporal crop", "uniform frame sampling", "spatial crop and flip"],
    ("multimodal", None): ["per-modality augmentation that keeps the pair consistent",
                           "modality dropout for robustness"],
    ("tabular", None): ["none (use cross-validation and regularisation instead)"],
}


class TrainingPlanError(ValueError):
    """Invalid input for a training plan."""


@dataclass
class TrainingPlan:
    repo_id: str
    approach: str
    mode: str
    device: str
    precision: str
    batch_size: int | None
    gradient_accumulation: int | None
    effective_batch: int | None
    optimizer: str
    learning_rate: list
    schedule: str
    warmup: str
    weight_decay: float | None
    epochs: list
    early_stopping: str
    input: str
    augmentation: list
    validation: str
    imbalance: list
    time_estimate: dict
    notes: list = field(default_factory=list)
    confidence: str = "low"
    phase: str = PHASE_11_3

    def to_dict(self):
        return asdict(self)


def _positive(value):
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0 else None


def _batch(modality, device, verdict, required_gb, available_gb, notes):
    target = TARGET_BATCH.get(modality, 16)
    if device != "gpu":
        batch = max(1, min(target, 8 if modality != "tabular" else target))
        notes.append("CPU run: small batch; expect slow epochs")
    else:
        ratio = (available_gb / required_gb) if (available_gb and required_gb) else None
        if verdict == "TIGHT" or (ratio is not None and ratio < 1.5):
            batch = max(1, target // 4)
            notes.append("memory is tight: small batch with gradient accumulation and gradient checkpointing "
                         "if the library supports it")
        elif ratio is not None and ratio < 3:
            batch = max(1, target // 2)
        else:
            batch = target
        if ratio is None:
            notes.append("memory headroom unknown: start with the batch below and halve it on out-of-memory")
    accumulation = max(1, target // batch)
    return batch, accumulation, batch * accumulation


def _learning_rate(approach, transformer):
    if approach == "finetune_full":
        return ([1e-5, 5e-5], "AdamW") if transformer else ([1e-4, 1e-3], "AdamW (or SGD momentum 0.9)")
    if approach == "finetune_head":
        return [1e-3, 1e-2], "AdamW on the head only"
    return [], "classical model on extracted features (see baselines for settings)"


def _input(modality, task, knowledge, num_samples):
    if knowledge and knowledge.get("typical_input"):
        base = knowledge["typical_input"]
    else:
        base = {"image": "224x224 RGB", "text": "up to 512 tokens", "audio": "16 kHz mono",
                "video": "16 frames x 224 px", "tabular": "feature table"}.get(modality, "as in the model card")
    if modality == "text":
        return base + "; start with max_length 256 (128 for short texts) and check token-length percentiles"
    if modality == "image" and task == "classification":
        return base + "; use the checkpoint's normalisation (mean / std) and resolution"
    return base


def _validation(data_size, task, num_samples):
    stratify = task in ("classification", "ner") and "stratified " or ""
    if data_size == "small":
        return f"{stratify}5-fold cross-validation (small data); keep a fixed seed and report mean and std"
    if data_size == "large":
        return f"{stratify}hold-out validation split (10-20%), fixed seed"
    return f"{stratify}hold-out split (about 20%) or 5-fold if time allows, fixed seed"


def _imbalance(task, num_classes):
    if task not in ("classification", "ner"):
        return []
    hints = ["check the class distribution of the Stage 3 / modality profile first"]
    hints.append("if imbalanced: class-weighted loss or weighted sampling; pick the metric of the competition "
                 "(for example macro F1), not accuracy")
    if num_classes == 2:
        hints.append("binary: tune the decision threshold on validation")
    return hints


def estimate_time(parameters, modality, num_samples, epochs, approach, device, folds=1,
                  gpu_tflops=DEFAULT_GPU_TFLOPS, cpu_tflops=DEFAULT_CPU_TFLOPS):
    """Order-of-magnitude training time. Returns a dict with hours and the formula."""
    tflops = gpu_tflops if device == "gpu" else cpu_tflops
    if not _positive(tflops):
        raise TrainingPlanError("device speed (TFLOPS) must be a positive number")
    result = {"device_tflops_assumed": tflops, "formula": "", "hours_per_epoch": None, "hours_total": None,
              "confidence": "low"}
    if not _positive(parameters) or not _positive(num_samples) or not epochs:
        result["formula"] = "unknown: needs parameter count, number of samples, and epochs"
        return result
    units = INPUT_UNITS.get(modality, 256)
    factor = 6 if approach == "finetune_full" else 2   # forward + backward vs forward (frozen backbone)
    flops_epoch = factor * parameters * units * num_samples
    hours_epoch = flops_epoch / (tflops * 1e12) / 3600
    total = hours_epoch * epochs * max(1, folds)
    result.update({
        "formula": f"{factor} x {parameters:,} params x {units} input units x {num_samples:,} samples "
                   f"/ ({tflops:g} TFLOPS) per epoch; x {epochs} epochs x {max(1, folds)} fold(s)",
        "hours_per_epoch": round(hours_epoch, 3),
        "hours_total": round(total, 2),
    })
    return result


def plan_training(item, context=None, hardware=None, gpu_tflops=DEFAULT_GPU_TFLOPS,
                  cpu_tflops=DEFAULT_CPU_TFLOPS, hardware_entry=None):
    """Return a ``TrainingPlan`` for one recommendation.

    ``item``: a ``ModelRecommendation`` or its dict. ``context``: modality,
    task, data_size, num_samples, num_classes (from the Stage 10 report
    profile). ``hardware``: the report's hardware dict. ``hardware_entry``:
    the Stage 10 fit entry of the suggested mode (device, required).
    """
    data = item if isinstance(item, dict) else item.to_dict()
    if not isinstance(data.get("repo_id"), str):
        raise TrainingPlanError("item must be a model recommendation")
    for name, value in (("gpu_tflops", gpu_tflops), ("cpu_tflops", cpu_tflops)):
        if not _positive(value):
            raise TrainingPlanError(f"{name} must be a positive number")
    context = context or {}
    hardware = hardware if isinstance(hardware, dict) else {}
    entry = hardware_entry if isinstance(hardware_entry, dict) else {}
    modality = context.get("modality") or "image"
    task = context.get("task") or "classification"
    data_size = context.get("data_size") if context.get("data_size") in EPOCHS else "unknown"
    num_samples = _positive(context.get("num_samples"))
    num_classes = context.get("num_classes")
    knowledge = data.get("knowledge") or {}
    family = data.get("family")
    transformer = family in TRANSFORMER_FAMILIES
    mode = data.get("suggested_mode") or "finetune_full"
    notes = []

    approach = mode if mode in ("finetune_full", "finetune_head") else "features_plus_classical"
    if approach == "features_plus_classical":
        notes.append("only inference fits: extract embeddings with the frozen model, then train a classical "
                     "model (logistic regression / gradient boosting) on them")
    if approach == "finetune_head" and data_size in ("medium", "large"):
        notes.append("with more memory, full fine-tuning usually scores higher on medium / large data")
    if approach == "finetune_full" and data_size == "small":
        notes.append("small data: consider freezing the first layers for the first epochs (gradual unfreezing)")

    device = entry.get("device") or ("gpu" if _positive(hardware.get("best_gpu_gb")) else
                                     ("cpu" if hardware else "unknown"))
    if device == "gpu":
        precision = "bf16 if the GPU supports it (RTX 30xx and newer), otherwise fp16 mixed precision"
    elif device == "cpu":
        precision = "fp32"
    else:
        precision = "fp16 mixed precision on GPU, fp32 on CPU (hardware not checked)"
        notes.append("hardware not checked in the Stage 10 report: batch size is a generic default")
    if family == "deberta" or family == "mdeberta":
        notes.append("DeBERTa-v3 can be unstable in fp16; prefer bf16 or fp32 if the loss becomes NaN")

    required = entry.get("required") if isinstance(entry.get("required"), dict) else {}
    available = hardware.get("best_gpu_gb") if device == "gpu" else hardware.get("ram_gb")
    batch, accumulation, effective = _batch(modality, device, data.get("hardware_verdict"),
                                            _positive(required.get("accelerator_gb")), _positive(available), notes)
    if approach == "features_plus_classical":
        batch_for_features = batch
        batch, accumulation, effective = batch_for_features, 1, batch_for_features

    learning_rate, optimizer = _learning_rate(approach, transformer)
    full_range, head_range = EPOCHS[data_size]
    epochs = list(full_range if approach == "finetune_full" else head_range)
    if approach == "features_plus_classical":
        epochs = [1, 1]
        notes.append("one pass to extract features; the classical model trains in seconds to minutes")
    if transformer and approach == "finetune_full":
        epochs = [max(2, epochs[0] // 3), max(3, epochs[1] // 3)]
        schedule, warmup = "linear decay (or cosine)", "warm-up 6-10% of the steps"
        weight_decay = 0.01
    elif approach == "finetune_full":
        schedule, warmup = "cosine decay", "warm-up 1-3 epochs"
        weight_decay = 0.05 if family == "convnext" else 1e-4
    elif approach == "finetune_head":
        schedule, warmup = "cosine decay or reduce-on-plateau", "none needed"
        weight_decay = 1e-4
    else:
        schedule, warmup, weight_decay = "not applicable", "not applicable", None
    early_stopping = ("stop when the validation metric has not improved for 3-5 epochs; keep the best checkpoint"
                      if approach != "features_plus_classical" else "early stopping inside the classical model")

    augmentation = list(AUGMENTATION.get((modality, task)) or AUGMENTATION.get((modality, None)) or [])
    validation = _validation(data_size, task, num_samples)
    folds = 5 if data_size == "small" else 1
    time_estimate = estimate_time(data.get("parameters"), modality, num_samples, epochs[1],
                                  "finetune_full" if approach == "finetune_full" else "forward",
                                  "gpu" if device in ("gpu", "unknown") else "cpu", folds, gpu_tflops, cpu_tflops)
    if time_estimate["hours_total"] is not None and time_estimate["hours_total"] > 24:
        notes.append("estimated time is above 24 h at the upper epoch count: use fewer epochs, folds, a smaller "
                     "input, or a smaller model")
    return TrainingPlan(
        repo_id=data["repo_id"], approach=approach, mode=mode, device=device, precision=precision,
        batch_size=batch, gradient_accumulation=accumulation, effective_batch=effective, optimizer=optimizer,
        learning_rate=learning_rate, schedule=schedule, warmup=warmup, weight_decay=weight_decay,
        epochs=epochs, early_stopping=early_stopping, input=_input(modality, task, knowledge, num_samples),
        augmentation=augmentation, validation=validation, imbalance=_imbalance(task, num_classes),
        time_estimate=time_estimate, notes=notes)


BASELINE_HINTS = {
    "tab_gbdt": "learning_rate 0.03-0.1, up to 2,000 rounds with early stopping (100 rounds), num_leaves 31-127",
    "tab_rf": "300-1,000 trees, max_features sqrt, min_samples_leaf 1-5",
    "tab_linear": "standardise features; C or alpha by cross-validation (log grid 1e-3..1e3)",
    "text_tfidf_lr": "word 1-2 grams + char 3-5 grams, min_df 2, sublinear_tf; C by cross-validation",
    "text_tfidf_svm": "same features as TF-IDF + LR; C 0.1-10",
    "text_tfidf_ridge": "word 1-2 grams; alpha by cross-validation",
    "text_crf": "word shape, prefix / suffix 2-4, neighbour words +-2",
    "img_small_cnn": "4-6 conv blocks, AdamW lr 1e-3, 30-100 epochs with strong augmentation",
    "img_features_gbdt": "colour histograms (HSV, 16 bins / channel), edge density, image size; LightGBM defaults",
    "img_unet_scratch": "Dice + BCE loss, AdamW lr 1e-3, 50-150 epochs",
    "img_det_scratch": "long schedule (100+ epochs); expect a low score, use it as a floor only",
    "audio_mfcc_gbdt": "40 MFCC + deltas, mean / std / min / max over time; LightGBM defaults",
    "audio_logmel_cnn": "64-128 mel bands, SpecAugment, AdamW lr 1e-3, 30-60 epochs",
    "video_frame_stats_gbdt": "8-16 uniformly sampled frames, colour + frame-difference statistics",
    "mm_late_fusion": "average probabilities or a logistic-regression stacker on out-of-fold predictions",
}


def baseline_hint(baseline_id):
    return BASELINE_HINTS.get(baseline_id)
