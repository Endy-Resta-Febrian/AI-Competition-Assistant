"""The supported feature models and how to run them."""
from __future__ import annotations

from dataclasses import dataclass

from src.vision.classification_baseline import HALF, IMAGENET


@dataclass(frozen=True)
class FeatureModel:
    repo: str
    kind: str                       # image: one frame at a time, video: a whole clip, audio
    size: int                       # pixels, or samples per second of sound
    mean: tuple = IMAGENET[0]
    std: tuple = IMAGENET[1]
    pooling: str = "tokens"         # tokens: class token + mean patch, pooled: the model's own, mean: all tokens
    license: str = ""
    front: str = ""                 # audio input: ast or whisper spectrogram, wave: the sound itself
    seconds: float = 0              # audio: length of one window


MODELS = {
    "dinov2-base": FeatureModel("facebook/dinov2-base", "image", 224, license="Apache 2.0"),
    "dinov3-small": FeatureModel("facebook/dinov3-vits16-pretrain-lvd1689m", "image", 224,
                                 license="DINOv3 license, access must be requested"),
    "dinov3-base": FeatureModel("facebook/dinov3-vitb16-pretrain-lvd1689m", "image", 224,
                                license="DINOv3 license, access must be requested"),
    "siglip2-base": FeatureModel("google/siglip2-base-patch16-224", "image", 224, *HALF,
                                 pooling="pooled", license="Apache 2.0"),
    "vjepa2-large": FeatureModel("facebook/vjepa2-vitl-fpc64-256", "video", 256,
                                 pooling="mean", license="MIT"),
    "ast": FeatureModel("MIT/ast-finetuned-audioset-10-10-0.4593", "audio", 16000,
                        license="BSD 3-Clause", front="ast", seconds=10.24),
    "hubert-base": FeatureModel("facebook/hubert-base-ls960", "audio", 16000,
                                license="Apache 2.0", front="wave", seconds=10),
    "whisper-small": FeatureModel("openai/whisper-small", "audio", 16000,
                                  license="Apache 2.0", front="whisper", seconds=30),
}


@dataclass(frozen=True)
class TextModel:
    repo: str
    license: str
    kind: str = "text"


# For src.nlp.fold_finetune. All of them ignore upper case.
TEXT_MODELS = {
    "indobert": TextModel("indobenchmark/indobert-base-p1", "MIT"),
    "indobert-large": TextModel("indobenchmark/indobert-large-p1", "MIT"),
    "indolem": TextModel("indolem/indobert-base-uncased", "MIT"),
    "nusabert": TextModel("LazarusNLP/NusaBERT-base", "Apache 2.0"),
    "nusabert-large": TextModel("LazarusNLP/NusaBERT-large", "Apache 2.0"),
}


def load(name, weights=None, models_dir=None):
    """(network, revision), from ``weights``, else the fetched models, else the Hub."""
    from src.pretrained.store import locate
    try:
        from transformers import AutoModel
    except ImportError as exc:
        raise RuntimeError("Install transformers first: pip install transformers") from exc
    name = str(weights) if weights else MODELS[name].repo
    path, revision = locate(name, models_dir)
    network = AutoModel.from_pretrained(path, local_files_only=bool(weights) or path != name)
    revision = revision or getattr(network.config, "_commit_hash", None) or ""
    if network.config.model_type == "whisper":
        return network.encoder.eval(), revision         # the half that listens
    # An image-text model: only the image half is needed.
    return getattr(network, "vision_model", network).eval(), revision


def features(network, spec, clips):
    """One vector per clip. ``clips`` is a uint8 tensor (clip, frame, height, width, 3).

    An image model sees every frame alone; the vector is then the mean over the
    frames and, for more than one frame, also how much each feature varies.
    """
    import torch
    device = next(network.parameters()).device
    pixels = clips.to(device).permute(0, 1, 4, 2, 3).float() / 255
    shape = (1, 1, 3, 1, 1)
    pixels = (pixels - pixels.new_tensor(spec.mean).view(shape)) / pixels.new_tensor(spec.std).view(shape)
    cuda = device.type == "cuda"
    with torch.no_grad(), torch.autocast(device.type, torch.float16 if cuda else None, enabled=cuda):
        if spec.kind == "video":
            out = network(pixel_values_videos=pixels, skip_predictor=True).last_hidden_state
            return out.float().mean(1).cpu().numpy()
        count, frames = pixels.shape[:2]
        out = network(pixel_values=pixels.flatten(0, 1))
        if spec.pooling == "pooled":
            vectors = out.pooler_output.float()
        else:
            tokens = out.last_hidden_state.float()
            skip = 1 + (getattr(network.config, "num_register_tokens", 0) or 0)
            vectors = torch.cat([tokens[:, 0], tokens[:, skip:].mean(1)], 1)
        vectors = vectors.view(count, frames, -1)
        if frames == 1:
            return vectors[:, 0].cpu().numpy()
        return torch.cat([vectors.mean(1), vectors.std(1)], 1).cpu().numpy()
