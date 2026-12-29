"""Step 3 (optional): CLIP image embeddings of the frames of step 2.

Needs ``transformers`` and downloads the model once (about 600 MB). It is a
pretrained model: check that the competition rules allow it.
"""
from pathlib import Path

import numpy as np

MODEL_NAME = "openai/clip-vit-base-patch32"
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
EMBEDDINGS = "embeddings.npz"
INDEX = "index_clip.csv"


def preprocess(frames, size=224):
    """(T, H, W, 3) uint8 to (T, 3, size, size); resized without cropping."""
    from PIL import Image
    out = []
    for frame in frames:
        image = Image.fromarray(frame).resize((size, size), Image.Resampling.BICUBIC)
        out.append(((np.asarray(image, np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1))
    return np.stack(out)


def embed(model, frames, device, size=224):
    import torch
    with torch.no_grad():
        pixels = torch.from_numpy(preprocess(frames, size)).to(device, next(model.parameters()).dtype)
        pooled = model.vision_model(pixel_values=pixels).pooler_output
        vectors = model.visual_projection(pooled).float()
        return (vectors / vectors.norm(dim=-1, keepdim=True)).cpu().numpy().astype(np.float16)


def extract(frames_dir, out_dir, say=print):
    import pandas as pd
    import torch
    from transformers import CLIPModel

    from src.exam_cheating import frames as frames_step

    frames_dir, out_dir = Path(frames_dir), Path(out_dir)
    target = out_dir / EMBEDDINGS
    if target.exists():
        raise FileExistsError(f"{target} exists; delete it to compute the embeddings again")
    index = pd.read_csv(frames_dir / frames_step.INDEX, keep_default_na=False)
    index = index[index["status"] == "ok"].reset_index(drop=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained(MODEL_NAME).to(device).eval()
    if device == "cuda":
        model = model.half()
    vectors = []
    for number, name in enumerate(index["file_npy"], 1):
        vectors.append(embed(model, np.load(frames_dir / name), device))
        if number % 25 == 0 or number == len(index):
            say(f"  {number}/{len(index)}")
    out_dir.mkdir(parents=True, exist_ok=True)
    index.to_csv(out_dir / INDEX, index=False)
    np.savez(target, frames=np.stack(vectors), video=index["video"].to_numpy(dtype=str))
    return len(index)
