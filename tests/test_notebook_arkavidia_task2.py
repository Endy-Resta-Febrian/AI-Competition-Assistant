"""The notebook runs from top to bottom with tiny random models and drawn pictures."""
import csv
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "arkavidia_task2.ipynb"
CLASSES = ["Earthquake", "Fire", "Hurricane", "Tsunami", "Volcano", "Explosion"]


def test_same_descriptions_as_the_command_line_tool():
    text = json.loads((NOTEBOOK.parents[1] / "config" / "zero_shot_disaster.json").read_text(encoding="utf-8"))
    source = "".join("".join(c["source"]) for c in json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"])
    assert list(text["classes"]) == CLASSES
    assert all(json.dumps(p) in source for c in text["classes"].values() for p in c["prompts"])


def test_runs_and_writes_a_submission(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    pytest.importorskip("ipykernel")
    nbformat, nbclient = pytest.importorskip("nbformat"), pytest.importorskip("nbclient")
    torch, tf = pytest.importorskip("torch"), pytest.importorskip("transformers")
    rng = np.random.default_rng(0)
    ids = [f"{n:012x}" for n in range(60)]
    for n, i in enumerate(ids):
        (tmp_path / "Fenomena" / i).mkdir(parents=True)
        for name, color in (("pre.jpg", (120, 120, 120)), ("post.jpg", np.eye(3)[n % 3] * 200)):
            noise = rng.integers(-30, 30, (40, 48, 3))
            Image.fromarray(np.uint8(np.clip(np.array(color) + noise, 0, 255))).save(
                tmp_path / "Fenomena" / i / name)
    with open(tmp_path / "sample_submission.csv", "w", encoding="utf-8", newline="") as handle:
        csv.writer(handle).writerows([["Id", "Phenomenon"], *[[i, "Earthquake"] for i in ids]])

    small = {"hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 1, "num_attention_heads": 2}
    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "earthquake", "fire", "wildfire", "hurricane", "tsunami",
             "volcanic", "ash", "explosion", "blast", "sea", "roofs", "rubble", "lava", "burned", "a", "an", "of"]
    models = []
    for kind in ("siglip", "clip"):
        folder = tmp_path / kind / "sub"
        folder.mkdir(parents=True)
        (folder / "vocab.txt").write_text("\n".join(words))
        tf.BertTokenizer(str(folder / "vocab.txt")).save_pretrained(folder)
        torch.manual_seed(0)
        text = {**small, "vocab_size": 30, "max_position_embeddings": 24, "eos_token_id": 3}
        vision = {**small, "image_size": 32, "patch_size": 16}
        if kind == "clip":
            network = tf.CLIPModel(tf.CLIPConfig(text_config=text, vision_config=vision, projection_dim=16))
        else:
            network = tf.SiglipModel(tf.SiglipConfig(text_config={**text, "projection_size": 16},
                                                     vision_config=vision))
        network.save_pretrained(folder)
        models.append({"name": kind, "repo": str(tmp_path / kind), "subfolder": "sub", "revision": "main",
                       "weight": 1.0})
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("MPLBACKEND", "agg")
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    settings = next(c for c in notebook.cells if "settings" in c.metadata.get("tags", []))
    settings.source += f"\nMODELS = {models!r}\n"
    for _ in range(2):                                          # the second run uses the saved vectors
        nbclient.NotebookClient(notebook, timeout=300, kernel_name="python3",
                                resources={"metadata": {"path": str(tmp_path)}}).execute()
    with open(tmp_path / "submission.csv", encoding="utf-8", newline="") as handle:
        found = list(csv.DictReader(handle))
    assert [r["Id"] for r in found] == ids
    assert {r["Phenomenon"] for r in found} <= set(CLASSES)
