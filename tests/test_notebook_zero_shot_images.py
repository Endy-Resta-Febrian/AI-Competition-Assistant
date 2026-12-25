"""Notebooks for pictures without labels: made from a folder and a task description, and run for real."""
import csv
import json
import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.notebook import zero_shot_images as z
from src.notebook.__main__ import main
from src.ui import chat, chat_fs

REPO = Path(__file__).resolve().parents[1]
CLASSES = ["Fire", "Volcano", "Tsunami"]
CONTEXT = "Klasifikasi citra udara.\nKelas: `Fire`, `Volcano`, `Tsunami`.\nMetrik: Macro F1."


def make_data(root, pairs, count=60):
    rng = np.random.default_rng(0)
    ids = [f"{n:012x}" for n in range(count)]
    (root / "Data").mkdir(parents=True)

    def save(path, color):
        noise = rng.integers(-30, 30, (40, 48, 3))
        Image.fromarray(np.uint8(np.clip(np.array(color) + noise, 0, 255))).save(path)
    for n, i in enumerate(ids):
        color = np.eye(3)[n % 3] * 200
        if pairs:
            (root / "Data" / i).mkdir()
            save(root / "Data" / i / "pre.jpg", (120, 120, 120))
            save(root / "Data" / i / "post.jpg", color)
        else:
            save(root / "Data" / f"{i}.png", color)
    with open(root / "sample_submission.csv", "w", encoding="utf-8", newline="") as handle:
        csv.writer(handle).writerows([["Id", "Kelas"], *[[i, "Fire"] for i in ids]])
    return ids


class Model:
    """Answers like a small local model: text around the JSON, an invented class, one class without sentences."""

    def __init__(self):
        self.questions = []

    def ask(self, question, pictures):
        assert pictures == []                                   # it never sees a picture
        self.questions.append(question)
        if "JSON array of strings" in question:
            return 'Here you go:\n```json\n["Fire", "Volcano", "Tsunami", "Flood"]\n```'
        return json.dumps({"fire": ["An aerial photo of burned houses", "a satellite image of burn scars", "x"],
                           "Volcano": ["an aerial photo of grey ash on roofs", "a satellite image of lava flows"],
                           "Tsunami": "waves"})


def tiny_models(folder):
    """Random SigLIP and CLIP models that are small enough for a test."""
    torch, tf = pytest.importorskip("torch"), pytest.importorskip("transformers")
    small = {"hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 1, "num_attention_heads": 2}
    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "fire", "burned", "scars", "ash", "lava", "tsunami", "roofs", "a", "an", "of"]
    models = []
    for kind in ("siglip", "clip"):
        path = folder / kind / "sub"
        path.mkdir(parents=True)
        (path / "vocab.txt").write_text("\n".join(words))
        tf.BertTokenizer(str(path / "vocab.txt")).save_pretrained(path)
        torch.manual_seed(0)
        text = {**small, "vocab_size": 30, "max_position_embeddings": 24, "eos_token_id": 3}
        vision = {**small, "image_size": 32, "patch_size": 16}
        if kind == "clip":
            network = tf.CLIPModel(tf.CLIPConfig(text_config=text, vision_config=vision, projection_dim=16))
        else:
            network = tf.SiglipModel(tf.SiglipConfig(text_config={**text, "projection_size": 16}, vision_config=vision))
        network.save_pretrained(path)
        models.append({"name": kind, "repo": str(folder / kind), "subfolder": "sub", "revision": "main", "weight": 1.0})
    return models


@pytest.mark.parametrize("pairs", [True, False])
def test_the_notebook_runs_from_top_to_bottom(tmp_path, monkeypatch, pairs):
    for name in ("matplotlib", "ipykernel"):
        pytest.importorskip(name)
    nbformat, nbclient = pytest.importorskip("nbformat"), pytest.importorskip("nbclient")
    models = tiny_models(tmp_path / "models")
    ids = make_data(tmp_path, pairs)
    info = z.describe(z.inspect_folder(tmp_path / "Data"), CONTEXT, ask=lambda q: Model().ask(q, []))
    notebook = nbformat.reads(z.build({**info, "models": models if pairs else models[:1]}), as_version=4)
    nbformat.validate(notebook)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("MPLBACKEND", "agg")
    for _ in range(2 if pairs else 1):                          # the second run uses the saved vectors
        nbclient.NotebookClient(notebook, timeout=300, kernel_name="python3",
                                resources={"metadata": {"path": str(tmp_path)}}).execute()
    with open(tmp_path / "submission.csv", encoding="utf-8", newline="") as handle:
        found = list(csv.DictReader(handle))
    assert [r["Id"] for r in found] == ids
    assert {r["Kelas"] for r in found} <= set(CLASSES)


def test_the_task_2_notebook_is_made_by_the_generator():
    path = REPO / "notebooks" / "arkavidia_task2.ipynb"
    info = {"data": "Fenomena", "sample": "sample_submission.csv", "columns": ("Id", "Phenomenon"),
            "files": ("pre.jpg", "post.jpg"), "count": 3180}
    info = z.describe(info, prompts=z.read_prompts(REPO / "config" / "zero_shot_disaster.json"))
    info["author"] = "asisten AI Claude, tanpa melihat citra lomba"
    text = z.build(info, "ARKAVIDIA Task 2: jenis bencana dari pasangan citra udara", local=False)
    assert json.loads(path.read_text(encoding="utf-8")) == json.loads(text)


def test_what_the_local_model_writes_is_checked():
    model = Model()
    info = z.describe({"files": ("pre.jpg", "post.jpg")}, CONTEXT, ask=lambda q: model.ask(q, []))
    assert list(info["prompts"]) == CLASSES                     # "Flood" is not in the text
    assert info["prompts"]["Fire"] == ["an aerial photo of burned houses", "a satellite image of burn scars"]
    assert info["prompts"]["Tsunami"] == ["an aerial photo of tsunami"] and info["simple"] == ["Tsunami"]
    assert [m["name"] for m in info["models"]] == ["siglip2", "remoteclip"]
    plain = z.describe({"files": ()}, "Kelas: Fire, Volcano, Tsunami", ask=lambda q: model.ask(q, []))
    assert [m["name"] for m in plain["models"]] == ["siglip2"]
    with pytest.raises(ValueError, match="--kelas"):
        z.describe({"files": ()}, CONTEXT, ask=lambda q: "I do not know")


def test_values_cannot_break_the_notebook(tmp_path):
    make_data(tmp_path, False, 5)
    nasty = 'a "photo" of \\ __DATA__ \'\'\' of things'
    info = z.describe(z.inspect_folder(tmp_path), prompts={"A'": [nasty], "B": ["a photo of b"]})
    source = "".join("".join(c["source"]) for c in json.loads(z.build(info))["cells"])
    assert json.dumps(nasty) in source


def test_folders_that_do_not_fit_are_explained(tmp_path):
    make_data(tmp_path / "a", True, 5)
    assert z.inspect_folder(tmp_path / "a")["files"] == ("pre.jpg", "post.jpg")           # the folder above works too
    (tmp_path / "a" / "Data" / f"{0:012x}" / "pre.jpg").unlink()
    with pytest.raises(ValueError):
        z.inspect_folder(tmp_path / "a" / "Data")
    for name in ("x", "y"):
        (tmp_path / "b" / "train" / name).mkdir(parents=True)
        Image.new("RGB", (8, 8)).save(tmp_path / "b" / "train" / name / "1.png")
    for folder in (tmp_path / "b", tmp_path / "b" / "train"):
        with pytest.raises(ValueError, match="fold_finetune"):
            z.inspect_folder(folder)
    (tmp_path / "c" / "train").mkdir(parents=True)
    (tmp_path / "c" / "train" / "t.csv").write_text("a,b\n1,2\n")
    assert z.inspect_folder(tmp_path / "c") is None                                       # tables


def test_terminal_with_a_file_of_descriptions(tmp_path, capsys):
    make_data(tmp_path, True, 5)
    base = ["images", "--images", str(tmp_path / "Data"), "--output", str(tmp_path / "n.ipynb")]
    assert main(base) == 2
    assert main([*base, "--descriptions", str(REPO / "config" / "zero_shot_disaster.json")]) == 0
    assert "Earthquake" in (tmp_path / "n.ipynb").read_text(encoding="utf-8")
    assert main([*base, "--descriptions", str(REPO / "config" / "zero_shot_disaster.json")]) == 2     # not overwritten


class Runner:
    """Enough of a runner to allow confirmation cards."""

    def status(self, *_args):
        return {}


def test_chat_page(tmp_path):
    make_data(tmp_path, True, 5)
    (tmp_path / "task.md").write_text(CONTEXT, encoding="utf-8")
    model = Model()
    session = chat.ChatSession(str(tmp_path), chat_fs.ChatFiles([str(tmp_path)]), None, False, runner=Runner(),
                               vision={"model": "qwen", "max_tokens": 700, "max_context_chars": 6000}, vision_client=model)
    assert "/konteks" in session.handle("/notebook Data")[0]["text"]
    session.handle("/konteks task.md")
    card = session.handle("/notebook Data --ke n.ipynb")[0]
    assert card["kind"] == "confirm", card
    assert "burn scars" in card["text"] and "AI lokal qwen" in card["text"] and "pre.jpg" in card["text"]
    assert not os.path.exists(tmp_path / "n.ipynb")                                       # nothing before the confirmation
    assert session.confirm_start(card["confirm_id"])["state"] == "done"
    assert "burn scars" in (tmp_path / "n.ipynb").read_text(encoding="utf-8")
    assert session.handle("/notebook Data --ke n.ipynb")[0]["kind"] == "error"
    count = len(model.questions)
    assert session.handle("/notebook Data --kelas Fire,Volcano --ke m.ipynb")[0]["kind"] == "confirm"
    assert len(model.questions) == count + 1                                              # the classes were given
    assert session.handle("/notebook Data --model xgboost")[0]["kind"] == "error"
