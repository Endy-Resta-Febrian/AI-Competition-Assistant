import csv
import json
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from src.pretrained import classify, extract, models
from src.pretrained.__main__ import main

TINTS = {"cheat": (70, 0, 0), "normal": (0, 0, 70)}


def rows(path):
    with open(path, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def picture(seed, tint):
    rng = np.random.default_rng(seed)
    small = Image.fromarray(rng.integers(40, 180, (5, 5, 3), np.uint8))
    pixels = np.asarray(small.resize((48, 48), Image.Resampling.BICUBIC), int) + np.array(tint)
    return Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))


class Colors(torch.nn.Module):
    """Stands in for an image model: tokens are the mean colors of 16x16 patches."""

    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(num_register_tokens=0)
        self.scale = torch.nn.Parameter(torch.ones(1))
        self.calls = 0

    def forward(self, pixel_values):
        self.calls += len(pixel_values)
        tokens = torch.nn.functional.avg_pool2d(pixel_values, 16).flatten(2).transpose(1, 2) * self.scale
        tokens = torch.cat([tokens.amax(1, keepdim=True), tokens], 1)
        return SimpleNamespace(last_hidden_state=tokens, pooler_output=tokens.std(1))


@pytest.fixture
def network():
    return Colors()


@pytest.fixture
def run(network):
    def call(root, output, model="dinov2-base", media="images", **options):
        options = {"workers": 0, "device": "cpu", "loader": lambda *_: (network, "abc"),
                   "log": lambda _: None, **options}
        return extract.run_extract(root, output, model, media, **options)
    return call


@pytest.fixture
def images(tmp_path):
    for c, (label, tint) in enumerate(TINTS.items()):
        (tmp_path / "train" / label).mkdir(parents=True)
        for i in range(12):
            picture(100 * c + i, tint).save(tmp_path / "train" / label / f"{i}.png")
    (tmp_path / "test").mkdir()
    for i, tint in enumerate([*TINTS.values()] * 2):
        picture(900 + i, tint).save(tmp_path / "test" / f"t{i}.png")
    return tmp_path


def test_images_from_extraction_to_submission(images, run):
    for name in ("dinov2-base", "siglip2-base"):
        run(images / "train", images / f"train_{name}", name, labeled=True)
        run(images / "test", images / f"test_{name}", name)
    folders = [images / "train_dinov2-base", images / "train_siglip2-base"]
    report = classify.run_compare(folders, images / "run", folds=3, log=lambda _: None)
    assert {c["features"] for c in report["candidates"]} == {"dinov2-base", "siglip2-base", classify.MEAN}
    assert report["candidates"][0]["score"] > 0.9 and report["groups_from"] == "copies"
    sample = images / "sample.csv"
    sample.write_text("id,target\nt1.png,0\nt0.png,0\nt3.png,0\nt2.png,0\n")
    tests = [images / "test_siglip2-base", images / "test_dinov2-base"]
    classify.run_predict(images / "run", tests, images / "sub.csv", sample, ["1", "0"], log=lambda _: None)
    assert [r["target"] for r in rows(images / "sub.csv")] == ["0", "1", "0", "1"]
    with pytest.raises(FileExistsError):
        classify.run_predict(images / "run", tests, images / "sub.csv", sample, ["1", "0"])


def test_a_stopped_run_continues_and_an_unreadable_image_is_marked(images, run, network):
    (images / "train" / "cheat" / "5.png").write_bytes(b"broken")
    out = images / "features"
    run(images / "train", out, labeled=True, chunk=10)
    whole = np.load(out / "features.npy")
    assert np.isnan(whole[[r["status"] != "ok" for r in rows(out / "items.csv")]]).all()
    assert np.isnan(whole).any(1).sum() == 1
    (out / "meta.json").unlink()
    (out / "parts" / "0000010.npz").unlink()
    network.calls = 0
    run(images / "train", out, labeled=True, chunk=10)
    assert network.calls == 10
    np.testing.assert_array_equal(np.load(out / "features.npy"), whole)
    with pytest.raises(FileExistsError, match="complete"):
        run(images / "train", out, labeled=True, chunk=10)
    report = classify.run_compare([out], images / "run", folds=3, log=lambda _: None)
    assert report["items"] == 23


def frames_folder(folder, seed, tint, count=12):
    folder.mkdir(parents=True)
    for i in range(count):
        picture(seed, tint).save(folder / f"frame_{i}.png")


def test_folders_of_frames_are_videos_and_people_stay_in_one_fold(tmp_path, run):
    for c, (label, tint) in enumerate(TINTS.items()):
        for person in range(6):
            for take in range(2):
                frames_folder(tmp_path / "train" / label / f"S{person}" / f"v{take}",
                              100 * c + 10 * person + take, tint)
    for i, tint in enumerate(TINTS.values()):
        frames_folder(tmp_path / "test" / f"test_seq_{i + 9}", 900 + i, tint)
    run(tmp_path / "train", tmp_path / "a", media="videos", labeled=True, group_from_folder=True, frames=4)
    run(tmp_path / "test", tmp_path / "b", media="videos", frames=4)
    assert [r["item"] for r in rows(tmp_path / "b" / "items.csv")] == ["test_seq_9", "test_seq_10"]
    report = classify.run_compare([tmp_path / "a"], tmp_path / "run", "f1", "cheat", folds=3,
                                  log=lambda _: None)
    assert report["groups"] == 6 and report["repeats"] == 3
    classify.run_predict(tmp_path / "run", [tmp_path / "b"], tmp_path / "s.csv", log=lambda _: None)
    assert [r["label"] for r in rows(tmp_path / "s.csv")] == ["cheat", "normal"]
    run(tmp_path / "test", tmp_path / "c", media="videos", frames=6)
    with pytest.raises(ValueError, match="differ from train in: frames"):
        classify.run_predict(tmp_path / "run", [tmp_path / "c"], tmp_path / "s2.csv")


def test_frames_are_read_in_natural_order_and_evenly(tmp_path):
    for i in range(12):
        Image.new("RGB", (8, 8), (i * 10, 0, 0)).save(tmp_path / f"f{i}.png")
    clip = extract.read_clip(tmp_path, 8, 4)
    assert (clip[:, 0, 0, 0] // 10).tolist() == [1, 4, 7, 10]


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_a_video_file_is_read(tmp_path, run):
    subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i",
                    "testsrc=size=64x48:rate=8:duration=2", "-pix_fmt", "yuv420p",
                    str(tmp_path / "a.mp4")], check=True)
    run(tmp_path, tmp_path / "out", media="videos", frames=4)
    assert np.isfinite(np.load(tmp_path / "out" / "features.npy")).all()


def test_an_unknown_layout_names_the_file_types(tmp_path):
    (tmp_path / "test_seq_1").mkdir()
    (tmp_path / "test_seq_1" / "x.npy").write_bytes(b"")
    with pytest.raises(ValueError, match=r"\.npy"):
        extract.list_clips(tmp_path)


def test_wrong_input_is_refused(images, run, capsys):
    with pytest.raises(ValueError, match="needs videos"):
        run(images / "train", images / "x", "vjepa2-large")
    with pytest.raises(ValueError, match="not in a class folder"):
        run(images / "test", images / "x", labeled=True)
    run(images / "train", images / "plain")
    with pytest.raises(ValueError, match="--labeled"):
        classify.run_compare([images / "plain"], images / "run")
    assert main(["extract", "--images", str(images / "test"), "--model", "dinov2-base",
                 "--output", str(images / "y")]) == 2
    assert "--pretrained-policy allowed" in capsys.readouterr().err
    assert main(["models"]) == 0


@pytest.mark.parametrize("name", [n for n, m in models.MODELS.items() if m.kind != "audio"])
def test_every_model_type_works_with_transformers(name, tmp_path):
    """The real architectures, tiny and with random weights, saved and loaded from disk."""
    tf = pytest.importorskip("transformers")
    tiny = {"hidden_size": 24, "num_hidden_layers": 2, "num_attention_heads": 2, "intermediate_size": 48}
    if name == "dinov2-base":
        net = tf.Dinov2Model(tf.Dinov2Config(**tiny, image_size=56, patch_size=14))
        size, width = 56, 48
    elif name.startswith("dinov3"):
        net = tf.DINOv3ViTModel(tf.DINOv3ViTConfig(**tiny, image_size=64, num_register_tokens=4))
        size, width = 64, 48
    elif name == "siglip2-base":
        net = tf.SiglipModel(tf.SiglipConfig(text_config={**tiny, "vocab_size": 50000},
                                             vision_config={**tiny, "image_size": 64, "patch_size": 16}))
        size, width = 64, 24
    else:
        net = tf.VJEPA2Model(tf.VJEPA2Config(hidden_size=24, num_attention_heads=2, num_hidden_layers=2,
                                             crop_size=64, frames_per_clip=8, pred_hidden_size=24,
                                             pred_num_attention_heads=2, pred_num_hidden_layers=1))
        size, width = 64, 24
    net.save_pretrained(tmp_path / "weights")
    network, _ = models.load(name, tmp_path / "weights")
    spec = models.MODELS[name]
    clips = torch.randint(0, 255, (3, 4 if spec.kind == "video" else 1, size, size, 3), dtype=torch.uint8)
    found = models.features(network, spec, clips)
    assert found.shape == (3, width) and np.isfinite(found).all()
    np.testing.assert_allclose(models.features(network, spec, clips[1:2])[0], found[1], atol=1e-5)
    if spec.kind == "image":
        assert models.features(network, spec, clips.repeat(1, 3, 1, 1, 1)).shape == (3, 2 * width)


def test_strength_is_chosen_on_the_other_folds():
    rng = np.random.default_rng(0)
    y = np.arange(120) % 2
    noise = rng.normal(size=(120, 40))
    fold = rng.integers(0, 4, 120)
    probability, strength = classify.out_of_fold(noise, y, fold, classify.make_score("macro_f1", ["a", "b"]))
    assert strength in classify.STRENGTHS
    assert 0.3 < (probability.argmax(1) == y).mean() < 0.65        # pure noise stays near chance
    np.testing.assert_allclose(probability.sum(1), 1)


def test_trainings_side_by_side_give_the_same_answer(monkeypatch):
    from threadpoolctl import threadpool_info
    rng = np.random.default_rng(2)
    y = np.arange(90) % 3
    X = rng.normal(size=(90, 30)) + np.eye(3)[y] @ rng.normal(size=(3, 30))
    fold = np.arange(90) // 3 % 3
    real, threads = classify._classifier, set()

    def watched(strength):
        threads.update(lib["num_threads"] for lib in threadpool_info())
        return real(strength)
    monkeypatch.setattr(classify, "_classifier", watched)
    monkeypatch.setattr(classify, "STRENGTHS", (0.03,))
    probability, _ = classify.out_of_fold(X, y, fold, classify.make_score("macro_f1", ["a", "b", "c"]))
    for f in range(3):
        held = fold == f
        np.testing.assert_allclose(probability[held], real(0.03).fit(X[~held], y[~held]).predict_proba(X[held]),
                                   atol=1e-6)
    assert threads == {1}


def test_report_warns_when_a_fixed_answer_is_as_good(tmp_path):
    rng = np.random.default_rng(1)
    folder = tmp_path / "f"
    folder.mkdir()
    np.save(folder / "features.npy", rng.normal(size=(60, 5)).astype(np.float32))
    with open(folder / "items.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(extract.COLUMNS)
        writer.writerows([f"v{i}", "ab"[i % 6 == 0], f"g{i}", "ok"] for i in range(60))
    (folder / "meta.json").write_text(json.dumps(
        {"model": "vjepa2-large", "repo": "", "revision": "", "weights": "", "media": "videos",
         "frames": 16, "size": 256, "width": 5}))
    classify.run_compare([folder], tmp_path / "run", "accuracy", log=lambda _: None)
    assert "WARNING: nothing beats" in (tmp_path / "run" / "report.txt").read_text()
