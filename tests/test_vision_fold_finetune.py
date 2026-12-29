import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from src.vision.image_groups import group_images

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
from torch import nn

from src.vision import fold_finetune as ff


class TinyBackbone(nn.Module):
    """Same interface as a transformers DINOv2 model."""

    def __init__(self, width=8, layers=3):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=width)
        self.embed = nn.Conv2d(3, width, 16, 16)
        self.token = nn.Parameter(torch.zeros(1, 1, width))
        self.encoder = nn.Module()
        self.encoder.layer = nn.ModuleList(nn.Linear(width, width) for _ in range(layers))
        self.layernorm = nn.LayerNorm(width)

    def forward(self, pixel_values):
        h = self.embed(pixel_values).flatten(2).transpose(1, 2)
        h = torch.cat([self.token.expand(len(h), -1, -1) + h.mean(1, keepdim=True), h], 1)
        for layer in self.encoder.layer:
            h = h + layer(h).tanh()
        return SimpleNamespace(last_hidden_state=self.layernorm(h))


def tiny(_name):
    torch.manual_seed(0)
    return TinyBackbone()


CONFIG = ff.FoldConfig(folds=2, epochs=25, batch_size=8, image_size=32, num_workers=0,
                       head_rate=3e-2, block_rate=1e-3)


def photo(seed, tint=(0, 0, 0), size=96):
    """A random smooth picture."""
    rng = np.random.default_rng(seed)
    small = Image.fromarray(rng.integers(40, 170, (5, 5, 3), np.uint8))
    pixels = np.asarray(small.resize((size, size), Image.Resampling.BICUBIC), int)
    return Image.fromarray(np.clip(pixels + np.array(tint), 0, 255).astype(np.uint8))


@pytest.fixture
def folder(tmp_path):
    tints = {"Aman": (80, 0, 0), "Lainnya": (0, 80, 0), "Rusak": (0, 0, 80)}
    for c, (name, tint) in enumerate(tints.items()):
        (tmp_path / "train" / name).mkdir(parents=True)
        for i in range(10):
            photo(100 * c + i, tint).save(tmp_path / "train" / name / f"{name}_{i}.png")
    (tmp_path / "test").mkdir()
    for i, tint in enumerate(tints.values()):
        photo(900 + i, tint).save(tmp_path / "test" / f"test_{i}.png")
    return tmp_path


def rows(path):
    with open(path, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_copies_are_grouped_and_other_photos_are_not(tmp_path):
    rng = np.random.default_rng(0)
    original = photo(1)
    noisy = np.clip(np.asarray(original, int) * 0.8 + rng.normal(0, 30, (96, 96, 3)), 0, 255)
    images = [original, Image.fromarray(noisy.astype(np.uint8)), original.rotate(33),
              original.rotate(-50), original.transpose(Image.Transpose.FLIP_LEFT_RIGHT).rotate(20),
              photo(2), photo(3).rotate(33), Image.new("RGB", (96, 96)), Image.new("RGB", (96, 96))]
    paths = []
    for i, image in enumerate(images):
        paths.append(tmp_path / f"{i}.png")
        image.save(paths[-1])
    groups = group_images(paths).tolist()
    assert len(set(groups[:5])) == 1
    assert len(set(groups[4:])) == 5       # other photos and flat images stay alone


def test_train_resume_and_predict(folder):
    turned = Image.open(folder / "train/Aman/Aman_0.png").rotate(30)
    turned.save(folder / "train/Rusak/copy.png")
    run, log = folder / "run", []
    report = ff.run_train(folder / "train", run, CONFIG, device="cpu",
                          backbone_loader=tiny, log=log.append)
    assert report["classes"] == ["Aman", "Lainnya", "Rusak"]
    assert report["out_of_fold"]["macro_f1"] > 0.8
    plan = {r["file"].replace("\\", "/").rsplit("/", 1)[-1]: r for r in rows(run / "folds.csv")}
    assert plan["Aman_0.png"]["fold"] == plan["copy.png"]["fold"]
    assert len(rows(run / "copies_with_other_labels.csv")) == 2
    # A model that never saw the wrong label points at it.
    assert "copy.png" in rows(run / "label_suspects.csv")[0]["file"]

    (run / "fold1.pt").unlink()
    log.clear()
    again = ff.run_train(folder / "train", run, CONFIG, device="cpu",
                         backbone_loader=tiny, log=log.append)
    assert "Fold 1/2 is already trained" in log
    assert again["out_of_fold"] == report["out_of_fold"]
    with pytest.raises(ValueError, match="other settings"):
        ff.run_train(folder / "train", run, ff.FoldConfig(), backbone_loader=tiny)

    sample = folder / "sample.csv"
    sample.write_text("id,kelas\ntest_2.png,Aman\ntest_0.png,Aman\ntest_1.png,Aman\n")
    ff.run_predict(folder / "test", folder / "sub.csv", sample, run=run, config=CONFIG,
                   device="cpu", backbone_loader=tiny, log=log.append)
    assert [(r["id"], r["kelas"]) for r in rows(folder / "sub.csv")] == [
        ("test_2.png", "Rusak"), ("test_0.png", "Aman"), ("test_1.png", "Lainnya")]
    with pytest.raises(FileExistsError):
        ff.run_predict(folder / "test", folder / "sub.csv", run=run, backbone_loader=tiny)


def test_notebook_checkpoints_are_averaged(folder):
    (folder / "ckpt").mkdir()
    for k in range(2):
        torch.manual_seed(k)
        model = ff.build_model(tiny(""), 3, 2)
        torch.save({"epoch": 1, "state": model.state_dict(), "val_f1": np.float64(0.8)},
                   folder / "ckpt" / f"fold{k}.pt")
    def run(output, folder_name="ckpt", **extra):
        return ff.run_predict(folder / "test", folder / output, checkpoints=folder / folder_name,
                              config=CONFIG, device="cpu", backbone_loader=tiny,
                              log=lambda _: None, **extra)
    both = run("a.csv", classes=["Aman", "Rusak", "Lainnya"], class_weights=[0, 0, 1])
    assert {r["label"] for r in rows(folder / "a.csv")} == {"Lainnya"}
    singles = []
    for k in range(2):
        (folder / f"only{k}").mkdir()
        (folder / "ckpt" / f"fold{k}.pt").rename(folder / f"only{k}" / f"fold{k}.pt")
        singles.append(run(f"{k}.csv", f"only{k}", classes=["Aman", "Rusak", "Lainnya"]))
    np.testing.assert_allclose(both, np.mean(singles, 0), atol=1e-6)
    with pytest.raises(ValueError, match="--classes"):
        run("b.csv", "only0")


def test_checkpoint_of_another_model_is_refused(tmp_path):
    model = ff.build_model(tiny(""), 3, 1)
    state = {k: v for k, v in model.state_dict().items() if not k.startswith("head")}
    torch.save({"state": state}, tmp_path / "fold0.pt")
    with pytest.raises(ValueError, match="does not fit"):
        ff.load_state(model, tmp_path / "fold0.pt")


def test_class_weights_help_a_rare_class_and_are_scored_on_other_folds():
    rng = np.random.default_rng(0)
    y = np.array([0] * 300 + [1] * 60)
    second = np.where(y == 1, 0.4, 0.15) + rng.normal(0, 0.05, 360)
    p = np.c_[1 - second, second]
    folds = np.arange(360) % 5
    weights = ff.tune_class_weights(p, y, ["a", "b"])
    assert weights[0] == 1 and weights[1] > 1.3
    predicted = ff.cross_tuned_predictions(p, y, folds, ["a", "b"])
    assert ff.scores(y, predicted, ["a", "b"])["macro_f1"] > 0.9


def test_submission_checks_names_and_numeric_labels(tmp_path):
    sample = tmp_path / "s.csv"
    sample.write_text("id,label\nx.jpg,0\n")
    with pytest.raises(ValueError, match="No single test image"):
        ff.submission_table(["y.jpg"], ["Aman"], sample)
    with pytest.raises(ValueError, match="--label-values"):
        ff.submission_table(["x.jpg"], ["Aman"], sample)
    ff.write_submission(ff.submission_table(["x.jpg"], ["2"], sample), tmp_path / "o.csv")
    assert rows(tmp_path / "o.csv") == [{"id": "x.jpg", "label": "2"}]


def test_command_line_needs_the_rules_checked(folder, capsys):
    assert ff.main(["train", "--images", str(folder / "train"), "--output",
                    str(folder / "run")]) == 2
    assert "--pretrained-policy allowed" in capsys.readouterr().err
    assert not (folder / "run").exists()


def test_blend_of_two_runs(folder):
    log = []
    options = {"device": "cpu", "backbone_loader": tiny, "log": log.append}
    ff.run_train(folder / "train", folder / "a", CONFIG, **options)
    other = ff.FoldConfig(**{**vars(CONFIG), "seed": 7, "backbone": "other"})
    ff.run_train(folder / "train", folder / "b", other, **options, same_folds_as=folder / "a")
    assert ([(r["file"], r["fold"]) for r in rows(folder / "a" / "folds.csv")]
            == [(r["file"], r["fold"]) for r in rows(folder / "b" / "folds.csv")])
    report = ff.run_blend([folder / "a", folder / "b"], folder / "blend", log=log.append)
    assert [len(c["runs"]) for c in report["candidates"]].count(2) == 1
    assert 0 < report["macro_f1_choice_on_other_folds"] <= report["candidates"][0]["macro_f1"] + 1e-9

    # Whatever won, predicting with both members is the mean of the two runs.
    path = folder / "blend" / "report.json"
    path.write_text(json.dumps({**report, "members": [str(folder / "a"), str(folder / "b")]}))
    predict = {"config": CONFIG, **options}
    singles = [ff.run_predict(folder / "test", folder / f"{r}.csv", run=folder / r, **predict) for r in "ab"]
    both = ff.run_predict(folder / "test", folder / "both.csv", run=folder / "blend", **predict)
    np.testing.assert_allclose(both, np.mean(singles, 0), atol=1e-6)
    assert not np.allclose(singles[0], singles[1])
    with pytest.raises(ValueError, match="itself a blend"):
        ff.run_blend([folder / "a", folder / "blend"], folder / "c")


def fake_run(path, probabilities, y, folds):
    path.mkdir()
    names = ["x", "y"]
    (path / "report.json").write_text(json.dumps({"classes": names}))
    with open(path / "folds.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["file", "label", "group", "fold"])
        writer.writerows([i, names[c], i, f] for i, (c, f) in enumerate(zip(y, folds)))
    for k in set(folds):
        np.save(path / f"oof{k}.npy", probabilities[folds == k])


def test_blend_keeps_only_what_helps_and_needs_equal_folds(tmp_path):
    rng = np.random.default_rng(0)
    y, folds = rng.integers(0, 2, 400), np.arange(400) % 4

    def run(name, signal, folds=folds):
        p = 1 / (1 + np.exp(-(signal * (y * 2 - 1) + rng.normal(size=400))))
        fake_run(tmp_path / name, np.c_[1 - p, p], y, folds)
        return tmp_path / name
    good, equal, noise = run("good", 1.0), run("equal", 1.0), run("noise", 0.0)
    log = []
    report = ff.run_blend([good, equal, noise], tmp_path / "blend", log=log.append)
    assert [Path(m).name for m in report["members"]] == ["good", "equal"]
    assert ff.run_blend([good, noise], tmp_path / "one", log=log.append)["members"] == [str(good)]
    assert "Averaging does not help" in log[-1]
    with pytest.raises(ValueError, match="--same-folds-as"):
        ff.run_blend([good, run("moved", 1.0, folds[::-1])], tmp_path / "bad")


@pytest.mark.parametrize("kind", ["dinov2", "dinov3", "siglip2"])
def test_real_architectures_train_only_the_last_blocks(kind, tmp_path):
    """Tiny models with random weights, saved and loaded like the real ones."""
    tf = pytest.importorskip("transformers")
    size = {"hidden_size": 24, "num_hidden_layers": 3, "num_attention_heads": 2, "intermediate_size": 48}
    if kind == "dinov2":
        net = tf.Dinov2Model(tf.Dinov2Config(**size, image_size=32, patch_size=16))
        frozen, trained, mean = "encoder.layer.1.", "encoder.layer.2.", ff.IMAGENET
    elif kind == "dinov3":
        net = tf.DINOv3ViTModel(tf.DINOv3ViTConfig(**size, image_size=32, num_register_tokens=4))
        frozen, trained, mean = "model.layer.1.", "model.layer.2.", ff.IMAGENET
    else:
        net = tf.SiglipModel(tf.SiglipConfig(text_config={**size, "vocab_size": 50000},
                                             vision_config={**size, "image_size": 32, "patch_size": 16}))
        frozen, trained, mean = "encoder.layers.1.", "encoder.layers.2.", ff.HALF
    net.half().save_pretrained(tmp_path / "net")
    model = ff.build_model(ff.load_backbone(str(tmp_path / "net")), 3, 1)
    assert model.normalization == mean
    before = {n: p.clone() for n, p in model.named_parameters()}
    images = [tmp_path / f"{i}.png" for i in range(8)]
    for i, path in enumerate(images):
        photo(i).save(path)
    config = ff.FoldConfig(epochs=1, batch_size=4, image_size=32, num_workers=0)
    ff.train_fold(model, ff.Images(images, [0, 1, 2, 0, 1, 2, 0, 1], 32), config, "cpu", 0, lambda _: None)
    changed = {n for n, p in model.named_parameters() if not torch.equal(p, before[n])}
    assert any(trained in n for n in changed) and not any(frozen in n for n in changed)
    assert all(n.startswith("head.") or model.get_parameter(n).requires_grad for n in changed)
    torch.save({"state": {n: v for n, v in model.state_dict().items()
                          if model.get_parameter(n).requires_grad}}, tmp_path / "fold0.pt")
    again = ff.build_model(ff.load_backbone(str(tmp_path / "net")), 3, 1)
    ff.load_state(again, tmp_path / "fold0.pt")
    probabilities = [ff.predict_probabilities(m, ff.Images(images, size=32), config, "cpu")
                     for m in (model, again)]
    np.testing.assert_allclose(*probabilities, atol=1e-6)


def test_an_unknown_backbone_is_refused():
    model = nn.Linear(2, 2)
    model.config = SimpleNamespace(model_type="resnet", hidden_size=2)
    with pytest.raises(ValueError, match="not supported"):
        ff.build_model(model, 3, 1)


# ------------------------------------------------------------- label changes

def noisy_run(path):
    """Ten images per class; Aman_0 and Lainnya_0 surely look like Rusak, Aman_1 only a little."""
    path.mkdir()
    lines = []
    for c, name in enumerate(["Aman", "Lainnya", "Rusak"]):
        for i in range(10):
            p = [0.05] * 3
            p[c] = 0.9
            if i == 0 and name != "Rusak":
                p = [0.02, 0.02, 0.96]
            if i == 1 and name == "Aman":
                p = [0.45, 0.0, 0.55]
            lines.append([f"{name}_{i}.png", name, "?", *p])
    ff._write_csv(path / "out_of_fold.csv",
                  ["file", "label", "predicted", "prob_Aman", "prob_Lainnya", "prob_Rusak"], lines)
    return path


def test_clean_lists_sure_suspects_and_protects_a_class(tmp_path):
    run = noisy_run(tmp_path / "run")
    ff.run_clean(run, tmp_path / "all.csv")
    assert [r["file"] for r in rows(tmp_path / "all.csv")] == ["Aman_0.png", "Lainnya_0.png"]
    ff.run_clean(run, tmp_path / "keep.csv", keep=["Lainnya"])
    found = rows(tmp_path / "keep.csv")
    assert [(r["file"], r["old_label"], r["new_label"]) for r in found] == [("Aman_0.png", "Aman", "")]
    assert "Rusak" in found[0]["reason"]
    assert ff.run_clean(run, tmp_path / "few.csv", max_share=0.05) == []


def test_training_labels_leave_out_relabel_and_refuse(tmp_path):
    path = tmp_path / "changes.csv"
    ff._write_csv(path, ["file", "old_label", "new_label"], [["a", "Aman", ""], ["b", "Aman", "Rusak"]])
    files, classes = ["a", "b", "c"], ["Aman", "Rusak"]
    assert ff.training_labels(files, ["Aman", "Aman", "Rusak"], classes, path) == [None, "Rusak", "Rusak"]
    with pytest.raises(ValueError, match="does not fit"):
        ff.training_labels(files, ["Rusak", "Aman", "Rusak"], classes, path)


def test_label_changes_touch_training_only(folder, tmp_path, monkeypatch):
    settings = ff.FoldConfig(**{**CONFIG.__dict__, "epochs": 1})
    ff.run_train(folder / "train", tmp_path / "a", settings, backbone_loader=tiny, device="cpu")
    first = rows(tmp_path / "a" / "folds.csv")
    changes = tmp_path / "changes.csv"
    ff._write_csv(changes, ["file", "old_label", "new_label"], [[first[0]["file"], first[0]["label"], ""]])
    trained = []
    original = ff.train_fold

    def spy(model, train_set, *args, **kwargs):
        trained.append(train_set.files)
        return original(model, train_set, *args, **kwargs)
    monkeypatch.setattr(ff, "train_fold", spy)
    report = ff.run_train(folder / "train", tmp_path / "b", settings, backbone_loader=tiny, device="cpu",
                          same_folds_as=tmp_path / "a", label_changes=changes)
    assert not any(first[0]["file"] in files for files in trained)
    assert report["images"] == 30 and rows(tmp_path / "b" / "folds.csv") == first
    with pytest.raises(ValueError, match="other label changes"):
        ff.run_train(folder / "train", tmp_path / "b", settings, backbone_loader=tiny, device="cpu")
