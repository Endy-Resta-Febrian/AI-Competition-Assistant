import json

import numpy as np
import pytest
from PIL import Image

from src.vision import panoptic as pn

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from src.vision import panoptic_finetune as pf

CONFIG = pf.PanopticConfig(folds=2, epochs=50, batch_size=2, image_size=64, num_workers=0,
                           backbone_rate=3e-3, head_rate=3e-3)


def tiny(_name, classes):
    """A very small SegFormer with random weights."""
    return transformers.SegformerForSemanticSegmentation(transformers.SegformerConfig(
        num_labels=classes, depths=[1, 1, 1, 1], hidden_sizes=[16, 16, 32, 32], decoder_hidden_size=32,
        num_attention_heads=[1, 1, 2, 2], hidden_dropout_prob=0.0, classifier_dropout_prob=0.0,
        drop_path_rate=0.0))


def scene(seed, size=(64, 96)):
    """A smooth random background, a green strip (stuff 1) and red and blue squares (things 2 and 5)."""
    rng = np.random.default_rng(seed)
    small = Image.fromarray(rng.integers(60, 170, (4, 6), np.uint8))
    pixels = np.repeat(np.asarray(small.resize(size[::-1], Image.Resampling.BICUBIC), int)[..., None], 3, 2)
    segments = []
    strip = np.zeros(size, bool)
    strip[size[0] - int(rng.integers(12, 20)):] = True
    places = rng.permutation(3)
    for category, place, colour in ((1, None, 1), (2, places[0], 0), (2, places[1], 0), (5, places[2], 2)):
        mask = strip
        if place is not None:
            mask = np.zeros(size, bool)
            top, left, side = int(rng.integers(2, 16)), int(place * 32 + rng.integers(2, 8)), int(rng.integers(16, 22))
            mask[top:top + side, left:left + side] = True
        pixels[mask] = 30
        pixels[mask, colour] = 220
        segments.append({"category_id": category,
                         "segmentation": {"size": list(size), "counts": pn.encode_rle(mask)}})
    return Image.fromarray(pixels.astype(np.uint8)), segments


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    root = tmp_path_factory.mktemp("task4")
    for part, count, start in (("train", 16, 0), ("test", 4, 100)):
        (root / part).mkdir()
        lines = []
        for i in range(count):
            image, segments = scene(start + i)
            image.save(root / part / f"{part}_{i}.png")
            lines.append((f"{part}_{i}", segments))
        with open(root / f"{part}.csv", "w", encoding="utf-8", newline="") as handle:
            writer = pf.csv.writer(handle)
            writer.writerow(["image_id", "segments"])
            writer.writerows([n, json.dumps(s if part == "train" else [])] for n, s in lines)
        if part == "test":
            truth = dict(lines)
    return root, truth


@pytest.fixture(scope="module")
def run(data):
    root, _ = data
    report = pf.run_train(root / "train", root / "train.csv", root / "run", [1], CONFIG, device="cpu",
                          model_loader=tiny, log=lambda _: None)
    return root / "run", report


def test_learns_and_writes_a_valid_submission(data, run):
    root, truth = data
    folder, report = run
    assert report["data"]["categories"] == [1, 2, 5]
    assert max(report["out_of_fold"]["pq"], report["out_of_fold_with_limits"]["pq"]) > 0.8
    target = pf.run_predict(folder, root / "test", root / "test.csv", root / "sub.csv", "cpu", log=lambda _: None)
    assert pn.check_submission(target, root / "test.csv", root / "test", [1, 2, 5], [1]) == []
    answers = pn.read_annotations(target)
    score = pn.score_images((pn.true_segments(answers[n]), pn.true_segments(truth[n])) for n in truth)
    assert score["pq"] > 0.8
    with pytest.raises(FileExistsError):
        pf.run_predict(folder, root / "test", root / "test.csv", target, "cpu")


def test_an_interrupted_run_continues(data, run):
    root, _ = data
    folder, report = run
    (folder / "report.json").unlink()

    def never(*_):
        raise AssertionError("trained again")
    again = pf.run_train(root / "train", root / "train.csv", folder, [1], CONFIG, device="cpu",
                         model_loader=never, log=lambda _: None)
    assert again["out_of_fold"]["pq"] == pytest.approx(report["out_of_fold"]["pq"])
    other = pf.PanopticConfig(folds=2, epochs=3, batch_size=2, image_size=64)
    with pytest.raises(ValueError, match="other settings"):
        pf.run_train(root / "train", root / "train.csv", folder, [1], other, device="cpu",
                     model_loader=never, log=lambda _: None)


def test_limits_remove_small_wrong_segments():
    rows = [{"image": "a", "category": 2, "share": 0.1, "confidence": 0.9, "iou": 0.8} for _ in range(4)]
    rows += [{"image": "a", "category": 2, "share": 0.0003, "confidence": 0.9, "iou": 0.0} for _ in range(8)]
    rules = pf.choose_rules(rows, {2: 4}, [2, 3])
    kept = pf.apply_rules(rows, rules)
    assert len(kept) == 4
    assert pn.panoptic_quality(kept, {2: 4})["pq"] == pytest.approx(0.8)
    assert rules[3] == (0.0, 0.0)


def test_loss_ignores_the_border_and_falls_for_a_right_answer():
    target = torch.zeros(1, 32, 32, dtype=torch.long)
    target[:, 8:24, 8:24] = 1
    target[:, 30:] = pf.IGNORE
    right = torch.stack([(target == 0) * 9.0, (target == 1) * 9.0], 1).float()
    assert pf.segmentation_loss(right, target) < 0.05 < pf.segmentation_loss(-right, target)
    assert pf.segmentation_loss(right, torch.full_like(target, pf.IGNORE)) == 0


def test_crops_keep_picture_and_labels_together(tmp_path):
    image, segments = scene(3)
    image.save(tmp_path / "x.png")
    pairs = pf.make_cache(tmp_path / "cache", ["x"], [tmp_path / "x.png"], {"x": segments}, [1, 2, 5], 96)
    crops = pf.Crops(pairs, 64)
    torch.manual_seed(0)
    for _ in range(5):
        pixels, target = crops[0]
        assert pixels.shape == (3, 64, 64) and target.shape == (64, 64)
        assert set(target.unique().tolist()) <= {0, 1, 2, 3, pf.IGNORE}
        if (target == 1).sum() > 50:            # the strip is green
            assert pixels[1][target == 1].mean() > pixels[0][target == 1].mean()


def test_the_command_needs_a_statement_about_the_rules(tmp_path, capsys):
    assert pf.main(["train", "--images", str(tmp_path), "--annotations", "x.csv", "--stuff", "1",
                    "--output", str(tmp_path / "o")]) == 2
    assert "pretrained" in capsys.readouterr().err
