import csv
import json

import numpy as np
import pytest
from PIL import Image

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from src.vision import fold_finetune as ff
from src.vision import submission_rounds as sr
from tests.test_vision_fold_finetune import CONFIG, folder, photo, rows, tiny  # noqa: F401

ALLOWED = ["--pretrained-policy", "allowed"]


@pytest.fixture
def work(folder, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setenv("AICA_RUN_LOG", "off")
    monkeypatch.setattr(ff, "load_backbone", lambda name, models_dir=None: tiny(name))
    monkeypatch.setattr(sr, "BASE", {**sr.BASE, "image_size": 32, "epochs": 2})
    monkeypatch.setattr(sr, "TRACKS", {
        "dinov2": [("base", {}), ("clean", {"label_changes": sr.CLEAN})],
        "siglip2": [("base", {"unfreeze_blocks": 1})]})
    (tmp_path / "sample.csv").write_text(
        "id,label\n" + "".join(f"test_{i}.png,\n" for i in (2, 0, 1)), encoding="utf-8")
    sr.run_prepare(folder / "train", folder / "test", tmp_path / "work",
                   ["Aman", "Rusak", "Lainnya"], tmp_path / "sample.csv", folds=2)
    return tmp_path / "work"


def go(work, track="dinov2"):
    return sr.run_next(work, track, ALLOWED, batch_size=8, workers=0, device="cpu")


def test_shrink_keeps_name_shape_and_small_images(tmp_path):
    photo(1, size=900).resize((1200, 900)).save(tmp_path / "a.jpg")
    photo(1, size=60).save(tmp_path / "b.png")
    (tmp_path / "broken.jpg").write_bytes(b"no image")
    (tmp_path / "out").mkdir()
    assert sr.shrink(tmp_path / "a.jpg", tmp_path / "out" / "a.jpg")
    assert sr.shrink(tmp_path / "b.png", tmp_path / "out" / "b.png")
    assert not sr.shrink(tmp_path / "broken.jpg", tmp_path / "out" / "broken.jpg")
    assert Image.open(tmp_path / "out" / "a.jpg").size == (683, 512)
    assert Image.open(tmp_path / "out" / "b.png").size == (60, 60)
    assert not (tmp_path / "out" / "broken.jpg").exists()


def test_class_comes_from_the_folder_or_else_the_name(tmp_path):
    classes = ["Aman", "Rusak"]
    assert sr.class_of(tmp_path / "Aman" / "Aman" / "Rusak_1.jpg", tmp_path, classes) == "Aman"
    assert sr.class_of(tmp_path / "Rusak_00001.jpg", tmp_path, classes) == "Rusak"
    assert sr.class_of(tmp_path / "other_1.jpg", tmp_path, classes) is None


def test_rounds_from_the_first_submission_to_the_blend(work):
    base = go(work)
    assert base["name"] == "dinov2_01_base" and base["kept"]
    submission = rows(work / "submissions" / "dinov2_01_base.csv")
    assert [r["id"] for r in submission] == ["test_2.png", "test_0.png", "test_1.png"]
    clean = go(work)
    assert clean["settings"]["label_changes"].endswith("dinov2_02_clean.csv")
    assert (work / "runs" / "dinov2_02_clean" / "label_changes.csv").exists()
    seed = go(work)
    assert seed["name"] == "dinov2_03_seed43" and seed["seed_only"]
    go(work, "siglip2")
    for path in (work / "runs").glob("*/fold*.pt"):
        path.unlink()                              # not copied from the other computer
    report = sr.run_blend(work)
    probabilities = [sr._read_probabilities(work / "submissions" / f"{ff.Path(m).name}_probabilities.csv")[2]
                     for m in report["members"]]
    expected = (np.mean(probabilities, 0) * report["class_weights"]).argmax(1)
    found = {r["id"]: r["label"] for r in rows(work / "submissions" / "blend_01.csv")}
    assert found == {f"test_{i}.png": report["classes"][c] for i, c in enumerate(expected)}
    sr.run_blend(work)
    assert (work / "submissions" / "blend_02.csv").exists()
    lines = []
    sr.run_status(work, log=lines.append)
    assert any("blend_02" in line for line in lines)


def test_next_trial_starts_from_the_best_one():
    def trial(name, settings, kept, seed_only=False):
        return {"name": name, "settings": settings, "score": 0.5, "kept": kept, "seed_only": seed_only}
    first = trial("a", sr.BASE, True)
    dropped = trial("b", {**sr.BASE, "label_changes": "x.csv"}, False)
    name, settings, _ = sr.next_trial("dinov2", [first, dropped])
    assert name == "detail" and settings["label_changes"] is None and settings["image_size"] == 392
    kept = trial("b", {**sr.BASE, "label_changes": "x.csv"}, True)
    assert sr.next_trial("dinov2", [first, kept])[1]["label_changes"] == "x.csv"
    done = [first] * len(sr.TRACKS["dinov2"])
    name, settings, seed_only = sr.next_trial("dinov2", done)
    assert (name, settings["seed"], seed_only) == ("seed43", 43, True)
    done.append(trial("s", settings, True, True))
    assert sr.next_trial("dinov2", done)[0] == "seed44"


def test_decide_changes_the_starting_point(work):
    go(work)
    second = go(work)
    sr.run_decide(work, second["name"], True)
    assert sr.best_trial(sr.read_trials(work, "dinov2"))["name"] == second["name"]
    sr.run_decide(work, second["name"], False)
    assert sr.best_trial(sr.read_trials(work, "dinov2"))["name"] == "dinov2_01_base"
    with pytest.raises(ValueError, match="must stay"):
        sr.run_decide(work, "dinov2_01_base", False)


def test_interrupted_round_continues(work, monkeypatch):
    original = ff.run_predict

    def stop(*args, **kwargs):
        raise OSError("disk full")
    monkeypatch.setattr(ff, "run_predict", stop)
    with pytest.raises(RuntimeError, match="continues"):
        go(work)
    assert sr.read_trials(work, "dinov2") == []
    monkeypatch.setattr(ff, "run_predict", original)
    monkeypatch.setattr(ff, "run_train", stop)      # the finished training is not repeated
    assert go(work)["name"] == "dinov2_01_base"


def test_unreadable_test_image_still_gets_a_row(folder, tmp_path):  # noqa: F811
    (folder / "test" / "test_9.jpg").write_bytes(b"no image")
    sr.run_prepare(folder / "train", folder / "test", tmp_path / "w", ["Aman", "Rusak", "Lainnya"], folds=2)
    assert Image.open(tmp_path / "w" / "test" / "test_9.jpg").size == (224, 224)
    assert len(rows(tmp_path / "w" / "unreadable.csv")) == 1


def test_practice_test_set_without_organizer_test(folder, tmp_path):  # noqa: F811
    w = tmp_path / "w"
    sr.run_prepare(folder / "train", None, w, ["Aman", "Rusak", "Lainnya"], folds=2)
    truth = rows(w / "practice_labels.csv")
    train = [ff.Path(r["file"]).name for r in rows(w / "folds" / "folds.csv")]
    assert len(train) + len(truth) == 30 and not {r["original"] for r in truth} & set(train)
    assert {r["part"] for r in truth} == {"public", "private"}
    assert sorted(p.name for p in (w / "test").iterdir()) == sorted(r["file"] for r in truth)
    (w / "submissions").mkdir()
    ff._write_csv(w / "submissions" / "s.csv", ["filename", "label"], [[r["file"], r["label"]] for r in truth])
    assert sr.practice_scores(w, w / "submissions" / "s.csv") == {"public": 1.0, "private": 1.0}
    lines = []
    sr.save_trials(w, "dinov2", [{"name": "s", "settings": sr.BASE, "score": 0.5, "kept": True, "seed_only": False}])
    sr.run_status(w, log=lines.append)
    assert "public 1.0000" in lines[0] and "private" not in lines[0]


def test_errors_are_one_line(tmp_path, capsys):
    assert sr.main(["next", "--work", str(tmp_path), "--track", "dinov2"]) == 2
    assert "Run prepare first" in capsys.readouterr().err
