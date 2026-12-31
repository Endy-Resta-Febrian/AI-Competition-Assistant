import csv

import pytest

from src.pretrained.labels import apply_labels


@pytest.fixture
def items(tmp_path):
    root = tmp_path / "train_images"
    (root / "sub").mkdir(parents=True)
    paths = [root / "A1.JPG", root / "a2.jpg", root / "a3.jpg", root / "a4.jpg", root / "sub" / "b.v1.jpg"]
    for path in paths:
        path.touch()
    return root, paths


@pytest.fixture
def label(items, tmp_path):
    def call(text, paths=None, **options):
        (tmp_path / "labels.csv").write_text(text, encoding="utf-8-sig")
        said = []
        kept, rows = apply_labels(paths or items[1], items[0], tmp_path / "labels.csv", log=said.append, **options)
        assert [r["item"] for r in rows] == [p.relative_to(items[0]).as_posix() for p in kept]
        return {r["item"]: r["label"] for r in rows}, rows, "\n".join(said)
    return call


@pytest.mark.parametrize("names", [("a1.jpg", "a2.jpg", "a3.jpg", "a4.jpg", "b.v1.jpg"), ("a1", "a2", "a3", "a4", "b.v1"),
                                   ("train_images/a1.jpg", "./a2.jpg", "x\\a3.jpg", "a4", "sub/b.v1.jpg")])
def test_ids_are_found_in_every_form(label, names):
    found, _, said = label("image_id;class\n" + "".join(f"{n};{c}\n" for n, c in zip(names, "xyxyx")))
    assert found == {"A1.JPG": "x", "a2.jpg": "y", "a3.jpg": "x", "a4.jpg": "y", "sub/b.v1.jpg": "x"}
    assert "class by image_id" in said and "WARNING" not in said


def test_columns_groups_and_missing_items(label):
    text = "no,file,age,sick,patient\n1,a1,30,yes,p1\n2,a2,31,no,p1\n3,a3,,YES,p2\n4,a4,9,,p2\n5,zz,9,no,p3\n"
    _, rows, said = label(text, label_columns=["sick"], group_column="patient", classes=["yes", "no"])
    assert [(r["label"], r["group"]) for r in rows] == [("yes", "p1"), ("no", "p1"), ("yes", "p2")]
    assert "2 items have no label" in said and "1 rows of the labels file name no item" in said and "1 rows have an empty" in said
    with pytest.raises(ValueError, match="--label-column"):
        label(text)
    with pytest.raises(ValueError, match="nothere"):
        label(text, id_column="nothere", label_columns=["sick"])


def test_one_column_per_class(label):
    text = "id,healthy,rust\na1,1,0\na2,0,1\na3,0,1.0\na4,1,0\n"
    assert list(label(text)[0].values()) == ["healthy", "rust", "rust", "healthy"]
    with pytest.raises(ValueError, match="exactly one class"):
        label(text + "b.v1,1,1\n")


def test_wrong_files_are_explained(label, items):
    for text, message in (("id,label\nq1,x\nq2,y\n", "First item: A1.JPG"), ("id,label\na1,x\na2,y\nA1,y\n", "two different labels"),
                          ("id,score\na1,0.1\na2,0.2\na3,0.3\na4,0.4\n", "not a class"), ("id\na1\n", "header"),
                          ("id,label,label\na1,x,y\n", "same name")):
        with pytest.raises(ValueError, match=message):
            label(text)
    twin = items[0] / "sub" / "a2.jpg"
    text = "id,label\na1,x\na2,y\na3,x\na4,y\n"
    with pytest.raises(ValueError, match="several items"):
        label(text, paths=[*items[1], twin])
    assert label(text.replace("a2,", "sub/a2.jpg,"), paths=[*items[1], twin])[0]["sub/a2.jpg"] == "y"


def test_from_csv_labels_to_submission(tmp_path):
    pytest.importorskip("torch")
    from src.pretrained import classify, extract
    from tests.test_pretrained import TINTS, Colors, picture
    for part, count in (("train", 24), ("test", 4)):
        (tmp_path / part).mkdir()
        rows = [(f"{part}{i}", list(TINTS)[i % 2]) for i in range(count)]
        for i, (name, kind) in enumerate(rows):
            picture(1000 * len(part) + i, TINTS[kind]).save(tmp_path / part / f"{name}.png")
        with (tmp_path / f"{part}.csv").open("w", encoding="utf-8", newline="") as handle:
            csv.writer(handle).writerows([("id", "label"), *(rows if part == "train" else [(n, "") for n, _ in rows])])
    network = Colors()
    options = {"workers": 0, "device": "cpu", "loader": lambda *_: (network, "abc"), "log": lambda _: None}
    labels = {"file": tmp_path / "train.csv"}
    with pytest.raises(ValueError, match="either --labels"):
        extract.run_extract(tmp_path / "train", tmp_path / "a", "dinov2-base", "images", labeled=True, labels=labels, **options)
    extract.run_extract(tmp_path / "train", tmp_path / "a", "dinov2-base", "images", labels=labels, **options)
    extract.run_extract(tmp_path / "test", tmp_path / "b", "dinov2-base", "images", **options)
    report = classify.run_compare([tmp_path / "a"], tmp_path / "run", folds=3, repeats=1, log=lambda _: None)
    assert report["candidates"][0]["score"] > 0.9
    classify.run_predict(tmp_path / "run", [tmp_path / "b"], tmp_path / "s.csv", tmp_path / "test.csv", log=lambda _: None)
    with (tmp_path / "s.csv").open(encoding="utf-8", newline="") as handle:
        assert [(r["id"], r["label"]) for r in csv.DictReader(handle)] == [(f"test{i}", list(TINTS)[i % 2]) for i in range(4)]
