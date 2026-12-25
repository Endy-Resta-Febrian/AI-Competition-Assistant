import csv
import json

import numpy as np
import pytest
from PIL import Image

from src.prediction_submission.validation import validate_file
from src.vision import panoptic as pn


def slow_rle(mask):
    """The function printed in the task description of ARKAVIDIA task 4."""
    pixels = (mask > 0).astype(np.uint8).T.reshape(-1)
    counts, previous, run_length = [], 0, 0
    for pixel in pixels:
        if pixel == previous:
            run_length += 1
        else:
            counts.append(run_length)
            run_length, previous = 1, int(pixel)
    counts.append(run_length)
    return counts


def segment(category, mask):
    return {"category_id": category, "segmentation": {"size": list(mask.shape), "counts": pn.encode_rle(mask)}}


def box(top, left, bottom, right, size=(20, 30)):
    mask = np.zeros(size, bool)
    mask[top:bottom, left:right] = True
    return mask


def write(path, rows, header=("image_id", "segments")):
    with open(path, "w", encoding="utf-8", newline="") as handle:
        csv.writer(handle).writerows([header, *rows])
    return path


def test_rle_equals_the_organizers_function_and_comes_back():
    rng = np.random.default_rng(0)
    masks = [rng.random((h, w)) < p for h, w in ((1, 1), (2, 2), (7, 13), (30, 4)) for p in (0, 0.1, 0.5, 1)]
    for mask in masks:
        counts = pn.encode_rle(mask)
        assert counts == slow_rle(mask)
        back = pn.decode_rle({"size": list(mask.shape), "counts": counts})
        assert back.shape == mask.shape and (back == mask).all()


@pytest.mark.parametrize("bad", [
    {"size": [2, 2], "counts": [5]}, {"size": [2, 2], "counts": "abc"}, {"size": [2, 2], "counts": [-1, 5]},
    {"size": [0, 2], "counts": []}, {"size": [2, 2], "counts": [True, 3]}, {"counts": [4]}, None])
def test_bad_rle_is_refused(bad):
    with pytest.raises(ValueError):
        pn.decode_rle(bad)


def test_annotations_per_image_and_per_segment_are_the_same(tmp_path):
    a, b = segment(1, box(0, 0, 5, 5)), segment(2, box(8, 8, 12, 12))
    lists = write(tmp_path / "lists.csv", [["x", json.dumps([a, b])], ["y", "[]"]])
    single = write(tmp_path / "single.csv", [["x", s["category_id"], json.dumps(s["segmentation"])] for s in (a, b)],
                   ("image_id", "category_id", "segmentation"))
    assert pn.read_annotations(lists) == {"x": [a, b], "y": []}
    assert pn.read_annotations(single) == {"x": [a, b]}
    broken = write(tmp_path / "broken.csv", [["x", "[{}]"]])
    with pytest.raises(ValueError, match="line 2"):
        pn.read_annotations(broken)


def test_things_are_split_and_stuff_is_not():
    classes = np.zeros((20, 30), np.uint8)
    for number, column in ((1, 0), (2, 15)):
        classes[2:5, column:column + 4] = classes[10:16, column:column + 4] = number
    found = pn.split_segments(classes, [1, 4], stuff=[1])
    assert [s[0] for s in found] == [1, 4, 4]
    assert found[0][1].sum() == 36
    limited = pn.split_segments(classes, [1, 4], [1], rules={4: (0.03, 0.0)})
    assert [s[0] for s in limited] == [1, 4]
    diagonal = np.eye(4, dtype=np.uint8)
    assert len(pn.split_segments(diagonal, [2], [], 8)) == 1
    assert len(pn.split_segments(diagonal, [2], [], 4)) == 4


def test_panoptic_quality_by_hand():
    truth = [(1, box(0, 0, 10, 10)), (2, box(12, 0, 16, 10)), (2, box(12, 20, 16, 30))]
    predicted = [(1, box(0, 0, 10, 8)),             # IoU 0.8
                 (2, box(12, 0, 16, 10)),           # IoU 1
                 (2, box(12, 20, 16, 25)),          # IoU 0.5 is not enough
                 (3, box(0, 20, 2, 22))]            # class only in the prediction
    result = pn.score_images([(predicted, truth)])
    assert result["classes"][1]["pq"] == pytest.approx(0.8)
    assert result["classes"][2]["pq"] == pytest.approx(1 / (1 + 0.5 + 0.5))
    assert result["classes"][3]["pq"] == 0
    assert result["pq"] == pytest.approx((0.8 + 0.5 + 0) / 3)
    assert pn.score_images([([], [])])["pq"] == 1
    assert pn.score_images([([], truth)])["pq"] == 0


def test_inspect_measures_touching_objects():
    apart = {"a": [segment(2, box(0, 0, 5, 5)), segment(2, box(0, 10, 5, 15))]}
    touching = {"a": [segment(2, box(0, 0, 5, 5)), segment(2, box(0, 5, 5, 10))]}
    assert pn.inspect(apart, [], log=lambda _: None)["ceiling"]["pq"] == 1
    lines = []
    assert pn.inspect(touching, [], log=lines.append)["ceiling"]["pq"] == 0
    assert any("touch" in line for line in lines)


def test_submission_check(tmp_path):
    (tmp_path / "test").mkdir()
    for name in ("a", "b"):
        Image.new("RGB", (30, 20)).save(tmp_path / "test" / f"{name}.png")
    sample = write(tmp_path / "sample.csv", [["a", "[]"], ["b", "[]"]])
    left, right = segment(1, box(0, 0, 5, 5)), segment(2, box(0, 5, 5, 10))

    def problems(*cells):
        path = write(tmp_path / "sub.csv", list(zip("ab", cells)))
        return [p for _, p in pn.check_submission(path, sample, tmp_path / "test", [1, 2], [1])]
    assert problems(json.dumps([left, right]), "[]") == []
    assert problems(json.dumps([left, segment(2, box(0, 4, 5, 10))]), "[]") == ["masks overlap"]
    assert problems(json.dumps([segment(9, box(0, 0, 5, 5))]), "nothing") == ["unknown category_id 9", "not JSON"]
    assert "an empty mask" in problems(json.dumps([segment(1, box(0, 0, 0, 0))]), "[]")
    assert "size" in problems(json.dumps([segment(1, np.ones((30, 20)))]), "[]")[0]
    assert "stuff class 1" in problems(json.dumps([left, segment(1, box(9, 9, 12, 12))]), "[]")[0]
    swapped = write(tmp_path / "swapped.csv", [["b", "[]"], ["a", "[]"]])
    assert pn.check_submission(swapped, sample)[0][0] == "file"


def test_general_validator_sees_bad_masks_and_reads_long_cells(tmp_path):
    sample = write(tmp_path / "sample.csv", [["a", "[]"], ["b", "[]"]])
    checker = np.indices((400, 400)).sum(0) % 2 == 0
    long = json.dumps([segment(1, checker)])
    assert len(long) > 131072
    assert validate_file(write(tmp_path / "good.csv", [["a", long], ["b", "[]"]]), sample, "image_id")["ready"]
    overlap = json.dumps([segment(1, box(0, 0, 5, 5)), segment(2, box(0, 0, 5, 5))])
    assert not validate_file(write(tmp_path / "bad.csv", [["a", overlap], ["b", "?"]]), sample, "image_id")["ready"]
    texts = write(tmp_path / "texts.csv", [["a", "north"], ["b", "south"]])
    assert validate_file(texts, texts, "image_id")["ready"]
