"""Pairs of pictures without labels: guesses, combination, submission."""
import csv
import json

import numpy as np
import pytest
from PIL import Image

from src.vision import zero_shot_pairs as z

TASK = z.load_task()
CLASSES = list(TASK["classes"])
COLORS = [(200, 40, 40), (40, 200, 40), (40, 40, 200), (200, 200, 40), (200, 40, 200), (40, 200, 200)]


def rows(path):
    with open(path, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


@pytest.fixture
def data(tmp_path):
    """The colour of the second picture tells the class."""
    rng, truth = np.random.default_rng(0), {}
    for n in range(48):
        i = f"{n:012x}"
        truth[i] = CLASSES[n % 6]
        (tmp_path / "img" / i).mkdir(parents=True)
        for name, color in (("pre.jpg", (120, 120, 120)), ("post.jpg", COLORS[n % 6])):
            noise = rng.integers(-20, 20, (32, 32, 3))
            Image.fromarray(np.uint8(np.clip(np.array(color) + noise, 0, 255))).save(tmp_path / "img" / i / name)
    with open(tmp_path / "sample.csv", "w", encoding="utf-8", newline="") as handle:
        csv.writer(handle).writerows([["Id", "Phenomenon"], *[[i, "Earthquake"] for i in reversed(truth)]])
    return tmp_path, truth


class Encoder:
    """Mean colour as the vector; a description points to the colour of its class."""

    calls = 0

    @staticmethod
    def _unit(x):
        x = np.asarray(x, float) - 120
        return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 30)

    def images(self, images):
        self.calls += 1
        return self._unit([np.asarray(i).mean((0, 1)) for i in images])

    def texts(self, texts):
        owner = {p: c for c, v in enumerate(TASK["classes"].values()) for p in v["prompts"]}
        return self._unit([COLORS[owner[t]] for t in texts])


class Client:
    model = "fake"

    def __init__(self, truth, fail=()):
        self.answers, self.asked, self.fail = list(truth), 0, fail

    def complete(self, messages, schema):
        assert sum(p["type"] == "image_url" for p in messages[1]["content"]) == 2
        self.asked += 1
        if self.asked in self.fail:
            return "no idea"
        return json.dumps({"change": "x", "label": self.answers.pop(0), "confidence": 0.8, "second": "Fire"})


def test_from_pictures_to_submission(data, capsys):
    root, truth = data
    encoder = Encoder()
    z.run_text(root / "img", root / "text", TASK, encoder=encoder)
    calls = encoder.calls
    z.run_text(root / "img", root / "text", TASK, encoder=encoder)          # everything is on disk already
    assert encoder.calls == calls
    base = ["combine", "--runs", str(root / "text"), "--sample", str(root / "sample.csv")]
    assert z.main([*base, "--output", str(root / "sub.csv")]) == 0
    found = rows(root / "sub.csv")
    assert [r["Id"] for r in found] == list(reversed(truth))
    assert all(truth[r["Id"]] == r["Phenomenon"] for r in found)
    assert z.main([*base, "--output", str(root / "sub.csv")]) == 2           # never overwritten
    (root / "labels.csv").write_text("Id,Phenomenon\n" + "".join(f"{i},{c}\n" for i, c in truth.items()))
    assert z.main(["score", "--labels", str(root / "labels.csv"), str(root / "text"), str(root / "sub.csv")]) == 0
    assert capsys.readouterr().out.count("macro F1 1.000") == 2


def test_an_unreadable_picture_is_reported_and_still_gets_an_answer(data, capsys):
    root, truth = data
    first = next(iter(truth))
    (root / "img" / first / "post.jpg").write_bytes(b"broken")
    z.run_text(root / "img", root / "text", TASK, encoder=Encoder())
    z.run_combine([root / "text"], root / "sub.csv", TASK, root / "sample.csv")
    out = capsys.readouterr().out
    assert "unreadable" in out and "no guess for 1 ids" in out
    assert len(rows(root / "sub.csv")) == len(truth)


def test_questions_are_not_repeated_and_the_unsure_come_first(data):
    root, truth = data
    ids = list(truth)
    (root / "text").mkdir()
    table = np.full((len(ids), 6), 0.05)
    table[:, 0] = 0.75
    table[5] = 1 / 6
    z.save_run(root / "text", ids, table, CLASSES, {})
    ask = {"unsure_first": root / "text"}
    order = [ids[5], *[i for i in ids if i != ids[5]]]
    client = Client([truth[i] for i in order[:3]], fail=(2,))
    found = z.run_ask(root / "img", root / "ask", TASK, limit=4, client=client, **ask)
    assert set(found) == {order[0], order[2], order[3]}                      # the second one had no usable answer
    with (root / "ask" / "answers.jsonl").open("a") as handle:
        handle.write('{"id": "half')                                         # stopped while writing
    rest = [i for i in order if i not in found]
    client = Client([truth[i] for i in rest])
    found = z.run_ask(root / "img", root / "ask", TASK, client=client, **ask)
    assert client.asked == len(rest) and len(found) == len(ids)
    guesses = z.read_run(root / "ask", CLASSES)
    assert all(CLASSES[guesses[i].argmax()] == truth[i] for i in rest)
    client = Client([])
    z.run_ask(root / "img", root / "ask", TASK, client=client, **ask)
    assert client.asked == 0


def test_unusable_model_stops_early(data):
    root, _ = data
    with pytest.raises(RuntimeError, match="all unusable"):
        z.run_ask(root / "img", root / "ask", TASK, client=Client([], fail=range(1, 99)))


def test_answers_are_usable_after_a_lost_connection(data):
    root, truth = data

    class Lost(Client):
        def complete(self, messages, schema):
            if not self.answers:
                raise ConnectionError("gone")
            return super().complete(messages, schema)
    with pytest.raises(ConnectionError):
        z.run_ask(root / "img", root / "ask", TASK, client=Lost(list(truth.values())[:4]))
    assert len(z.read_run(root / "ask", CLASSES)) == 4


def test_pairs_that_look_alike_correct_wrong_guesses():
    rng = np.random.default_rng(1)
    y = np.repeat(np.arange(6), 60)
    features = np.eye(6)[y] @ rng.normal(size=(6, 40)) * 2 + rng.normal(size=(360, 40))
    noisy = z.softmax(np.eye(6)[y] * 1.2 + rng.normal(size=(360, 6)))
    before, after = (noisy.argmax(1) == y).mean(), (z.refine(noisy, features).argmax(1) == y).mean()
    assert before < 0.7 and after > before + 0.15


def test_known_share_of_a_class():
    p = z.softmax(np.random.default_rng(0).normal(size=(500, 6)))
    for share in (0.05, 0.22, 0.6):
        assert abs((z.match_share(p, 0, share).argmax(1) == 0).mean() - share) < 0.01


def test_page_and_rules(data, capsys):
    root, _ = data
    page = root / "page.html"
    assert z.main(["page", "--images", str(root / "img"), "--output", str(page), "--count", "10"]) == 0
    text = page.read_text(encoding="utf-8")
    assert text.count("<section") == 10 and "Id,Phenomenon" in text and "width:49%" in text
    assert z.main(["text", "--images", str(root / "img"), "--output", str(root / "t")]) == 2
    assert "--pretrained-policy" in capsys.readouterr().err


def test_real_model_class_without_internet(data, monkeypatch):
    torch, tf = pytest.importorskip("torch"), pytest.importorskip("transformers")
    pytest.importorskip("torchvision")
    root, truth = data
    folder = root / "model"
    folder.mkdir()
    words = sorted({w for c in TASK["classes"].values() for p in c["prompts"] for w in p.lower().split()})
    (folder / "vocab.txt").write_text("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *words]))
    tf.BertTokenizer(str(folder / "vocab.txt")).save_pretrained(folder)
    small = {"hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 1, "num_attention_heads": 2}
    torch.manual_seed(0)
    tf.SiglipModel(tf.SiglipConfig(
        text_config={**small, "vocab_size": 200, "max_position_embeddings": 24, "projection_size": 16},
        vision_config={**small, "image_size": 32, "patch_size": 16})).save_pretrained(folder)
    tf.SiglipImageProcessor(size={"height": 32, "width": 32}).save_pretrained(folder)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    assert z.main(["text", "--images", str(root / "img"), "--output", str(root / "t"), "--model", str(folder),
                   "--device", "cpu", "--pretrained-policy", "allowed"]) == 0
    assert np.load(root / "t" / "features.npy").shape == (len(truth), 32)
