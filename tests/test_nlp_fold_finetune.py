"""K-fold text classification: TF-IDF and a language model, blended, up to the submission."""
import csv
import json

import numpy as np
import pytest

from src.nlp import fold_finetune as ff

GOOD = ["bagus", "senang", "puas", "ramah"]
BAD = ["buruk", "kecewa", "rusak", "lambat"]
FILL = ["barang", "ini", "sangat", "toko", "kurir", "saya", "sekali", "harga"]


def sentence(words, rng):
    return " ".join([*rng.choice(FILL, 4), *rng.choice(words, 2), *rng.choice(FILL, 1)])


def rows(path):
    with open(path, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write(path, header, lines, separator=","):
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter=separator)
        writer.writerow(header)
        writer.writerows(lines)
    return str(path)


@pytest.fixture
def data(tmp_path):
    rng = np.random.default_rng(0)
    train = [[sentence(w, rng), y] for w, y in ((GOOD, "positif"), (BAD, "negatif")) for _ in range(30)]
    train += [[train[0][0].upper() + "!!", "positif"], [train[1][0], "negatif"], ["", "positif"], ["teks", ""]]
    test = [[f"00{i}", sentence(GOOD if i % 2 else BAD, rng)] for i in range(8)]
    write(tmp_path / "train.csv", ["text", "label"], train)
    write(tmp_path / "test.csv", ["id", "text"], test)
    write(tmp_path / "sample.csv", ["ID", "Prediksi"], [[t[0], ""] for t in reversed(test)])
    return tmp_path


def train(data, output, *extra):
    return ff.main(["train", "--train", str(data / "train.csv"), "--text-columns", "text", "--target", "label",
                    "--output", str(data / output), "--folds", "3", *extra])


def predict(data, run, *extra, name="sub.csv"):
    return ff.main(["predict", "--run", str(data / run), "--test", str(data / "test.csv"), "--id-column", "id",
                    "--output", str(data / name), *extra])


def test_same_text_shares_a_group():
    texts = [("Bagus sekali!",), ("bagus  SEKALI",), ("bagus",), ("😀",), ("😡",)]
    assert ff.group_texts(texts) == [0, 0, 1, 2, 3]


def test_tfidf_from_training_to_submission(data, capsys):
    assert train(data, "tfidf") == 0
    assert "2 rows without text or label" in capsys.readouterr().out
    folds = rows(data / "tfidf" / "folds.csv")
    assert len(folds) == 62 and folds[0]["fold"] == folds[60]["fold"]
    assert {r["row"] for r in rows(data / "tfidf" / "copies_with_other_labels.csv")} == {"2", "62"}
    suspects = rows(data / "tfidf" / "label_suspects.csv")
    assert any(r["file"] == "62" and "text" in r for r in suspects)
    assert json.loads((data / "tfidf" / "report.json").read_text())["out_of_fold"]["macro_f1"] > 0.9
    assert predict(data, "tfidf", "--sample", str(data / "sample.csv")) == 0
    found = rows(data / "sub.csv")
    assert [r["ID"] for r in found] == [f"00{i}" for i in reversed(range(8))]
    assert [r["Prediksi"] for r in found] == ["positif", "negatif"] * 4
    assert predict(data, "tfidf") == 2                                      # never overwritten


def test_a_stopped_run_continues_only_with_the_same_data(data, capsys):
    assert train(data, "run") == 0
    before = (data / "run" / "report.json").read_text()
    for name in ("oof1.npy", "report.json"):
        (data / "run" / name).unlink()
    assert train(data, "run") == 0
    assert "Fold 1/3 is already trained" in capsys.readouterr().out
    assert (data / "run" / "report.json").read_text() == before
    write(data / "train.csv", ["text", "label"], [[f"{w} {i}", w] for w in "ab" for i in range(9)])
    assert train(data, "run") == 2
    assert train(data, "other", "--same-folds-as", str(data / "run")) == 2


def test_wrong_input_is_explained(data, capsys):
    assert train(data, "x", "--separator", ";") == 2
    assert "--separator" in capsys.readouterr().err
    assert train(data, "x", "--model", "nusabert") == 2
    assert "--pretrained-policy" in capsys.readouterr().err
    assert train(data, "ok") == 0
    write(data / "numbers.csv", ["id", "label"], [[f"00{i}", "0"] for i in range(8)])
    assert predict(data, "ok", "--sample", str(data / "numbers.csv")) == 2
    assert "--label-values" in capsys.readouterr().err
    assert predict(data, "ok", "--sample", str(data / "numbers.csv"), "--label-values", "0", "1") == 0
    assert {r["label"] for r in rows(data / "sub.csv")} == {"0", "1"}
    write(data / "short.csv", ["id", "label"], [["000", ""]])
    assert predict(data, "ok", "--sample", str(data / "short.csv"), name="b.csv") == 2


def test_language_model_and_blend(data, monkeypatch, capsys):
    torch = pytest.importorskip("torch")
    tf = pytest.importorskip("transformers")
    folder = data / "bert"
    folder.mkdir()
    (folder / "vocab.txt").write_text("\n".join(
        ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *FILL, *GOOD, *BAD]), encoding="utf-8")
    tf.BertTokenizer(str(folder / "vocab.txt")).save_pretrained(folder)
    torch.manual_seed(0)
    network = tf.BertModel(tf.BertConfig(vocab_size=21, hidden_size=32, num_hidden_layers=2,
                                         num_attention_heads=2, intermediate_size=64))
    network.config.save_pretrained(folder)
    torch.save(network.state_dict(), folder / "pytorch_model.bin")          # like IndoBERT, no safetensors
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    assert train(data, "tfidf") == 0
    assert train(data, "bert_run", "--model", str(folder), "--same-folds-as", str(data / "tfidf"), "--epochs", "15",
                 "--learning-rate", "2e-3", "--device", "cpu", "--pretrained-policy", "allowed") == 0
    assert "unknown to the model" in capsys.readouterr().out
    assert json.loads((data / "bert_run" / "report.json").read_text())["out_of_fold"]["macro_f1"] > 0.9

    # The saved folds give the scores that were measured during training, without the original model.
    (folder / "pytorch_model.bin").unlink()
    method, config = ff.EncoderFolds(data / "bert_run"), ff.TextConfig("x", max_length=128)
    folds = rows(data / "bert_run" / "folds.csv")
    source = rows(data / "train.csv")
    held = [(source[int(r["file"]) - 1]["text"],) for r in folds if r["fold"] == "0"]
    again = method.probabilities(method.load(data / "bert_run" / "fold0.pt", ["a", "b"], "cpu"), held, config, "cpu")
    assert np.abs(again - np.load(data / "bert_run" / "oof0.npy")).max() < 5e-3

    assert ff.main(["blend", "--runs", str(data / "tfidf"), str(data / "bert_run"),
                    "--output", str(data / "blend")]) == 0
    for run in ("bert_run", "blend"):
        assert predict(data, run, "--device", "cpu", name=f"{run}.csv") == 0
        assert [r["label"] for r in rows(data / f"{run}.csv")] == ["negatif", "positif"] * 4


def test_a_model_with_only_a_bin_file_can_be_fetched(tmp_path):
    from src.pretrained import store
    from tests.test_model_installation_download import CONTENT
    from tests.test_pretrained_store import hub
    content = {n: d for n, d in CONTENT.items() if n != "model.safetensors"} | {"tf_model.h5": b"x"}
    entry = store.fetch("indobenchmark/indobert-base-p1", tmp_path, execute=True, **hub(content=content))
    names = {f["path"] for f in entry["files"]}
    assert "pytorch_model.bin" in names and "tf_model.h5" not in names
    assert store.locate("indobenchmark/indobert-base-p1", tmp_path)[0] == entry["path"]
