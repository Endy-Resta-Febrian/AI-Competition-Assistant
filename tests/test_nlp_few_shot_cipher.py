import csv
import itertools
import json
import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.nlp import few_shot_cipher as c  # noqa: E402
from tests.cipher_synthetic import write_files  # noqa: E402

TINY = c.CipherConfig(width=32, layers=2, heads=2, epochs=2, batch_size=8, holdout=6)


def rows_of(path):
    with open(path, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_words_and_ciphers_are_paired():
    assert c.split_pair("nipu kelit kelit", "nihu clis  jeliz") == (["nipu", "kelit", "kelit"], ["nihu", "clis", "jeliz"])
    assert c.split_pair("pa h pa", "ta  ta") == (["pa", "h", "pa"], ["ta", "", "ta"])       # a word can vanish
    assert c.split_pair("pa pa", "ta") is None


def test_tokens_mark_what_the_machine_prints():
    tokens, side = c.encode((["ab", "c"], ["x", ""]))
    a = c.FIRST
    assert tokens.tolist() == [c.BOS, a, a + 1, c.SEP, a + 23, c.END, a + 2, c.SEP, c.END]
    assert side.tolist() == [0, 0, 0, 0, 1, 1, 0, 0, 1]


def test_swapped_letters_stay_in_their_group():
    table = c.relabel_table(np.random.default_rng(1))
    assert sorted(table) == list(range(c.VOCABULARY)) and table[:c.FIRST].tolist() == [0, 1, 2, 3]
    for group in (c.VOWELS, c.CONSONANTS, c.OTHERS):
        assert {table[i] for i in c._ids(group)} == set(c._ids(group))


def test_words_that_look_like_missing_values_are_kept(tmp_path):
    (tmp_path / "t.csv").write_text("task_id,row_id,input,output\nA,1,nan null,null nan\nA,2,pa,\nA,3,pa pa,ta\n")
    messages = []
    assert c.read_train(tmp_path / "t.csv", messages.append) == {
        "A": [(["nan", "null"], ["null", "nan"]), (["pa"], [""])]}
    assert "1 rows" in messages[0]
    (tmp_path / "u.csv").write_text("task_id,row_id,input,output\nA,1,PA,ta\n")
    with pytest.raises(ValueError, match="a to z"):
        c.read_train(tmp_path / "u.csv")


def test_known_machines_take_their_examples_from_train(tmp_path):
    write_files(tmp_path)
    train = c.read_train(tmp_path / "train.csv")
    queries = c.read_test(tmp_path / "test.csv", train)
    assert len(queries) == 3 * 3 + 4 * 5
    assert {len(examples) for row, examples, _ in queries if row.startswith("TR")} == {13}
    assert {len(examples) for row, examples, _ in queries if not row.startswith("TR")} == {6}


def test_baseline_uses_seen_words_then_letters():
    examples = [(["pa", "ti"], ["ba", "si"]), (["pa"], ["ba"])]
    assert c.baseline(examples, ["pa"]) == ["ba"]
    assert c.baseline(examples, ["tapu"]) == ["sabu"]


def test_validation_resembles_the_test_file():
    rows = [([f"w{i}", "x"], ["a", f"c{i}"]) for i in range(8)] + [(["q", f"w{i}"], ["a", f"d{i}"]) for i in range(7, 12)]
    cases, truth = c.validation_cases({"A": rows}, ["A"], "new_machine")
    assert truth == ["d7", "d8", "d9", "d10", "d11"] and all(examples == rows[:6] for examples, _ in cases)
    cases, truth = c.validation_cases({"A": rows}, ["A"], "train_machine")
    assert truth == ["d8", "d9", "d10", "d11"]              # w7 is known from an example
    assert all(len(examples) == 12 for examples, _ in cases)


def _sequence_probability(model, examples, words, ciphers):
    """Without cache or padding: the probability that the model writes these ciphers."""
    tokens, side = c._batch([c.join([*examples, c.encode((words, ciphers))])], "cpu")
    logits = model.head(model(tokens, side)[0])[0].double()
    logits[:, :c.END] = -math.inf
    chosen = logits.log_softmax(-1)[:-1].gather(1, tokens[0, 1:, None])[:, 0]
    query = torch.arange(1, tokens.shape[1]) >= tokens.shape[1] - len(c.encode((words, ciphers))[0])
    return chosen[(side[0, 1:] == 1) & query].sum().exp().item()


def test_search_gives_the_probabilities_of_the_plain_model():
    """Cache, left padding, beams and given words must not change what the model says."""
    torch.manual_seed(0)
    model = c.build_model(TINY).eval()
    head, penalty = model.head, torch.full((c.VOCABULARY,), -1e4)
    penalty[[c.END, *c._ids("xy")]] = torch.tensor([1.0, 0.0, 0.0])      # few and short ciphers, so all can be counted
    del model.head
    model.head = lambda hidden: 5 * head(hidden) + penalty
    examples = [c.encode((["pati", "ku"], ["bas", "du"])), c.encode((["ku"], ["gu"]))]
    cases = [(examples, ["pa", "ku"]), (examples[1:], ["ti"])]
    found = c.search(model, cases, 128, "cpu")
    ciphers = ["".join(w) for size in range(7) for w in itertools.product("xy", repeat=size)]
    for cipher in ("x", "y", "xy"):
        assert found[1][cipher] == pytest.approx(
            _sequence_probability(model, examples[1:], ["ti"], [cipher]), rel=1e-3)
        every = sum(_sequence_probability(model, examples, ["pa", "ku"], [first, cipher]) for first in ciphers)
        assert found[0][cipher] == pytest.approx(every, rel=0.05)


def test_train_continue_and_predict(tmp_path, monkeypatch):
    truth = write_files(tmp_path)
    run, train = tmp_path / "run", tmp_path / "train.csv"
    report = c.run_train(train, run, TINY, "cpu", log=lambda _: None)
    assert report["validation"]["new_machine"]["queries"] <= 30 and not (run / "last.pt").exists()
    reference = torch.load(run / "model.pt", weights_only=True)

    # Stopped after the first epoch and started again: the same weights.
    original, calls = c._save, []

    def stop(data, path):
        original(data, path)
        calls.append(path)
        raise KeyboardInterrupt
    monkeypatch.setattr(c, "_save", stop)
    with pytest.raises(KeyboardInterrupt):
        c.run_train(train, tmp_path / "again", TINY, "cpu", log=lambda _: None)
    monkeypatch.setattr(c, "_save", original)
    with pytest.raises(FileNotFoundError, match="finished"):
        c.load_run(tmp_path / "again", "cpu")
    messages = []
    c.run_train(train, tmp_path / "again", TINY, "cpu", log=messages.append)
    assert any("Continuing at step 7/14" in m for m in messages)
    for key, value in torch.load(tmp_path / "again" / "model.pt", weights_only=True).items():
        assert torch.allclose(value, reference[key], atol=1e-5), key
    with pytest.raises(ValueError, match="other settings"):
        c.run_train(train, run, c.CipherConfig(epochs=3), "cpu", log=lambda _: None)

    command = ["predict", "--run", str(run), "--train", str(train), "--test", str(tmp_path / "test.csv"), "--sample",
               str(tmp_path / "sample_submission.csv"), "--output", str(tmp_path / "s.csv"), "--orders", "2",
               "--device", "cpu"]
    assert c.main(command) == 0
    rows = rows_of(tmp_path / "s.csv")
    assert [r["row_id"] for r in rows] == [r["row_id"] for r in rows_of(tmp_path / "sample_submission.csv")]
    assert {r["row_id"] for r in rows} == set(truth) and all(r["pred_1"] and r["pred_2"] for r in rows)
    assert c.main(command) == 2                             # never overwritten
    assert json.loads((run / "report.json").read_text())["weights"] > 0


def test_score_counts_either_guess_and_case():
    assert c.accuracy_at_2(["ab", "cd", "Ef"], [["x", "ab "], ["cd", "y"], ["ef", "z"]]) == pytest.approx(2 / 3)
