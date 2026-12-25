"""Invented cipher machines with a memory, in the file format of ARKAVIDIA task 3."""
import csv
import random

VOWELS, CONSONANTS = "aeiou", "ptkbdgmnslrwyh"


def make_word(rng):
    return "".join(rng.choice(CONSONANTS) + rng.choice(VOWELS) for _ in range(rng.randint(1, 2))) + rng.choice(
        ["", rng.choice(CONSONANTS)])


def make_machine(rng):
    """Two substitution tables; one letter of the sentence switches between them, one letter is dropped."""
    tables = []
    for _ in range(2):
        table = {c: c for c in VOWELS + CONSONANTS}
        table.update({c: rng.choice("bcdfgjkpqtvxz") for c in rng.sample(CONSONANTS, 5)})
        tables.append(table)
    switch, dropped = rng.choice(CONSONANTS), rng.choice("wyh")

    def run(sentence):
        state, printed = 0, []
        for c in sentence:
            if c == " ":
                printed.append(c)
                continue
            if c != dropped:
                printed.append(tables[state][c])
            if c == switch:
                state = 1 - state
        return "".join(printed)
    return run


def make_sentence(rng, words):
    return " ".join(rng.choice(words) for _ in range(rng.randint(2, 5)))


def write_files(folder, machines=60, new=4, known=3, seed=0):
    """train.csv, test.csv and sample_submission.csv; returns {row_id: cipher of the last word}."""
    rng, truth = random.Random(seed), {}
    train, test = [], []
    for m in range(machines + new):
        run, words = make_machine(rng), [make_word(rng) for _ in range(30)]
        name = f"TR{m:05d}" if m < machines else f"T{m:05d}"
        if m < machines:
            for i in range(13):
                s = make_sentence(rng, words)
                train.append([name, f"{name}_{i}", s, run(s)])
        else:
            for i in range(6):
                s = make_sentence(rng, words)
                test.append([name, f"{name}_s{i}", "support", s, run(s)])
        if m < known or m >= machines:
            for i in range(3 if m < machines else 5):
                s, row = make_sentence(rng, words), f"{name}_{'x' if m < machines else 'q'}{i}"
                test.append([name, row, "query", s, ""])
                truth[row] = run(s).split(" ")[-1]
    for file, header, rows in (
            ("train.csv", ["task_id", "row_id", "input", "output"], train),
            ("test.csv", ["task_id", "row_id", "role", "input", "output"], test),
            ("sample_submission.csv", ["row_id", "pred_1", "pred_2"], [[r, "a", "a"] for r in reversed(truth)])):
        with open(folder / file, "w", encoding="utf-8", newline="") as handle:
            csv.writer(handle).writerows([header, *rows])
    return truth
