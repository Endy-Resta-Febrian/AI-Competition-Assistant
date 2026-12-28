"""Choose features step by step for ``kit.cross_validate(selection=...)``.

A set of features is judged by how well a ridge regression predicts held-out
rows with it. For classes the regression predicts one 0/1 column per class.
That model is fast enough to try hundreds of sets, because only sums of
products of the columns are needed, never the rows again.

This module sees only the rows it is given. The caller gives it the training
rows of one fold, so the score of that fold stays honest.
"""

import re
import time

import numpy as np

METHODS = ("stepwise", "forward", "backward")
OTHER_NAMES = {"both": "stepwise", "bidirectional": "stepwise", "forward_selection": "forward",
               "backward_selection": "backward", "backward_elimination": "backward"}
MAX_ROWS = 50_000           # more rows hardly change the choice
MAX_COLUMNS = 200           # wider tables start from the columns that are best on their own
MAX_LEVELS = 25             # the most frequent values of a category; the others count as one value
RIDGE = 1.0                 # keeps repeated columns solvable
COST = 2.0                  # an extra feature must lower the error by more than COST / rows, as in AIC

_ASKED = re.compile(r"stepwise|step[- ]wise|(?:forward|backward)\s+(?:dan|and|/|&|atau|or|selection|elimination|selek\w+)"
                    r"|(?:seleksi|selection|eliminasi)\s+(?:forward|backward|maju|mundur)"
                    r"|(?:seleksi|pemilihan)\s+(?:fitur|variabel|kolom|feature)|(?:feature|variable)\s+selection", re.IGNORECASE)
_REFUSED = re.compile(r"\b(?:tanpa|jangan|tidak|bukan|hapus|buang|without|no)\b[^,.;]{0,25}$", re.IGNORECASE)


def asked_for(request):
    """The methods that a request names, or [] when it does not ask for feature selection."""
    found = [m for m in _ASKED.finditer(request) if not _REFUSED.search(request[:m.start()])]
    if not found:
        return []
    forward = re.search(r"\b(?:forward|maju)\b", request, re.IGNORECASE)
    backward = re.search(r"\b(?:backward|mundur)\b", request, re.IGNORECASE)
    if forward and backward and not re.search(r"step[- ]?wise", request, re.IGNORECASE):
        return ["forward", "backward"]
    if bool(forward) == bool(backward):
        return ["stepwise"]
    return ["forward" if forward else "backward"]


def methods(value):
    """The list of method names for the ``selection`` argument."""
    if value is None or value is False:
        return []
    names = ["stepwise"] if value is True else [value] if isinstance(value, str) else list(value)
    names = [OTHER_NAMES.get(str(n).lower(), str(n).lower()) for n in names]
    wrong = [n for n in names if n not in METHODS]
    if wrong:
        raise ValueError(f"selection tidak dikenal: {wrong}. Pilihan: {list(METHODS)}")
    return list(dict.fromkeys(names))


def _numbers(frame, categorical):
    """(matrix, {column: positions}); numbers are filled and scaled, categories become 0/1 columns."""
    parts, where, size = [], {}, 0
    for column in frame.columns:
        values = frame[column]
        if column in categorical:
            values = values.astype(object).where(values.notna(), "__kosong__")
            levels = values.value_counts().index[:MAX_LEVELS]
            part = np.column_stack([(values == level).to_numpy(dtype=float) for level in levels])
        else:
            values = values.astype(float).replace([np.inf, -np.inf], np.nan)
            part = values.fillna(values.median()).fillna(0.0).to_numpy()[:, None]
        part = part - part.mean(axis=0)
        spread = part.std(axis=0)
        part = part[:, spread > 1e-12] / spread[spread > 1e-12]
        parts.append(part)
        where[column] = np.arange(size, size + part.shape[1])
        size += part.shape[1]
    return np.hstack(parts), where


class _Search:
    """The error of a set of features, and of every set that is one step away."""

    def __init__(self, matrix, where, answers, blocks):
        self.where, self.rows = where, len(matrix)
        self.parts = []
        for block in np.unique(blocks):
            held = blocks == block
            fitted, middle = matrix[~held], answers[~held].mean(axis=0)
            centre = fitted.mean(axis=0)
            fitted, tested = fitted - centre, matrix[held] - centre
            y, y_tested = answers[~held] - middle, answers[held] - middle
            gram = fitted.T @ fitted
            gram[np.diag_indices_from(gram)] += RIDGE
            self.parts.append((gram, fitted.T @ y, tested.T @ tested, tested.T @ y_tested, (y_tested ** 2).sum()))

    def value(self, error, count):
        """Lower is better: the log of the error, plus a small price for every feature."""
        return np.log(max(error, 1e-300)) + COST * count / self.rows

    def _positions(self, chosen):
        return np.concatenate([self.where[c] for c in chosen]) if chosen else np.array([], dtype=int)

    @staticmethod
    def _error(part, positions, weights):
        _, _, held, held_y, total = part
        return total - 2 * (weights * held_y[positions]).sum() + (weights * (held[np.ix_(positions, positions)] @ weights)).sum()

    def _solve(self, chosen):
        positions = self._positions(chosen)
        solved = []
        for part in self.parts:
            inverse = np.linalg.inv(part[0][np.ix_(positions, positions)])
            solved.append((inverse, inverse @ part[1][positions]))
        return positions, solved

    def error(self, chosen):
        positions, solved = self._solve(chosen)
        return sum(self._error(part, positions, weights) for part, (_, weights) in zip(self.parts, solved))

    def added(self, chosen, candidates):
        """{column: error when it joins the chosen ones}, without solving everything again."""
        positions, solved = self._solve(chosen)
        found = {}
        for column in candidates:
            new, error = self.where[column], 0.0
            for part, (inverse, weights) in zip(self.parts, solved):
                gram, right = part[0], part[1]
                between = gram[np.ix_(positions, new)]
                shift = inverse @ between
                joined = np.linalg.solve(gram[np.ix_(new, new)] - between.T @ shift, right[new] - between.T @ weights)
                error += self._error(part, np.concatenate([positions, new]), np.vstack([weights - shift @ joined, joined]))
            found[column] = error
        return found

    def removed(self, chosen):
        """{column: error when it leaves the chosen ones}."""
        positions, solved = self._solve(chosen)
        found, start = dict.fromkeys(chosen, 0.0), 0
        spans = {}
        for column in chosen:
            spans[column] = np.arange(start, start + len(self.where[column]))
            start += len(spans[column])
        for part, (inverse, weights) in zip(self.parts, solved):
            # Leaving changes the weights by inverse[:, gone] @ step, so the products are made once for all columns.
            held = part[2][np.ix_(positions, positions)]
            slope = inverse @ (held @ weights - part[3][positions])
            curve = inverse @ held @ inverse
            error = self._error(part, positions, weights)
            for column, gone in spans.items():
                block = np.ix_(gone, gone)
                step = np.linalg.solve(inverse[block], weights[gone])
                found[column] += error - 2 * (step * slope[gone]).sum() + (step * (curve[block] @ step)).sum()
        return found


def _best(errors):
    column = min(errors, key=errors.get)
    return column, errors[column]


def select(frame, answers, categorical, blocks, method, seconds=60.0, seed=42):
    """(columns in the order of ``frame``, whether time ran out).

    ``answers`` has one row per row of ``frame`` and one column per output.
    ``blocks`` numbers the held-out part of every row, so that groups and
    periods stay together.
    """
    deadline = time.monotonic() + seconds
    answers = np.asarray(answers, dtype=float).reshape(len(frame), -1)
    blocks = np.asarray(blocks)
    if len(frame) > MAX_ROWS:
        rows = np.sort(np.random.default_rng(seed).choice(len(frame), MAX_ROWS, replace=False))
        frame, answers, blocks = frame.iloc[rows], answers[rows], blocks[rows]
    if len(np.unique(blocks)) < 2:
        raise ValueError("Seleksi fitur butuh lebih banyak baris atau grup.")
    order = list(frame.columns)
    matrix, where = _numbers(frame, set(categorical))
    usable = [c for c in order if len(where[c])]
    if len(usable) < 2:
        return usable or order[:1], False
    search = _Search(matrix, where, answers, blocks)
    alone = search.added([], usable)
    if len(usable) > MAX_COLUMNS:
        usable = sorted(usable, key=alone.get)[:MAX_COLUMNS]
        alone = {c: alone[c] for c in usable}

    if method == "backward":
        chosen = [c for c in order if c in alone]
        value = search.value(search.error(chosen), len(chosen))
    else:
        first, error = _best(alone)
        chosen, value = [first], search.value(error, 1)
    # Every step lowers the value, so no set comes back and the search ends.
    while time.monotonic() < deadline:
        moved = False
        if method != "backward" and len(chosen) < len(usable):
            column, error = _best(search.added(chosen, [c for c in usable if c not in chosen]))
            if search.value(error, len(chosen) + 1) < value:
                chosen, value, moved = [*chosen, column], search.value(error, len(chosen) + 1), True
        if method != "forward" and len(chosen) > 1:
            column, error = _best(search.removed(chosen))
            if search.value(error, len(chosen) - 1) < value - 1e-12:
                chosen, value, moved = [c for c in chosen if c != column], search.value(error, len(chosen) - 1), True
        if not moved:
            return [c for c in order if c in chosen], False
    return [c for c in order if c in chosen], True
