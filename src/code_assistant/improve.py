"""Tune the best models of ``kit.cross_validate`` within a time limit, and blend them.

Every trial is measured on the folds of the comparison. Choosing settings and
weights by those same folds makes a score look better than it is, so the score
that is reported comes from a second pass: for every fold the choice is made
on the other folds only.
"""

import itertools
import time
from dataclasses import dataclass, field

import numpy as np
from sklearn.base import clone
from sklearn.model_selection import ParameterSampler

MAX_TRIALS = 45             # over all models; more trials mostly fit the noise of the folds
KEPT_RUNS = 5               # settings per model that stay in memory with their predictions
WEIGHT_STEPS = 4            # weights are multiples of 1/4
CHOSEN_CLASS_METRICS = ("macro_f1", "f1", "weighted_f1", "micro_f1")

SPACES = {
    "logistic_regression": {"C": [0.01, 0.03, 0.1, 0.3, 3.0, 10.0, 30.0]},
    "ridge": {"alpha": [0.01, 0.1, 0.3, 3.0, 10.0, 30.0, 100.0, 300.0]},
    "random_forest": {"n_estimators": [200, 300], "max_depth": [8, 16, None], "min_samples_leaf": [1, 2, 5, 10, 20],
                      "max_features": ["sqrt", 0.3, 0.6]},
    "extra_trees": {"n_estimators": [200, 300], "max_depth": [8, 16, None], "min_samples_leaf": [1, 2, 5, 10],
                    "max_features": [0.3, 0.6, 1.0]},
    "lightgbm": {"n_estimators": [100, 200, 400, 700], "learning_rate": [0.02, 0.04, 0.08], "num_leaves": [7, 15, 31, 63],
                 "max_depth": [-1], "min_child_samples": [5, 10, 20, 50, 100], "subsample": [0.7, 0.85, 1.0],
                 "subsample_freq": [1], "colsample_bytree": [0.5, 0.7, 0.9], "reg_lambda": [0.1, 1.0, 5.0, 20.0]},
    "catboost": {"iterations": [200, 400, 700], "learning_rate": [0.03, 0.06, 0.1], "depth": [4, 6, 8],
                 "l2_leaf_reg": [1, 3, 10]},
}
CLASS_WEIGHTS = {"logistic_regression": ("class_weight", [None, "balanced"]),
                 "random_forest": ("class_weight", [None, "balanced"]),
                 "lightgbm": ("class_weight", [None, "balanced"]),
                 "catboost": ("auto_class_weights", ["None", "Balanced"])}      # CatBoost refuses the value None


@dataclass(eq=False)
class Run:
    """One model with one set of settings: its scores and predictions on every fold."""
    name: str
    model: object
    params: dict = field(default_factory=dict)
    measured: list = field(default_factory=list)
    raw: list = field(default_factory=list)
    seconds: float = 0.0        # the slowest fold


@dataclass
class Improved:
    recipe: list                # [(weight, Run)], chosen on all folds
    measured: list              # metrics per fold, each chosen on the other folds
    trials: int
    seconds: float
    raw: list = field(default_factory=list)     # the predictions behind ``measured``


def model_of(name):
    """"ridge" for "ridge+stepwise", the same model on chosen features."""
    return name.partition("+")[0]


def settings_for(name, metric, count, seed):
    """Up to ``count`` different random settings for a model of the project."""
    name = model_of(name)
    space = dict(SPACES.get(name, {}))
    if not space:
        return []
    if metric in CHOSEN_CLASS_METRICS and name in CLASS_WEIGHTS:
        parameter, values = CLASS_WEIGHTS[name]
        space[parameter] = values
    size = int(np.prod([len(values) for values in space.values()]))
    return list(ParameterSampler(space, min(count, size), random_state=seed))


def clearly_better(new, old, metric, lower_is_better):
    """True when the mean gain over the same folds is larger than its standard error, so more than luck."""
    gains = np.array([n[metric] - o[metric] for n, o in zip(new, old)]) * (-1 if lower_is_better else 1)
    return bool(gains.mean() > gains.std(ddof=1) / np.sqrt(len(gains)))


class _Chooser:
    """Picks settings and weights by the mean score on the given folds."""

    def __init__(self, problem, metric, lower_is_better):
        self.problem, self.metric = problem, metric
        self.sign = -1.0 if lower_is_better else 1.0
        self.cache = {}

    def value(self, measured, folds):
        mean = np.mean([measured[fold][self.metric] for fold in folds])
        return self.sign * mean if np.isfinite(mean) else -np.inf

    def measure(self, recipe, fold):
        if len(recipe) == 1:
            return recipe[0][1].measured[fold]
        key = (fold, *((weight, id(run)) for weight, run in recipe))
        if key not in self.cache:
            self.cache[key] = self.problem.measure(fold, sum(weight * run.raw[fold] for weight, run in recipe))
        return self.cache[key]

    def choose(self, runs, folds):
        """``runs`` maps a model name to its runs, best model first."""
        members = [max(tried, key=lambda run: self.value(run.measured, folds)) for tried in runs.values()]
        recipes = []
        for steps in itertools.product(range(WEIGHT_STEPS + 1), repeat=len(members)):
            if sum(steps) == WEIGHT_STEPS:
                recipes.append([(step / WEIGHT_STEPS, run) for step, run in zip(steps, members) if step])
        recipes.sort(key=len)           # an equal score goes to the simpler recipe
        return max(recipes, key=lambda recipe: self.value({f: self.measure(recipe, f) for f in folds}, folds))


def improve(problem, runs, metric, lower_is_better, seconds, max_trials=MAX_TRIALS, seed=42, say=print):
    """``runs`` maps the names of the models to improve to their first Run."""
    started = time.monotonic()
    deadline = started + seconds
    chooser = _Chooser(problem, metric, lower_is_better)
    folds = range(len(problem.folds))
    kept = {name: [run] for name, run in runs.items()}
    plans = {name: settings_for(name, metric, max_trials, seed) if model_of(name) in problem.tunable else [] for name in runs}
    # One setting per model in turn, so that a short time limit is shared fairly.
    queue = [(name, params) for turn in itertools.zip_longest(*([(n, p) for p in plan] for n, plan in plans.items()))
             for name, params in filter(None, turn)][:max_trials]
    trials = 0
    for name, params in queue:
        if time.monotonic() + runs[name].seconds >= deadline:
            continue
        best = max(kept[name], key=lambda run: chooser.value(run.measured, folds))

        def hopeless(run):
            done = len(run.measured)
            if time.monotonic() + run.seconds >= deadline:
                return True
            return done == 2 and all(chooser.value(run.measured, [f]) < chooser.value(best.measured, [f]) for f in (0, 1))
        try:
            run = problem.run_folds(name, clone(runs[name].model).set_params(**params), params, hopeless)
        except Exception as error:      # one bad setting must not end the search
            say(f"[catatan] Setelan {name} {params} gagal: {type(error).__name__}: {str(error)[:200]}")
            continue
        trials += 1
        if run is not None:
            kept[name].append(run)
            kept[name].sort(key=lambda r: chooser.value(r.measured, folds), reverse=True)
            del kept[name][KEPT_RUNS:]
    others = [chooser.choose(kept, [f for f in folds if f != fold]) for fold in folds]
    measured = [chooser.measure(recipe, fold) for fold, recipe in enumerate(others)]
    raw = [sum(weight * run.raw[fold] for weight, run in recipe) for fold, recipe in enumerate(others)]
    return Improved(chooser.choose(kept, folds), measured, trials, time.monotonic() - started, raw)
