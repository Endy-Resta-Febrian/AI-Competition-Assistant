"""Train the chosen model several times with other random numbers and average the predictions.

One training of a boosted model or a forest is partly luck. The average of a
few trainings has less of it and costs only time. A model that does not use
random numbers gives the same answer every time and is trained once.
"""

import time

import numpy as np
from sklearn.base import clone

from src.code_assistant.improve import Run

NAME = "seed"               # "disetel+seed" is the same recipe, averaged
COUNT = 5                   # more trainings hardly help
TUNING_SHARE = 0.75         # of the time of improve(); the rest is for this


def with_seed(model, seed):
    """A copy of the model with another seed, or None when it has no seed to set."""
    names = [name for name in model.get_params() if name.rpartition("__")[2] in ("random_state", "random_seed")]
    return clone(model).set_params(**dict.fromkeys(names, seed)) if names else None


def average(problem, per_fold, recipe, count, deadline, seed):
    """(averaged recipe, predictions per fold, number of seeds), or None when no part uses random numbers.

    The number is 1 when there was no time for a second seed.

    ``per_fold`` holds the recipe that is measured on every fold and ``recipe`` the one for all rows.
    """
    totals = [sum(weight * run.raw[fold] for weight, run in members) for fold, members in enumerate(per_fold)]
    fixed, done, slowest = set(), 1, sum(run.seconds for members in per_fold for _, run in members)
    while done < count and time.monotonic() + slowest < deadline:
        started, moved = time.monotonic(), []
        for fold, members in enumerate(per_fold):
            made = 0
            for weight, run in members:
                model = None if id(run) in fixed else with_seed(run.model, seed + done)
                raw = run.raw[fold] if model is None else problem.run_fold(run.name, model, fold)
                if model is not None and done == 1 and np.array_equal(raw, run.raw[fold]):
                    fixed.add(id(run))
                made = made + weight * raw
            moved.append(made)
        random = any(id(run) not in fixed and with_seed(run.model, seed) is not None for _, run in recipe)
        if done == 1 and not random:
            return None
        totals = [total + made for total, made in zip(totals, moved)]
        done, slowest = done + 1, time.monotonic() - started
    result = []
    for weight, run in recipe:
        models = [None if id(run) in fixed else with_seed(run.model, seed + k) for k in range(1, done)]
        copies = [Run(run.name, model, run.params) for model in models if model is not None]
        result += [(weight / (len(copies) + 1), member) for member in [run, *copies]]
    return result, [total / done for total in totals], done
