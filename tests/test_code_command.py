"""/code: arguments, the guard, the kit on real small tables, and the write-run-repair loop with a scripted model."""

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd

from src.code_assistant import KIT_FUNCTIONS, columns, guard, history, improve, kit, loop, notebook, prompt, selection
from src.orchestrator import code_commands as cc
from src.router.conversation import ConversationManager
from src.run_log import store

IMPORT = "from src.code_assistant import kit\n"
GOOD = IMPORT + '''
def add_features(df):
    df = df.copy()
    df["ratio"] = df["price"] / df["area"].clip(lower=1)
    return df

train = add_features(kit.load("train"))
test = add_features(kit.load("test"))
result = kit.cross_validate(train, target="label", models=["logistic_regression", "lightgbm"], folds=3)
kit.save_submission(result.fit().predict(test))
'''
BROKEN = GOOD.replace('df["price"] /', 'df["prices"] /')


def answer(code):
    return f"<think>plan</think>Here:\n```python\n{code}```"


def table(rows=240, seed=0, target=True):
    """Text column, missing values, text labels: what the models' own pipelines tripped over."""
    rng = np.random.default_rng(seed)
    area = rng.uniform(20, 200, rows)
    city = rng.choice(["Bandung", "Medan", "Solo"], rows)
    frame = pd.DataFrame({"id": np.arange(rows) + 1000 * seed, "area": area, "price": area * 3 + rng.normal(0, 5, rows),
                          "city": city, "constant": 1})
    frame.loc[::9, "area"] = np.nan
    frame.loc[::11, "city"] = np.nan
    if target:
        frame["label"] = np.where((area > 110) | (city == "Solo"), "naik", "turun")
    return frame


class Folder(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.addCleanup(kit._run.update, dict(kit._run))

    def write(self, **frames):
        paths = {}
        for name, frame in frames.items():
            paths[name] = str(self.root / f"{name}.csv")
            frame.to_csv(paths[name], index=False)
        return paths

    def configure(self, sample=None, **settings):
        kit.configure({"target": None, "id_column": None, **settings}, self.root / "out", sample)

    def quiet(self, function, *args, **kwargs):
        self.printed = io.StringIO()
        with redirect_stdout(self.printed):
            return function(*args, **kwargs)


class ArgumentTests(unittest.TestCase):
    def test_options_then_request(self):
        options, request = cc.parse_code_arguments(
            r'--train "D:\a b\train.csv" --test test.csv --target "harga jual" --rounds 1 --sample-only Coba --folds 3 ya')
        self.assertEqual(options["tables"], {"train": r"D:\a b\train.csv", "test": "test.csv"})
        self.assertEqual((options["target"], options["rounds"], options["timeout"]), ("harga jual", 1, 30))
        self.assertTrue(options["sample_only"])
        self.assertEqual(request, "Coba --folds 3 ya")

    def test_continue(self):
        for text, request, source in (("lanjutkan, tambah rasio", "tambah rasio", None),
                                      ("Lanjutkan yang tadi: pakai mae", "pakai mae", None),
                                      ("--rounds 1 --continue pakai mae", "pakai mae", None),
                                      ('--from "a b" lanjutkan pakai mae', "pakai mae", "a b")):
            with self.subTest(text):
                options, found = cc.parse_code_arguments(text)
                self.assertEqual((options["continue"], options["from"], found), (True, source, request))
        options, request = cc.parse_code_arguments("--train a.csv Lanjutkan tren harga")
        self.assertEqual((options["continue"], request), (False, "Lanjutkan tren harga"))
        for text in ("lanjutkan", "--continue", "lanjutan harga"):
            with self.subTest(text), self.assertRaises(cc.CodeCommandError):
                cc.parse_code_arguments(text)

    def test_bad_input_is_explained(self):
        for text in ("Buat model", "--train a.csv", "--train", "--train a.csv --rounds 99 x", "--train a.csv --zzz 1 x",
                     "--train a.csv --train b.csv x", "--train --test b.csv x"):
            with self.subTest(text), self.assertRaises(cc.CodeCommandError):
                cc.parse_code_arguments(text)


class GuardTests(unittest.TestCase):
    def test_good_scripts_pass(self):
        guard.check(GOOD)
        guard.check(IMPORT + "import numpy as np\nfrom sklearn.ensemble import HistGradientBoostingClassifier\n"
                             "for _ in range(2):\n    print(np.log1p(kit.load('train')['a']).to_numpy())\n")
        for tables in (["train"], ["train", "test"]):
            guard.check(prompt.extract_code(prompt.system_prompt(tables)), tables)

    def test_files_programs_and_tricks_are_refused(self):
        for line in ("import os", "import subprocess", "import joblib", "from pathlib import Path", "open('a.csv')",
                     "import pandas as pd\npd.read_csv('train.csv')", "from pandas import read_csv", "df.to_csv('x.csv')",
                     "import numpy as np\nnp.save('a', 1)", "from sklearn.datasets import fetch_openml",
                     "from sklearn import datasets", "().__class__", "eval('1')", "getattr(kit, 'x')", "kit.pd",
                     "kit._run", "df.query('a > 1')", "import pandas as pd\npd.io.common.os.system('x')",
                     "from src.agent import tools", "import src.code_assistant.kit", "from numpy import *",
                     "model.save_model('m')", "__import__('os')"):
            with self.subTest(line), self.assertRaises(guard.GuardError):
                guard.check(IMPORT + line)

    def test_messages_tell_the_model_what_to_do(self):
        with self.assertRaisesRegex(guard.GuardError, r"Baris 3.*\n?.*kit.load"):
            guard.check(IMPORT + "import pandas as pd\npd.read_csv('x')")
        with self.assertRaisesRegex(guard.GuardError, "SyntaxError"):
            guard.check("print(")
        with self.assertRaisesRegex(guard.GuardError, "modul proyek"):
            guard.check("print(1)")


class PromptTests(unittest.TestCase):
    def test_code_is_taken_from_the_answer(self):
        self.assertEqual(prompt.extract_code(answer("a = 1\n")), "a = 1\n")
        self.assertEqual(prompt.extract_code("```\nx\n```\n```py\nlonger = 2\n```"), "longer = 2\n")
        self.assertEqual(prompt.extract_code("import re"), "import re\n")
        with self.assertRaisesRegex(prompt.AnswerError, "terpotong"):
            prompt.extract_code("```python\na = 1")
        for text in ("Maaf, tidak bisa.", "", None, "<think>belum selesai"):
            with self.subTest(text), self.assertRaises(prompt.AnswerError):
                prompt.extract_code(text)

    def test_every_kit_function_is_explained_and_exists(self):
        for name in KIT_FUNCTIONS:
            self.assertIn(f"kit.{name}(", prompt.system_prompt(["train", "test"]))
            self.assertTrue(callable(getattr(kit, name)))

    def test_without_test_data_the_prompt_never_shows_it(self):
        text = prompt.system_prompt(["train"])
        self.assertNotIn('"test"', text)
        self.assertNotIn("save_submission", text)
        for tables in (["train"], ["train", "test"]):
            self.assertNotRegex(prompt.system_prompt(tables), r"\{(load_rule|predict_rule|both|example_\w+)\}")

    def test_wide_tables_stay_small(self):
        wide = pd.DataFrame({f"column_{i}": ["x" * 500] for i in range(3000)})
        self.assertLess(len(prompt.describe_data({"train": wide})), 8000)


class KitTests(Folder):
    def train(self, frame, **options):
        self.configure(target=options.get("target"), tables={})
        return self.quiet(kit.cross_validate, frame, folds=3, **options)

    def test_text_labels_missing_values_and_submission(self):
        test = table(40, seed=1, target=False)
        sample = pd.DataFrame({"id": test["id"].iloc[::-1], "label": "turun"})
        self.configure(tables=self.write(train=table(), test=test, sample_submission=sample), target="label")
        result = self.quiet(kit.cross_validate, kit.load("train"), "label", folds=3)
        self.assertEqual(set(result.table["model"]), {"logistic_regression", "random_forest", "lightgbm", "catboost"})
        self.assertGreater(result.score, 0.7)
        self.assertIn("'id' tidak dipakai", self.printed.getvalue())
        self.assertIn("'constant' tidak dipakai", self.printed.getvalue())
        predicted = result.fit().predict(kit.load("test"))
        self.quiet(kit.save_submission, predicted)
        written = pd.read_csv(self.root / "out" / "submission.csv")
        self.assertEqual(written["id"].tolist(), sample["id"].tolist())
        self.assertEqual(dict(zip(written["id"], written["label"])), dict(zip(test["id"], predicted)))
        summary = json.loads((self.root / "out" / "validation_summary.json").read_text())
        self.assertEqual(summary["primary"]["name"], "macro_f1")

    def test_multiclass_probabilities(self):
        frame = table()
        frame["label"] = pd.cut(frame["price"], 3, labels=["a", "b", "c"]).astype(str)
        result = self.train(frame, target="label", metric="log_loss")
        self.assertEqual(result.score, result.table["log_loss"].min())
        chances = result.fit().predict_proba(frame)
        self.assertEqual(list(chances.columns), ["a", "b", "c"])
        np.testing.assert_allclose(chances.sum(axis=1), 1)

    def test_regression_own_model_and_groups(self):
        from sklearn.tree import DecisionTreeRegressor
        frame = table().drop(columns="label")
        result = self.train(frame, target="price", models={"tree": DecisionTreeRegressor(max_depth=4)},
                            metric="mae", group_column="city")
        self.assertEqual((result.best_model, result.metric), ("tree", "mae"))
        self.assertNotIn("city", result._problem.features.columns)
        self.assertEqual(len(result.fit().predict(frame)), len(frame))
        everything = self.train(frame, target="price")
        self.assertEqual(everything.score, everything.table["rmse"].min())
        self.assertIn("lightgbm", set(everything.table["model"]))

    def test_integer_and_bool_targets_are_classes(self):
        frame = table()
        for values in ((frame["label"] == "naik").astype(int), frame["label"] == "naik"):
            predicted = self.train(frame.assign(label=values), target="label", models="lightgbm").fit().predict(frame)
            self.assertEqual(set(predicted), set(values))

    def test_improve_blends_and_the_blend_is_what_predicts(self):
        rng = np.random.default_rng(0)
        frame = pd.DataFrame(rng.normal(size=(300, 4)), columns=list("abcd"))
        frame["y"] = 3 * frame["a"] + 2 * frame["c"] + 4 * np.sin(2 * frame["b"]) + rng.normal(0, 1, 300)
        result = self.train(frame, target="y", models=["ridge", "extra_trees"], metric="rmse")
        before = result.score
        # Two models whose errors cancel out, so that the blend is certain to win.
        errors = rng.normal(0, 1, 300)
        for run, sign in zip(result._runs.values(), (1, -1)):
            run.raw = [result._problem.y.iloc[test].to_numpy() + sign * errors[test] for _, test in result._problem.folds]
            run.measured = [result._problem.measure(fold, raw) for fold, raw in enumerate(run.raw)]
        self.assertIs(self.quiet(result.improve, minutes=0.001), result)
        self.assertLess(result.score, before)
        self.assertEqual((result.best_model, result.table["model"].iloc[0]), ("disetel", "disetel"))
        recipe = result._recipes["disetel"]
        self.assertGreater(len(recipe), 1)
        self.assertAlmostEqual(sum(weight for weight, _ in recipe), 1)
        expected = sum(weight * result._problem.pipeline(run.model).fit(result._problem.X, result._problem.y)
                       .predict(frame[list("abcd")]) for weight, run in recipe)
        np.testing.assert_allclose(result.fit().predict(frame), expected)
        self.assertEqual(len(result.fit("ridge").predict(frame)), 300)
        summary = json.loads((self.root / "out" / "validation_summary.json").read_text())
        self.assertAlmostEqual(summary["metrics"]["rmse"], result.score)
        self.assertEqual([part["model"] for part in summary["blend"]], [run.name for _, run in recipe])

    def test_improve_keeps_the_old_model_when_nothing_is_better(self):
        frame = table()
        result = self.train(frame, target="label", models="lightgbm")
        best, score = result.best_model, result.score
        worse = improve.Improved([(1.0, result._runs["lightgbm"])], [{"macro_f1": 0.1}] * 3, 1, 1.0,
                                 [[(1.0, result._runs["lightgbm"])]] * 3)
        with mock.patch.object(kit, "improve", return_value=worse):
            self.quiet(result.improve, seeds=1)
        self.assertEqual((result.best_model, result.score), (best, score))
        self.assertIn("tidak jelas lebih baik", self.printed.getvalue())

    def test_a_gain_from_one_lucky_fold_is_not_enough(self):
        def folds(*scores):
            return [{"rmse": s} for s in scores]
        old = folds(5, 5, 5, 5, 5)
        self.assertFalse(improve.clearly_better(folds(1, 5.5, 5.5, 5.5, 5.5), old, "rmse", True))
        self.assertTrue(improve.clearly_better(folds(4.8, 4.9, 4.7, 5.0, 4.8), old, "rmse", True))
        self.assertFalse(improve.clearly_better(old, old, "rmse", True))

    def test_improve_stays_within_the_time_of_the_script(self):
        result = self.train(table(), target="label", models=["lightgbm", "logistic_regression"])
        for sample, deadline, seconds, trials in ((None, 100, 50, improve.MAX_TRIALS), (500, 1000, 20, 3)):
            kit._run.update(sample=sample, deadline=kit.time.monotonic() + deadline)
            with mock.patch.object(kit, "improve", wraps=improve.improve) as called:
                called.side_effect = lambda *a, **k: improve.Improved(
                    [(1.0, a[1]["lightgbm"])], [{"macro_f1": 0}] * 3, 0, 0, [[(1.0, a[1]["lightgbm"])]] * 3)
                self.quiet(result.improve, minutes=5)
            self.assertAlmostEqual(called.call_args.args[4], seconds * 0.75, delta=1)
            self.assertEqual(called.call_args.args[5], trials)
        for wrong in (0, -1, "5", True):
            with self.subTest(wrong), self.assertRaisesRegex(ValueError, "minutes"):
                result.improve(minutes=wrong)

    def test_improve_without_time_or_settings_still_blends(self):
        from sklearn.tree import DecisionTreeClassifier
        own = {"a": DecisionTreeClassifier(max_depth=2), "b": DecisionTreeClassifier(max_depth=3)}
        result = self.train(table(), target="label", models=own, metric="log_loss")
        found = improve.improve(result._problem, result._runs, "log_loss", True, 60)
        self.assertEqual((found.trials, len(found.measured)), (0, 3))
        result = self.train(table(), target="label", models="lightgbm")
        self.assertEqual(improve.improve(result._problem, result._runs, "macro_f1", False, 0).trials, 0)

    def test_the_reported_score_never_uses_its_own_fold_for_the_choice(self):
        def run(scores):
            return improve.Run("m", None, {}, [{"accuracy": s} for s in scores], [None] * 3)
        problem = SimpleNamespace(folds=[None] * 3, tunable=set())
        chooser = improve._Chooser(problem, "accuracy", False)
        lucky, steady = run([1.0, 0.0, 0.7]), run([0.5, 0.6, 0.5])
        self.assertIs(chooser.choose({"m": [lucky, steady]}, [0, 1, 2])[0][1], lucky)
        self.assertIs(chooser.choose({"m": [lucky, steady]}, [1, 2])[0][1], steady)

    def test_every_setting_is_accepted_by_its_model(self):
        for task, metric in (("classification", "macro_f1"), ("regression", "rmse")):
            for name, model in kit._models(task, None, 2).items():
                for params in improve.settings_for(name, metric, 5, 0):
                    with self.subTest(name, params=params):
                        model.set_params(**params)
        self.assertNotIn("class_weight", improve.settings_for("lightgbm", "log_loss", 1, 0)[0])
        numbers = np.random.default_rng(0).normal(size=(60, 2))
        for name, (parameter, values) in improve.CLASS_WEIGHTS.items():     # CatBoost only checks the value in fit
            for value in values:
                with self.subTest(name, value=value):
                    kit._models("classification", None, 2)[name].set_params(**{parameter: value}).fit(numbers, numbers[:, 0] > 0)

    def test_mistakes_are_explained(self):
        frame = table()
        for options, message in (({"target": "zzz"}, "Kolom yang ada"), ({"target": "label", "metric": "rmse"}, "Pilihan"),
                                 ({"target": "label", "models": ["svm"]}, "catboost"),
                                 ({"target": "label", "ignore": "zzz"}, "tidak ada di data")):
            with self.subTest(options), self.assertRaisesRegex(ValueError, message):
                self.train(frame, **options)
        model = self.train(frame.assign(extra=frame["price"] ** 2), target="label", models="lightgbm").fit()
        with self.assertRaisesRegex(ValueError, "extra.*fitur yang sama"):
            model.predict(frame)

    def test_a_column_that_looks_like_the_answer_is_left_out(self):
        frame = table().assign(future_price=1.5)
        frame["future_price"] += frame["price"]
        self.assertNotIn("future_price", self.train(frame, target="label", models="lightgbm")._problem.features.columns)
        kept = self.train(frame, target="label", models="lightgbm", keep=["future_price"])
        self.assertIn("future_price", kept._problem.features.columns)

    def test_the_answer_never_becomes_a_feature(self):
        """A new log column was the target, and the price itself stayed in as a feature."""
        frame = table().drop(columns="label")
        test = table(40, seed=1, target=False).drop(columns="price")
        self.configure(tables=self.write(train=frame, test=test, sample_submission=test[["id"]].assign(price=0.0)),
                       target="price")
        train = kit.load("train")
        train["log_price"] = np.log1p(train["price"])
        result = self.quiet(kit.cross_validate, train, "log_price", models="lightgbm", folds=3)
        self.assertNotIn("price", result._problem.features.columns)
        self.assertIn("'price' tidak dipakai: ini kolom jawaban", self.printed.getvalue())
        logged = result.fit().predict(kit.load("test"))
        with self.assertRaisesRegex(ValueError, "skala log.*rmsle"):
            self.quiet(kit.save_submission, logged)
        self.quiet(kit.save_submission, np.expm1(logged))
        # Without --target and --test only the equal order gives it away.
        bare = self.train(train, target="log_price", models="lightgbm")
        self.assertNotIn("price", bare._problem.features.columns)
        kept = self.train(train, target="log_price", models="lightgbm", keep=["price"])
        self.assertIn("price", kept._problem.features.columns)

    def test_a_column_that_is_only_in_train_is_left_out(self):
        frame = table().assign(extra=lambda d: d["price"] % 7)
        self.configure(tables=self.write(train=frame, test=table(40, seed=1, target=False)), target="label")
        result = self.quiet(kit.cross_validate, kit.load("train"), "label", models="lightgbm", folds=3)
        self.assertNotIn("extra", result._problem.features.columns)
        self.assertIn("price", result._problem.features.columns)
        self.assertEqual(len(result.fit().predict(kit.load("test"))), 40)

    def test_log_metric_trains_on_the_log_and_answers_in_the_original_scale(self):
        frame = table().drop(columns="label")
        result = self.train(frame, target="price", metric="rmsle")
        self.assertEqual((result.metric, result.score), ("rmsle", result.table["rmsle"].min()))
        predicted = result.fit("lightgbm").predict(frame)
        self.assertLess(abs(predicted.median() / frame["price"].median() - 1), 0.1)
        problem, run = result._problem, result._runs["ridge"]
        rows = problem.folds[0][1]
        expected = np.sqrt(np.mean((np.log1p(frame["price"].iloc[rows]) - np.maximum(run.raw[0], 0)) ** 2))
        self.assertAlmostEqual(run.measured[0]["rmsle"], expected)
        self.quiet(result.improve, minutes=0.05)
        self.assertGreater(result.fit().predict(frame).median(), 50)
        with self.assertRaisesRegex(ValueError, "negatif"):
            self.train(frame.assign(price=-frame["price"]), target="price", metric="rmsle")

    def test_indonesian_id_names_are_not_features(self):
        frame = table().rename(columns={"id": "id_nasabah"})
        self.assertNotIn("id_nasabah", self.train(frame, target="label", models="lightgbm")._problem.features.columns)

    def test_bad_submissions_are_refused(self):
        test = table(10, seed=1, target=False)
        self.configure(tables=self.write(test=test), target="label", id_column="id")
        for predictions, message in (([1] * 9, "Jumlah prediksi"), ([1.0] * 9 + [np.nan], "nilai kosong"),
                                     ([1.0] * 9 + [np.inf], "tak hingga")):
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                self.quiet(kit.save_submission, predictions)
        self.assertFalse((self.root / "out" / "submission.csv").exists())

    def test_sample_keeps_rare_classes(self):
        frame = pd.DataFrame({"x": range(5000), "label": ["rare"] * 12 + ["common"] * 4988})
        self.configure(tables=self.write(train=frame), target="label", sample=500)
        counts = kit.load("train")["label"].value_counts()
        self.assertGreaterEqual(counts["rare"], 10)
        self.assertLess(counts.sum(), 520)


class SelectionTests(Folder):
    """Three useful columns among noise; the text of the request; the kit from the folds to the submission."""

    @staticmethod
    def wide(rows=300, noise=12, seed=0):
        rng = np.random.default_rng(seed)
        frame = pd.DataFrame({f"noise_{i}": rng.normal(size=rows) for i in range(noise)})
        frame["area"], frame["age"] = rng.normal(size=rows), rng.normal(size=rows)
        frame["city"] = rng.choice(["Bandung", "Medan", "Solo"], rows)
        frame.loc[::13, "city"] = np.nan
        frame["price"] = 100 + 9 * frame["area"] - 6 * frame["age"] + 8 * (frame["city"] == "Solo") + rng.normal(size=rows) * 3
        return frame

    def test_requests(self):
        for text, expected in (
                ("Pakai stepwise lalu buat submission", ["stepwise"]), ("stepwise forward dan backward", ["stepwise"]),
                ("pakai stepwise forward", ["forward"]), ("Backward elimination dengan mae", ["backward"]),
                ("bandingkan forward dan backward selection", ["forward", "backward"]),
                ("lakukan seleksi fitur", ["stepwise"]), ("bandingkan forward selection saja", ["forward"]),
                ("tanpa stepwise", []), ("jangan pakai seleksi fitur, metrik mae", []), ("tidak perlu ribet, pakai stepwise", ["stepwise"]),
                ("Buat submission terbaik", []), ("tambah fitur rasio", [])):
            with self.subTest(text):
                self.assertEqual(selection.asked_for(text), expected)
        self.assertEqual(selection.methods(["both", "Backward"]), ["stepwise", "backward"])
        self.assertEqual((selection.methods(None), selection.methods(True)), ([], ["stepwise"]))

    def test_every_method_finds_the_useful_columns(self):
        frame = self.wide()
        answers, blocks = frame.pop("price"), np.arange(len(frame)) % 5
        for method in selection.METHODS:
            with self.subTest(method):
                chosen, late = selection.select(frame, answers, ["city"], blocks, method)
                self.assertLessEqual({"area", "age", "city"}, set(chosen))
                self.assertLess(len(chosen), 9)
                self.assertFalse(late)

    def test_the_short_formulas_equal_solving_again(self):
        frame = self.wide()
        answers = frame.pop("price").to_numpy()[:, None]
        search = selection._Search(*selection._numbers(frame, {"city"}), answers, np.arange(len(frame)) % 5)
        chosen = ["area", "city", "noise_1"]
        self.assertAlmostEqual(search.added(chosen, ["age"])["age"], search.error([*chosen, "age"]), places=6)
        self.assertAlmostEqual(search.added(["area", "age"], ["city"])["city"], search.error(["area", "age", "city"]), places=6)
        for column, error in search.removed(chosen).items():
            self.assertAlmostEqual(error, search.error([c for c in chosen if c != column]), places=6)

    def test_noise_alone_and_no_time_still_give_a_feature(self):
        frame = self.wide().filter(like="noise").assign(constant=1.0)
        chosen, _ = selection.select(frame, np.random.default_rng(5).normal(size=300), [], np.arange(300) % 5, "stepwise")
        self.assertTrue(1 <= len(chosen) < 6)
        chosen, late = selection.select(frame, frame["noise_1"], [], np.arange(300) % 5, "forward", seconds=0)
        self.assertEqual((chosen, late), (["noise_1"], True))

    def test_the_kit_compares_with_all_features_and_predicts_with_the_chosen_ones(self):
        frame = self.wide()
        self.configure(target="price", tables={})
        result = self.quiet(kit.cross_validate, frame, "price", models=["ridge", "lightgbm"], selection="stepwise")
        self.assertEqual(set(result.table["model"]), {"ridge", "ridge+stepwise", "lightgbm", "lightgbm+stepwise"})
        self.assertEqual(result.best_model, "ridge+stepwise")
        self.assertIn("(5/5)", self.printed.getvalue())
        self.assertIn("stepwise dibanding semua fitur (ridge)", self.printed.getvalue())
        chosen = result.selected["stepwise"]
        saved = json.loads((self.root / "out" / "validation_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["selected_features"], {"stepwise": chosen})
        changed = frame.assign(**{c: 1000.0 for c in frame.columns if c.startswith("noise") and c not in chosen})
        model = result.fit()
        np.testing.assert_allclose(model.predict(frame), model.predict(changed))
        other = result.fit("ridge")
        self.assertGreater(np.abs(other.predict(frame) - other.predict(changed)).max(), 1)
        self.quiet(result.improve, minutes=0.05)
        self.assertEqual(len(result.fit().predict(frame)), len(frame))

    def test_a_fold_never_sees_its_own_answers_while_choosing(self):
        frame = self.wide()
        self.configure(target="price", tables={})
        seen = []
        real = selection.select

        def spy(rows, *args, **kwargs):
            seen.append(set(rows.index))
            return real(rows, *args, **kwargs)
        with mock.patch.object(selection, "select", spy):
            result = self.quiet(kit.cross_validate, frame, "price", models=["ridge"], folds=4, selection=["forward", "backward"])
        self.assertEqual(len(seen), 10)
        for fold, (_, tested_on) in enumerate(result._problem.folds):
            self.assertFalse(seen[fold] & set(tested_on))
            self.assertFalse(seen[fold + 5] & set(tested_on))
        self.assertEqual(seen[4], set(range(len(frame))))

    def test_noise_does_not_look_useful(self):
        """Choosing on all rows first would give a score well above chance here."""
        rng = np.random.default_rng(3)
        frame = pd.DataFrame({f"n{i}": rng.normal(size=100) for i in range(150)}).assign(y=rng.normal(size=100))
        self.configure(target="y", tables={})
        result = self.quiet(kit.cross_validate, frame, "y", models=["ridge"], metric="r2", selection="stepwise")
        self.assertLess(result.table.set_index("model").loc["ridge+stepwise", "r2"], 0.1)

    def test_classes_groups_and_time(self):
        frame = self.wide()
        frame["kind"] = pd.cut(frame.pop("price"), [-np.inf, 96, 106, np.inf], labels=["a", "b", "c"]).astype(str)
        frame["store"] = [f"s{i % 9}" for i in range(len(frame))]
        frame["day"] = pd.date_range("2024-01-01", periods=len(frame)).astype(str)
        self.configure(target="kind", tables={})
        for options in ({"group_column": "store"}, {"time_column": "day"}, {}):
            with self.subTest(options):
                result = self.quiet(kit.cross_validate, frame, "kind", models=["logistic_regression"], selection="backward",
                                    **options)
                self.assertLessEqual({"area", "age"}, set(result.selected["backward"]))
                self.assertEqual(result.fit("logistic_regression+backward").predict_proba(frame).shape, (len(frame), 3))

    def test_mistakes(self):
        self.configure(target="price", tables={})
        with self.assertRaisesRegex(ValueError, "Pilihan: .*stepwise"):
            self.quiet(kit.cross_validate, self.wide(), "price", selection="lasso")
        result = self.quiet(kit.cross_validate, self.wide()[["area", "price"]], "price", models=["ridge"], selection="stepwise")
        self.assertEqual(result.table["model"].tolist(), ["ridge"])

    def test_a_script_without_the_requested_selection_is_refused(self):
        with self.assertRaisesRegex(guard.GuardError, 'selection="stepwise"'):
            guard.check(GOOD, None, ["stepwise"])
        with self.assertRaises(guard.GuardError):
            guard.check(GOOD.replace("folds=3", "selection=None"), None, ["stepwise"])
        guard.check(GOOD.replace("folds=3", 'selection="stepwise"'), None, ["stepwise"])
        asked = prompt.first_messages("Pakai stepwise", "data", ["train"])[-1]["content"]
        self.assertIn('selection="stepwise"', asked)
        self.assertNotIn("selection=", prompt.first_messages("Pakai mae", "data", ["train"])[-1]["content"])


class DateTests(unittest.TestCase):
    def test_formats(self):
        expected = [pd.Timestamp(2024, 2, 1), pd.Timestamp(2024, 12, 31)]
        for texts in (["2024-02-01", "2024-12-31"], ["01/02/2024", "31/12/2024"], ["02/01/2024", "12/31/2024"],
                      ["2024-02-01T00:00:00Z", "2024-12-31 00:00:00"], ["1-2-2024", "31-12-2024"]):
            with self.subTest(texts):
                values = pd.Series(texts)
                self.assertTrue(columns.is_date(values))
                self.assertEqual(columns.parse_dates(values, columns.day_first(values)).tolist(), expected)
        months = columns.parse_dates(pd.Series(["2024-01", None, "2024-03"]), True)
        self.assertEqual(months.dt.month.tolist()[::2], [1, 3])
        for other in (["12-34", "1.2"], ["0812/3456", "x"], [20240101, 20240102], ["99/99/2024", "88/88/2024"], [None]):
            with self.subTest(other):
                self.assertFalse(columns.is_date(pd.Series(other)))

    def test_the_order_of_day_and_month_comes_from_the_training_table(self):
        date = columns.DateColumn("d", pd.Series(["01/25/2024", "03/04/2024", "05/06/2024"]))
        self.assertEqual(date.numbers(pd.Series(["02/01/2024", "rusak"]))["d__bulan"].iloc[0], 2)

    def test_the_past_never_sees_the_future(self):
        rng = np.random.default_rng(0)
        days = pd.Series(pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, 40, 500), unit="D"), name="d")
        splits = columns.time_splits(days, 5)
        self.assertEqual(len(splits), 5)
        for fitted_on, tested_on in splits:
            self.assertLess(days[fitted_on].max(), days[tested_on].min())
        with self.assertRaisesRegex(ValueError, "terlalu sedikit waktu"):
            columns.time_splits(pd.Series([1, 1, 2, 2], name="d"), 5)
        with self.assertRaisesRegex(ValueError, "nilai kosong"):
            columns.time_splits(pd.Series([1, None, 2], name="d"), 2)


class TimeAndTextTests(Folder):
    def sales(self, start, rows):
        days = pd.date_range(start, periods=rows)
        noise = np.random.default_rng(rows).normal(0, 1, rows)
        return pd.DataFrame({"id": range(rows), "tanggal": days.strftime("%d/%m/%Y"),
                             "terjual": 20 + 10 * (days.day_of_week >= 5) + noise})

    def reviews(self, rows, seed):
        rng = np.random.default_rng(seed)
        good, bad = ["bagus", "cepat", "puas", "mantap"], ["rusak", "lambat", "kecewa", "buruk"]
        label = rng.integers(0, 2, rows)
        text = [" ".join([*rng.choice(good if y else bad, 2), *rng.choice(["barang", "kirim", "toko", "warna", "saya"], 5)])
                for y in label]
        return pd.DataFrame({"ulasan": text, "label": np.where(label, "positif", "negatif")})

    def test_later_test_dates_switch_to_validation_by_time(self):
        train, test = self.sales("2024-01-01", 300), self.sales("2024-10-27", 30).drop(columns="terjual")
        self.assertIn('use time_column="tanggal"', prompt.describe_data({"train": train, "test": test}, "terjual"))
        self.configure(tables=self.write(train=train, test=test), target="terjual", id_column="id")
        result = self.quiet(kit.cross_validate, kit.load("train"), "terjual", models="extra_trees")
        self.assertIn("menurut waktu 'tanggal'", self.printed.getvalue())
        self.assertIn("tanggal__hari_minggu", result._problem.features.numerical)
        self.assertLess(result.score, 3)
        for fitted_on, tested_on in result._problem.folds:
            self.assertLess(fitted_on.max(), tested_on.min())
        self.assertEqual(len(result.fit().predict(kit.load("test"))), 30)
        for options in ({"time_column": False}, {"group_column": "id"}):
            self.quiet(kit.cross_validate, kit.load("train"), "terjual", models="ridge", folds=3, **options)
            self.assertNotIn("menurut waktu", self.printed.getvalue())
        with self.assertRaisesRegex(ValueError, "salah satu"):
            self.quiet(kit.cross_validate, train, "terjual", group_column="id", time_column="tanggal")
        with self.assertRaisesRegex(ValueError, "Kolom yang ada"):
            self.quiet(kit.cross_validate, train, "terjual", time_column="zzz")

    def test_a_class_that_is_missing_at_the_start(self):
        train = self.sales("2024-01-01", 300)
        train["label"] = np.where((np.arange(300) >= 120) & (np.arange(300) % 2 == 0), "a", "b")
        self.configure(tables={}, target="label")
        result = self.quiet(kit.cross_validate, train.drop(columns="terjual"), "label", models="lightgbm", time_column="tanggal")
        self.assertEqual(len(result._problem.folds), 3)

    def test_text_alone_is_enough_and_is_learned_inside_the_fold(self):
        train, test = self.reviews(300, 0), self.reviews(100, 1)
        self.configure(tables={}, target="label")
        fitted = []
        original = columns.TextFeatures.fit
        with mock.patch.object(columns.TextFeatures, "fit", autospec=True,
                               side_effect=lambda me, texts: (fitted.append(len(texts)), original(me, texts))[1]):
            result = self.quiet(kit.cross_validate, train, "label", folds=3)
        self.assertEqual(fitted, [200, 200, 200])               # once per fold, for all four models
        self.assertEqual(len(result.table), 4)
        self.assertGreater(result.score, 0.95)
        self.assertGreater((result.fit().predict(test) == test["label"]).mean(), 0.95)
        self.assertGreater((result.fit("catboost").predict(test) == test["label"]).mean(), 0.9)

    def test_text_next_to_a_column_with_many_categories(self):
        train = self.reviews(300, 0).assign(kota=[f"kota {i % 90}" for i in range(300)])
        self.configure(tables={}, target="label")
        result = self.quiet(kit.cross_validate, train, "label", folds=2)
        self.assertEqual(len(result.table), 8, self.printed.getvalue())     # four models, with and without target encoding
        self.assertEqual(len(result.fit().predict(train)), 300)

    def test_codes_and_long_category_names_are_not_text(self):
        frame = table()
        frame["kode"] = [f"{i:040x}" for i in range(len(frame))]
        frame["kantor"] = np.resize(["Kantor cabang utama kota Bandung Jawa Barat", "Kantor cabang pembantu kota Medan Utara"], len(frame))
        self.configure(tables={}, target="label")
        features = self.quiet(kit.cross_validate, frame, "label", models="lightgbm", folds=2)._problem.features
        self.assertEqual(features.text, [])
        frame["nama"] = [f"Budi {i} Santoso" for i in range(len(frame))]
        for keep, expected in ([], []), (["nama"], ["nama"]):
            found = self.quiet(kit.cross_validate, frame, "label", models="lightgbm", folds=2, keep=keep)
            self.assertEqual(found._problem.features.text, expected)
        self.assertIn("kantor", features.categorical)
        self.assertNotIn("kode", features.columns)


class LoopTests(Folder):
    def setUp(self):
        super().setUp()
        test = table(30, seed=1, target=False)
        self.paths = self.write(train=table(), test=test, sample_submission=test[["id"]].assign(label="turun"))
        self.original = {p: Path(p).read_bytes() for p in self.paths.values()}
        self.asked = []
        self.no_notebook = mock.patch.object(loop, "write_notebook", return_value=(None, ""))
        self.no_notebook.start()            # it takes seconds; two tests make a real one
        self.addCleanup(self.no_notebook.stop)
        self.assistant = SimpleNamespace(
            config={"llm": {"model": "omnicoder-9b"}}, model_switcher=None,
            conversation=ConversationManager(SimpleNamespace(chat_messages=lambda messages: "")))

    def run_code(self, answers, options=""):
        answers = iter(answers)

        def ask(messages):
            self.asked.append(messages)
            return next(answers)
        arguments = (f'--train "{self.paths["train"]}" --test "{self.paths["test"]}" '
                     f'--sample-submission "{self.paths["sample_submission"]}" --target label {options} Buat submission')
        return self.quiet(cc.run_code, self.assistant, arguments, ask=ask, runs_dir=self.root / "runs")

    def test_error_is_sent_back_and_repaired(self):
        self.no_notebook.stop()
        with mock.patch.object(loop, "SAMPLE_ROWS", 150):
            tuned = GOOD.replace("kit.save_submission(", "result.improve(minutes=0.05)\nkit.save_submission(")
            result = self.run_code([answer(BROKEN), answer(tuned)])
        self.assertTrue(result.ok, self.printed.getvalue())
        self.assertIn("Penyetelan:", result.output)
        self.assertEqual(result.attempts, 2)
        feedback = self.asked[1][-1]["content"]
        self.assertIn("KeyError: 'prices'", feedback)
        self.assertIn('df["prices"]', feedback)
        self.assertEqual(len(pd.read_csv(result.folder / "submission.csv")), 30)
        self.assertTrue((result.folder / "sampel" / "submission.csv").is_file())
        self.assertTrue((result.folder / "percobaan" / "1_error.txt").is_file())
        self.assertEqual(json.loads((result.folder / "run.json").read_text(encoding="utf-8"))["id_column"], "id")
        self.assertIn("240 baris", result.output)               # the last run used every row
        self.assertIn("Terbaik", self.assistant.conversation.history[-1]["content"])
        self.assertEqual(self.original, {p: Path(p).read_bytes() for p in self.original})
        self.assertIn(f"Notebook   : {result.folder / 'notebook.ipynb'}", self.printed.getvalue())
        self.check_notebook(result)

    def check_notebook(self, result):
        """Filled without a second training; Run All works and leaves the files of the run alone."""
        import nbformat
        from nbclient import NotebookClient
        path = result.folder / "notebook.ipynb"
        self.assertNotIn("[catatan] Sebagian", self.printed.getvalue())
        opened = nbformat.read(path, as_version=4)
        nbformat.validate(opened)
        code = [c for c in opened.cells if c.cell_type == "code"]
        self.assertEqual([c.execution_count for c in code], list(range(1, len(code) + 1)))
        script = [c for c in code if "script" in c.metadata.get("tags", [])]
        self.assertEqual(script[-1].outputs[0].text.strip(), result.output)
        text = path.read_text(encoding="utf-8")
        self.assertGreaterEqual(text.count("image/png"), 4)         # target, features, strongest numbers, models
        self.assertFalse((result.folder / "hasil_notebook").exists())
        before = {p.name: p.read_bytes() for p in result.folder.iterdir() if p.is_file()}
        with mock.patch.dict(os.environ, {"PYTHONPATH": str(loop.PROJECT_ROOT)}):
            NotebookClient(opened, timeout=300, kernel_name="python3",
                           resources={"metadata": {"path": str(result.folder)}}).execute()
        self.assertEqual(before, {p.name: p.read_bytes() for p in result.folder.iterdir() if p.is_file()})
        again = pd.read_csv(result.folder / "hasil_notebook" / "submission.csv")
        self.assertEqual(again["id"].tolist(), pd.read_csv(result.folder / "submission.csv")["id"].tolist())

    def test_notebook_problems_do_not_spoil_the_result(self):
        self.no_notebook.stop()
        with mock.patch.object(loop, "NOTEBOOK_SECONDS", 0.01):
            result = self.run_code([answer(GOOD)])
        self.assertTrue(result.ok)
        self.assertTrue((result.folder / "submission.csv").is_file())
        self.assertIn("[catatan]", self.printed.getvalue())

    def test_requested_selection_is_enforced_and_runs(self):
        chosen = GOOD.replace("folds=3", 'folds=3, selection="stepwise"')
        self.run_code([answer(GOOD), answer(chosen)], "--rounds 1 pakai stepwise,")
        self.assertIn('selection="stepwise"', self.asked[1][-1]["content"])
        self.assertIn("Seleksi stepwise:", self.printed.getvalue())
        self.assertTrue(list((self.root / "runs").glob("*/submission.csv")))

    def test_refused_code_never_runs(self):
        with mock.patch.object(loop, "run_script") as started:
            result = self.run_code([answer("import os\nos.remove('x')\n")] * 2, "--rounds 1")
        started.assert_not_called()
        self.assertFalse(result.ok)
        self.assertIn("different, simpler way", self.run_code([answer("print(1)\n")] * 3, "--rounds 2")
                      and self.asked[-1][-1]["content"])

    def continued(self, answers, arguments="lanjutkan, tambah fitur"):
        answers = iter(answers)

        def ask(messages):
            self.asked.append(messages)
            return next(answers)
        return self.quiet(cc.run_code, self.assistant, arguments, ask=ask, runs_dir=self.root / "runs")

    def test_continue_changes_the_last_script_and_compares(self):
        self.assertIsNone(self.continued([]))
        self.assertIn("Belum ada hasil", self.printed.getvalue())
        first = self.run_code([answer(GOOD)])
        self.assertFalse(self.run_code([answer(BROKEN)], "--rounds 0").ok)      # a failed run is skipped
        self.asked.clear()
        changed = GOOD.replace('df["price"] / df', 'df["price"] - 3 * df')
        second = self.continued([answer(BROKEN), answer(changed)])
        self.assertTrue(second.ok, self.printed.getvalue())
        self.assertIn("Dibanding sebelumnya. Skor macro_f1", self.printed.getvalue())
        self.assertNotIn("tidak setara", self.printed.getvalue())
        for messages in self.asked:             # the repair round still knows the earlier script
            self.assertIn('df["price"] / df["area"]', messages[2]["content"])
            self.assertIn("New request: tambah fitur", messages[3]["content"])
            self.assertIn("Terbaik", messages[3]["content"])
        saved = json.loads((second.folder / "run.json").read_text(encoding="utf-8"))
        self.assertEqual((saved["continued_from"], saved["target"], saved["id_column"]), (str(first.folder.resolve()), "label", "id"))
        self.assertTrue((second.folder / "submission.csv").is_file())
        self.assertEqual((first.folder / "script.py").read_text(encoding="utf-8"), GOOD)
        self.assertEqual(history.find(self.root / "runs").folder, second.folder.resolve())
        self.assertEqual(history.find(self.root / "runs", first.folder.name).folder, first.folder.resolve())
        fewer = self.continued([answer(GOOD.replace('kit.load("train"))', 'kit.load("train").head(150))'))],
                               f"--from {first.folder.name} pakai 150 baris")
        self.assertTrue(fewer.ok)
        self.assertIn("tidak setara", self.printed.getvalue())

    def test_the_comparison_says_what_the_scores_mean(self):
        def run(name, *scores, metric="rmse", split="s"):
            folder = self.root / name
            folder.mkdir(exist_ok=True)
            summary = {"metrics": {metric: float(np.mean(scores))}, "primary": {"name": metric}, "split": split,
                       "folds": [{metric: s} for s in scores]}
            (folder / history.SUMMARY).write_text(json.dumps(summary))
            return folder
        old = run("old", 5, 6, 7)
        for new, expected in ((run("a", 4, 5.1, 6), "Lebih baik"), (run("b", 6, 7.1, 8), "tetap pakai hasil sebelumnya"),
                              (run("c", 1, 8, 8.5), "terlalu kecil"), (old, "Sama"), (run("d", 1, 1, 1, split="t"), "tidak setara"),
                              (run("e", 1, 1, metric="mae"), "metriknya berbeda")):
            with self.subTest(expected):
                self.assertIn(expected, history.compare(old, new))
        self.assertIsNone(history.compare(old, self.root))

    def test_without_test_file_the_model_is_told_to_leave_it_out(self):
        """The first real run: only --train, and all four attempts still loaded "test"."""
        only_train = GOOD.replace('test = add_features(kit.load("test"))\n', "").replace(
            "kit.save_submission(result.fit().predict(test))", "print(result.score)")
        answers = iter([answer(GOOD), answer(only_train)])

        def ask(messages):
            self.asked.append(messages)
            return next(answers)
        result = self.quiet(cc.run_code, self.assistant, f'--train "{self.paths["train"]}" --target label Buat submission',
                            ask=ask, runs_dir=self.root / "runs")
        self.assertTrue(result.ok, self.printed.getvalue())
        self.assertIn("Yang ada hanya: train", self.asked[1][-1]["content"])
        self.assertIn("Hapus kit.save_submission", self.asked[1][-1]["content"])
        self.assertIn(f'--test "{Path(self.paths["test"]).resolve()}"', self.printed.getvalue())

    def test_notebook_of_an_older_or_unusual_run(self):
        folder = loop.create_folder("rata-rata", {"tables": {"train": self.paths["train"]}}, self.root / "runs")
        self.assertEqual(self.quiet(notebook.main, [str(folder)]), 2)
        self.assertIn("script.py", self.printed.getvalue())
        (folder / "script.py").write_text(IMPORT + "print(kit.load('train')['price'].mean())\n", encoding="utf-8")
        (folder / "output.txt").write_text("300\n", encoding="utf-8")
        self.assertEqual(self.quiet(notebook.main, [str(folder)]), 0)
        text = (folder / "notebook.ipynb").read_text(encoding="utf-8")
        self.assertNotIn("TARGET =", text)
        self.assertNotIn("[catatan]", self.printed.getvalue())
        self.assertIn("240 baris", text)

    def test_the_script_is_split_before_the_training(self):
        before, training = notebook.split_script(GOOD.replace("result = kit", "# latih\nresult = kit"))
        self.assertTrue(before.startswith("from src.code_assistant import kit") and before.endswith('kit.load("test"))'))
        self.assertTrue(training.startswith("# latih\nresult = kit.cross_validate"))
        for whole in (GOOD.replace("train = add", "print(1)\ntrain = add"), IMPORT + "print(1)\n",
                      IMPORT + "def main():\n    kit.cross_validate(kit.load('train'), 'label')\nmain()\n"):
            self.assertEqual(notebook.split_script(whole), (None, whole))
        self.assertEqual(notebook._target({"target": None}, IMPORT + "kit.cross_validate(t, 'label')"), "label")

    def test_answer_without_code_is_asked_again(self):
        result = self.run_code(["Maaf", answer(IMPORT + "print(kit.load('train')['price'].mean())\n")])
        self.assertTrue(result.ok)
        self.assertEqual([m["role"] for m in self.asked[1]], ["system", "user"])

    def test_slow_and_silent_scripts_fail(self):
        folder = loop.create_folder("lambat", {"tables": {}}, self.root)
        (folder / "script.py").write_text("import time\nprint('mulai', flush=True)\ntime.sleep(60)\n")
        slow = loop.run_script(folder, timeout=8)
        self.assertEqual((slow.ok, slow.output), (False, "mulai"))
        self.assertIn("TimeoutError", slow.error)
        (folder / "script.py").write_text("x = 1\n")
        self.assertIn("print()", loop.run_script(folder).error)

    def test_secrets_of_the_computer_stay_out(self):
        folder = loop.create_folder("rahasia", {"tables": {}}, self.root)
        (folder / "script.py").write_text("import os\nprint('ada' if 'HF_TOKEN' in os.environ else 'tidak ada')\n")
        with mock.patch.dict(os.environ, {"HF_TOKEN": "hf_x"}):
            self.assertEqual(loop.run_script(folder).output, "tidak ada")

    def test_score_and_failure_reach_the_run_log(self):
        with mock.patch.dict(os.environ, {"AICA_RUN_LOG": str(self.root / "log")}):
            self.run_code([answer(GOOD)])
            self.run_code([answer(BROKEN)], "--rounds 0")
            self.run_code([answer(GOOD)], "--sample-only")
            done, failed = store.load()
        self.assertEqual((done["status"], done["score"]["metric"]), (store.DONE, "macro_f1"))
        self.assertEqual(done["submission"]["rows"], 30)
        self.assertEqual(failed["status"], store.FAILED)
        self.assertIn("setelah 1 percobaan: KeyError", failed["error"])

    def test_model_failure_keeps_the_assistant_alive(self):
        def offline(messages):
            raise ConnectionError("LM Studio mati")
        arguments = f'--train "{self.paths["train"]}" x'
        self.assertIsNone(self.quiet(cc.run_code, self.assistant, arguments, ask=offline, runs_dir=self.root / "runs"))
        self.assertIn("LM Studio mati", self.printed.getvalue())


class CommandTests(unittest.TestCase):
    def test_help_and_missing_file(self):
        for arguments, expected in (("", "/code --train"), ("--train tidak_ada.csv x", "File tidak ditemukan")):
            printed = io.StringIO()
            with redirect_stdout(printed):
                self.assertIsNone(cc.run_code(SimpleNamespace(), arguments))
            self.assertIn(expected, printed.getvalue())

    def test_chat_page_lists_the_command(self):
        from src.ui import chat
        self.assertIn("menulis skrip", chat.terminal_commands(str(Path(__file__).parents[1]))["/code"])


if __name__ == "__main__":
    unittest.main()
