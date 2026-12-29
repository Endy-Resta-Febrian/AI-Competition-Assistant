"""K-fold scores: shared folds, and their use in the four end-to-end pipelines."""

import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.audio.audio_neural import AudioNeuralConfig
from src.audio.audio_pipeline import AudioPipelineConfig, run_audio_pipeline
from src.media_common.cross_validation import assign_folds, check_folds, cross_validate, fold_cautions
from src.multimodal.multimodal_pipeline import run_multimodal_pipeline
from src.nlp import text_pipeline
from src.video import VideoPipelineConfig, VideoTemporalConfig, run_video_pipeline
from tests import test_audio_pipeline, test_multimodal_pipeline, test_nlp_text_pipeline
from tests.test_multimodal_fusion import write_feature_folder
from tests.test_video_pipeline import write_features_folder

NEURAL = "on" if importlib.util.find_spec("torch") else "off"


def accuracy(true, predicted):
    return {"accuracy": float(np.mean([a == b for a, b in zip(true, predicted)]))}


class FoldTest(unittest.TestCase):
    def test_linked_rows_stay_together_and_every_row_is_held_out_once(self):
        labels = ["a", "b"] * 30
        person = [i // 4 for i in range(60)]
        content = [""] * 60
        content[0] = content[59] = "same"       # one file under two persons joins both persons
        numbers, notes = assign_folds(labels, [person, content], 5)
        self.assertEqual(notes, [])
        self.assertEqual(set(numbers), set(range(5)))
        for one in set(person):
            self.assertEqual(len({numbers[i] for i in range(60) if person[i] == one}), 1)
        self.assertEqual(numbers[0], numbers[59])
        self.assertTrue((assign_folds(labels, [person, content], 5)[0] == numbers).all())

    def test_impossible_and_rare(self):
        with self.assertRaisesRegex(ValueError, "independent"):
            assign_folds(["a", "b"] * 10, [["x"] * 10 + ["y"] * 10], 3)
        self.assertIn("rare", assign_folds(["a"] * 10 + ["b"] * 10 + ["rare"], [], 5)[1][0])
        self.assertEqual(check_folds(0), 0)
        for wrong in (1, -1, 2.5, True, "5"):
            with self.assertRaises(ValueError):
                check_folds(wrong)

    def test_scores_and_unfinished_models(self):
        labels = pd.Series(["a", "b"] * 20)
        seen = []

        def run_fold(held):
            seen.append(held)
            truth = pd.DataFrame({"label": labels[held]})
            found = {"right": truth.assign(prediction=truth["label"]), "always_a": truth.assign(prediction="a")}
            if len(seen) > 1:
                found["broken"] = truth.assign(prediction="a")
            return found

        result = cross_validate(labels, [], 4, 0, run_fold, accuracy)
        self.assertTrue((np.sum(seen, axis=0) == 1).all())
        self.assertEqual(set(result["scores"]), {"right", "always_a"})
        self.assertIn("broken", result["warnings"][0])
        self.assertEqual(result["scores"]["right"]["metrics"], {"accuracy": 1.0})
        self.assertEqual(result["scores"]["always_a"]["mean"], {"accuracy": 0.5})
        self.assertEqual(len(result["predictions"]["right"]), 40)
        self.assertEqual(fold_cautions(result, [{"name": "right"}, {"name": "always_a"}], "accuracy"), [])
        self.assertTrue(fold_cautions(result, [{"name": "right"}, {"name": "right"}], "accuracy"))


class PipelineFoldTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.base = Path(folder.name)

    def check(self, report, names):
        """The fold score decides the choice."""
        self.assertEqual(set(report["cross_validation"]["scores"]), names)
        chosen = report["selection"]["ranking"][0]
        score = report["cross_validation"]["scores"][chosen["name"]]
        self.assertEqual(chosen["metrics"], score["metrics"])
        self.assertEqual(len(score["by_fold"]), 3)
        self.assertEqual(report["selection"]["selection_split"], "out_of_fold")
        json.dumps(report)

    def test_video(self):
        source = write_features_folder(self.base / "features", test_labels=True)
        result = run_video_pipeline(source, self.base / "out", VideoPipelineConfig(
            folds=3, baseline_models=("logistic_regression",), temporal=NEURAL,
            temporal_config=VideoTemporalConfig(epochs=2, device="cpu")))
        names = {"majority", "logistic_regression"} | ({"temporal_gru"} if NEURAL == "on" else set())
        self.check(result.report, names)
        self.assertEqual(sorted(result.valid_predictions["row"].astype(int)), list(range(28)))
        self.assertEqual(len(result.submission), 5)
        self.assertIn("per fold", (self.base / "out" / "summary.txt").read_text(encoding="utf-8"))

    def test_audio(self):
        test_audio_pipeline.make_dataset(self.base / "data")
        result = run_audio_pipeline(self.base / "data", self.base / "out", AudioPipelineConfig(
            folds=3, baseline_models=("logistic_regression",), neural=NEURAL,
            neural_config=AudioNeuralConfig(device="cpu", epochs=2, batch_size=8, channels=(8,)),
            preprocess_config=test_audio_pipeline.PREPROCESS, feature_config=test_audio_pipeline.FEATURES))
        names = {"majority", "logistic_regression"} | ({"small_cnn"} if NEURAL == "on" else set())
        self.check(result.report, names)
        self.assertEqual((len(result.valid_predictions), result.valid_predictions["row"].nunique()), (33, 33))
        self.assertEqual(len(result.submission), 3)

    def test_multimodal(self):
        source = write_feature_folder(self.base / "features")
        table = pd.read_csv(source / "features.csv", dtype=str)
        labelled = table[table["split"] != "test"]
        result = run_multimodal_pipeline(source, self.base / "out", test_multimodal_pipeline.fast(
            folds=3, neural=NEURAL, epochs=2, neural_fusions=("concat",), device="cpu"))
        names = {"majority", "early:logistic_regression", "late_mean", "late_weighted", "late_stacking"}
        self.check(result.report, names | ({"neural:concat"} if NEURAL == "on" else set()))
        self.assertEqual(sorted(result.valid_predictions["sample_id"]), sorted(labelled["sample_id"]))

    def test_text(self):
        train, test = test_nlp_text_pipeline._write_data(self.base)
        with contextlib.redirect_stdout(io.StringIO()) as shown:
            code = text_pipeline.main(["--train", str(train), "--test", str(test), "--target", "label",
                                       "--text-columns", "text",
                                       "--id-column", "id", "--folds", "3", "--output-dir", str(self.base / "out"),
                                       "--submission-target-column", "label"])
        self.assertEqual(code, 0, shown.getvalue())
        self.assertIn("per fold", shown.getvalue())
        run = next((self.base / "out").iterdir())
        report = json.loads((run / "pipeline_report.json").read_text(encoding="utf-8"))
        self.assertEqual(report["recommendation"]["selection_split"], "out_of_fold")
        self.assertIn("majority_class_reference", report["cross_validation"]["scores"])
        frames = {path.stem: pd.read_csv(path) for path in (run / "fold_predictions").iterdir()}
        self.assertEqual({len(frame) for frame in frames.values()}, {80})
        self.assertTrue((run / "submission.csv").is_file())

    def test_without_folds_the_summary_says_the_score_is_from_one_split(self):
        source = write_features_folder(self.base / "features")
        result = run_video_pipeline(source, self.base / "out", VideoPipelineConfig(
            baseline_models=("logistic_regression",), temporal="off"))
        self.assertIsNone(result.report["cross_validation"])
        self.assertIn("--folds 5", (self.base / "out" / "summary.txt").read_text(encoding="utf-8"))
