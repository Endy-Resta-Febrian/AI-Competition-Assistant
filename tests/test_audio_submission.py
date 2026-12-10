"""Phase 7.6 - audio submission files (no PyTorch needed)."""

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.audio.audio_submission import (
    AudioSubmissionConfig,
    audio_file_ids,
    build_audio_submission,
    read_sample_submission,
    save_audio_submission,
    validate_audio_submission,
)


def predictions():
    return pd.DataFrame({
        "row": ["0", "1", "2"],
        "segments": [1, 2, 1],
        "relative_path": ["test/clip_001.wav", "test\\clip_002.wav", "other/clip_003.flac"],
        "prediction": ["dog", "cat", "dog"],
        "confidence": [0.9, 0.8, 0.7],
    })


class AudioSubmissionConfigTest(unittest.TestCase):
    def test_defaults_and_round_trip(self):
        config = AudioSubmissionConfig()
        self.assertEqual((config.id_column, config.target_column, config.id_source),
                         ("id", "label", "auto"))
        again = AudioSubmissionConfig.from_dict(config.to_dict())
        self.assertEqual(again, config)

    def test_invalid_options(self):
        with self.assertRaises(ValueError):
            AudioSubmissionConfig(id_column="x", target_column="x")
        with self.assertRaises(ValueError):
            AudioSubmissionConfig(id_source="uuid")
        with self.assertRaises(ValueError):
            AudioSubmissionConfig(id_column=" ")
        with self.assertRaises(TypeError):
            AudioSubmissionConfig(label_mapping=["a"])
        with self.assertRaises(ValueError):
            AudioSubmissionConfig(separator=";;")


class AudioFileIdsTest(unittest.TestCase):
    def test_id_sources(self):
        frame = predictions()
        self.assertEqual(audio_file_ids(frame, "filename"),
                         ["clip_001.wav", "clip_002.wav", "clip_003.flac"])
        self.assertEqual(audio_file_ids(frame, "stem"), ["clip_001", "clip_002", "clip_003"])
        self.assertEqual(audio_file_ids(frame, "relative_path"),
                         ["test/clip_001.wav", "test/clip_002.wav", "other/clip_003.flac"])
        self.assertEqual(audio_file_ids(frame, "row"), ["0", "1", "2"])

    def test_missing_path_column(self):
        with self.assertRaises(ValueError):
            audio_file_ids(predictions().drop(columns="relative_path"), "stem")


class BuildAudioSubmissionTest(unittest.TestCase):
    def test_default_uses_filename(self):
        submission, report = build_audio_submission(predictions())
        self.assertEqual(list(submission.columns), ["id", "label"])
        self.assertEqual(list(submission["id"]), ["clip_001.wav", "clip_002.wav", "clip_003.flac"])
        self.assertEqual(list(submission["label"]), ["dog", "cat", "dog"])
        self.assertEqual(report["id_source"], "filename")
        self.assertFalse(report["test_labels_used"])
        self.assertTrue(report["validation"]["valid"])
        self.assertEqual(report["prediction_distribution"], {"dog": 2, "cat": 1})

    def test_sample_picks_matching_id_source_and_order(self):
        sample = pd.DataFrame({"fname": ["clip_003", "clip_001", "clip_002"],
                               "target": ["x", "x", "x"]})
        submission, report = build_audio_submission(predictions(), sample_submission=sample)
        self.assertEqual(report["id_source"], "stem")
        self.assertTrue(report["columns_from_sample"])
        self.assertTrue(report["reordered_to_sample"])
        self.assertEqual(list(submission.columns), ["fname", "target"])
        self.assertEqual(list(submission["fname"]), ["clip_003", "clip_001", "clip_002"])
        self.assertEqual(list(submission["target"]), ["dog", "dog", "cat"])
        self.assertIn("filename", report["id_sources_rejected"])

    def test_sample_column_order_kept(self):
        sample = pd.DataFrame({"label": ["a", "a", "a"],
                               "id": ["clip_001.wav", "clip_002.wav", "clip_003.flac"]})
        submission, report = build_audio_submission(predictions(), sample_submission=sample)
        self.assertEqual(list(submission.columns), ["label", "id"])
        self.assertFalse(report["reordered_to_sample"])

    def test_sample_mismatch_is_rejected(self):
        sample = pd.DataFrame({"id": ["a", "b", "c"], "label": ["", "", ""]})
        with self.assertRaisesRegex(ValueError, "match"):
            build_audio_submission(predictions(), sample_submission=sample)
        short = pd.DataFrame({"id": ["clip_001"], "label": [""]})
        with self.assertRaisesRegex(ValueError, "rows"):
            build_audio_submission(predictions(), sample_submission=short)

    def test_explicit_id_source_must_be_unique(self):
        frame = predictions()
        frame["relative_path"] = ["a/x.wav", "b/x.wav", "c/y.wav"]
        with self.assertRaisesRegex(ValueError, "unique"):
            build_audio_submission(frame, AudioSubmissionConfig(id_source="filename"))
        submission, report = build_audio_submission(
            frame, AudioSubmissionConfig(id_source="relative_path"))
        self.assertEqual(report["id_source"], "relative_path")
        with self.assertRaises(ValueError):
            build_audio_submission(frame)  # auto without sample means filename

    def test_label_mapping_and_allowed_labels(self):
        config = AudioSubmissionConfig(label_mapping={"dog": 1, "cat": 0}, allowed_labels=(0, 1))
        submission, _ = build_audio_submission(predictions(), config)
        self.assertEqual(list(submission["label"]), [1, 0, 1])
        with self.assertRaisesRegex(ValueError, "label_mapping"):
            build_audio_submission(predictions(), AudioSubmissionConfig(label_mapping={"dog": 1}))
        with self.assertRaisesRegex(ValueError, "allowed_labels"):
            build_audio_submission(predictions(), AudioSubmissionConfig(allowed_labels=("dog",)))

    def test_rejects_segment_level_and_missing_predictions(self):
        frame = predictions()
        frame["segment"] = 0
        with self.assertRaisesRegex(ValueError, "file level"):
            build_audio_submission(frame)
        frame = predictions()
        frame.loc[1, "prediction"] = ""
        with self.assertRaisesRegex(ValueError, "missing"):
            build_audio_submission(frame)
        with self.assertRaises(ValueError):
            build_audio_submission(predictions().iloc[0:0])


class ValidateAndSaveTest(unittest.TestCase):
    def test_validate_detects_problems(self):
        config = AudioSubmissionConfig()
        good = pd.DataFrame({"id": ["a", "b"], "label": ["x", "y"]})
        self.assertTrue(validate_audio_submission(good, ["b", "a"], config)["valid"])
        with self.assertRaisesRegex(ValueError, "rows"):
            validate_audio_submission(good, ["a", "b", "c"], config)
        with self.assertRaisesRegex(ValueError, "not unique"):
            validate_audio_submission(pd.DataFrame({"id": ["a", "a"], "label": ["x", "y"]}),
                                      ["a", "b"], config)
        with self.assertRaisesRegex(ValueError, "missing values"):
            validate_audio_submission(pd.DataFrame({"id": ["a", "b"], "label": ["x", None]}),
                                      ["a", "b"], config)
        with self.assertRaisesRegex(ValueError, "do not match"):
            validate_audio_submission(good, ["a", "c"], config)

    def test_save_never_overwrites_and_keeps_text_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sub" / "submission.csv"
            submission = pd.DataFrame({"id": ["007", "010"], "label": ["x", "y"]})
            save_audio_submission(submission, path)
            reread = read_sample_submission(path)
            self.assertEqual(list(reread["id"]), ["007", "010"])
            with self.assertRaises(FileExistsError):
                save_audio_submission(submission, path)
            save_audio_submission(submission, path, overwrite=True)
            with self.assertRaises(ValueError):
                save_audio_submission(submission, Path(tmp) / "submission.txt")
            with self.assertRaises(FileNotFoundError):
                read_sample_submission(Path(tmp) / "missing.csv")


if __name__ == "__main__":
    unittest.main()
