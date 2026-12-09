import builtins
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from src.nlp.text_baseline import DISCLAIMER, run_text_baseline
from src.nlp.text_loader import TextDataset
from src.nlp.text_preprocessor import prepare_text_dataset
from src.nlp.text_transformer import (
    LOCAL_PRETRAINED_MODEL_ID,
    SCRATCH_MODEL_ID,
    TextTransformerClassifier,
    TextTransformerConfig,
    TextTransformerRegistry,
    TextTransformerResult,
    TextTransformerSpec,
    TransformerDependencyError,
    WordTokenizer,
    check_transformer_dependencies,
    compare_with_baseline,
    estimate_scratch_parameters,
    estimate_training_memory_mb,
    load_scratch_classifier,
    run_text_transformer,
    run_text_transformers,
    save_text_transformer_artifacts,
    validate_local_model_path,
)

try:
    import torch
except ImportError:
    torch = None

try:
    import transformers
except ImportError:
    transformers = None

HAS_TORCH = torch is not None
HAS_TRANSFORMERS = HAS_TORCH and transformers is not None
HAS_CUDA = HAS_TORCH and torch.cuda.is_available()


VOCAB = {
    "pos": ["bagus", "mantap", "puas", "cepat"],
    "neg": ["buruk", "rusak", "kecewa", "lambat"],
    "net": ["biasa", "standar", "cukup", "lumayan"],
}


def synthetic_frame(rows_per_class=30, seed=0, classes=("pos", "neg", "net")):
    rng = random.Random(seed)
    rows = []
    for label in classes:
        for number in range(rows_per_class):
            rows.append(
                {
                    "id": f"{label}-{number}",
                    "title": f"ulasan {rng.choice(VOCAB[label])}",
                    "text": f"produk ini {rng.choice(VOCAB[label])} sekali kode{number}",
                    "label": label,
                }
            )
    return pd.DataFrame(rows)


def split_frame(frame, valid_every=4):
    mask = np.arange(len(frame)) % valid_every == 0
    return frame.loc[~mask].copy(), frame.loc[mask].copy()


def tiny_config(**overrides):
    values = dict(
        device="cpu",
        epochs=6,
        batch_size=8,
        embedding_dim=32,
        num_heads=2,
        num_layers=1,
        feedforward_dim=64,
        learning_rate=3e-3,
        max_length=16,
        seed=7,
    )
    values.update(overrides)
    return TextTransformerConfig(**values)


class TestConfigAndRegistry(unittest.TestCase):

    def test_defaults_are_local_and_json_safe(self):
        config = TextTransformerConfig()
        self.assertEqual(config.model_id, SCRATCH_MODEL_ID)
        self.assertIsNone(config.model_path)
        self.assertEqual(config.device, "auto")
        self.assertEqual(config.resolved_eval_batch_size, config.batch_size)
        json.dumps(config.to_dict())

    def test_invalid_values(self):
        bad = [
            {"model_id": "bert-base-uncased"},
            {"model_id": LOCAL_PRETRAINED_MODEL_ID},
            {"model_path": "some/dir"},
            {"max_length": 1},
            {"batch_size": 0},
            {"epochs": 0},
            {"epochs": True},
            {"learning_rate": 0},
            {"learning_rate": float("nan")},
            {"weight_decay": -1},
            {"gradient_clip_norm": 0},
            {"device": "tpu"},
            {"device": "cuda:x"},
            {"seed": -1},
            {"class_weight": "auto"},
            {"early_stopping_patience": 0},
            {"early_stopping_metric": "roc_auc"},
            {"early_stopping_fraction": 0.6},
            {"embedding_dim": 30, "num_heads": 4},
            {"dropout": 1.0},
            {"max_memory_fraction": 0},
            {"max_vocab_size": 2},
        ]
        for values in bad:
            with self.subTest(values=values):
                with self.assertRaises((ValueError, TypeError)):
                    TextTransformerConfig(**values)
        with self.assertRaises(TypeError):
            TextTransformerConfig(use_amp="yes")

    def test_valid_devices(self):
        for device in ("auto", "cpu", "cuda", "cuda:0", "CPU"):
            TextTransformerConfig(device=device)

    def test_registry(self):
        registry = TextTransformerRegistry()
        self.assertEqual(registry.list_ids(), [LOCAL_PRETRAINED_MODEL_ID, SCRATCH_MODEL_ID])
        for spec in registry.list_specs():
            self.assertFalse(spec.downloads_weights)
        json.dumps(registry.to_dict())
        with self.assertRaises(ValueError):
            registry.get("unknown")
        with self.assertRaises(ValueError):
            registry.register(registry.get(SCRATCH_MODEL_ID))
        with self.assertRaises(ValueError):
            registry.register(
                TextTransformerSpec("hub_model", "Hub", "hub", ("torch",), downloads_weights=True)
            )
        with self.assertRaises(TypeError):
            registry.register("spec")


class TestLocalModelPath(unittest.TestCase):

    def test_hub_name_rejected(self):
        with self.assertRaises(ValueError) as context:
            validate_local_model_path("indobenchmark/indobert-base-p1")
        self.assertIn("not an existing local directory", str(context.exception))

    def test_directory_requirements(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            path = Path(tmp)
            with self.assertRaises(ValueError):
                validate_local_model_path(path)
            (path / "config.json").write_text("{}", encoding="utf-8")
            with self.assertRaises(ValueError):
                validate_local_model_path(path)
            (path / "model.safetensors").write_bytes(b"")
            self.assertEqual(validate_local_model_path(path), path.resolve())
        for value in ("", None, 3):
            with self.assertRaises(ValueError):
                validate_local_model_path(value)


class TestWordTokenizer(unittest.TestCase):

    def test_fit_encode_and_padding(self):
        tokenizer = WordTokenizer().fit(["Bagus sekali", "bagus", "rusak [URL]"])
        self.assertEqual(tokenizer.vocab_[:3], ["[PAD]", "[UNK]", "[CLS]"])
        self.assertEqual(tokenizer.vocab_[3], "bagus")
        self.assertIn("[URL]", tokenizer.vocab_)
        ids, mask = tokenizer.encode_batch(["bagus", "rusak baru sekali"], max_length=3)
        self.assertEqual(len(ids[0]), len(ids[1]))
        self.assertEqual(ids[0][0], 2)
        self.assertEqual(ids[1][2], 1)
        self.assertEqual(mask[0], [1, 1, 0])
        self.assertEqual(mask[1], [1, 1, 1])
        self.assertAlmostEqual(tokenizer.oov_rate(["bagus baru"]), 0.5)

    def test_limits_and_roundtrip(self):
        tokenizer = WordTokenizer(min_token_frequency=2, max_vocab_size=4)
        tokenizer.fit(["a a b b c c d", "a"])
        self.assertEqual(tokenizer.vocab_, ["[PAD]", "[UNK]", "[CLS]", "a"])
        copy = WordTokenizer.from_dict(json.loads(json.dumps(tokenizer.to_dict())))
        self.assertEqual(copy.encode("a z", 5), tokenizer.encode("a z", 5))
        self.assertEqual(WordTokenizer().tokenize(None), [])
        with self.assertRaises(RuntimeError):
            WordTokenizer().encode("a", 3)


class TestEstimatesAndDependencies(unittest.TestCase):

    def test_memory_estimate_grows(self):
        small = estimate_training_memory_mb(1000, TextTransformerConfig(batch_size=4))
        large = estimate_training_memory_mb(1000, TextTransformerConfig(batch_size=64))
        amp = estimate_training_memory_mb(1000, TextTransformerConfig(batch_size=64, use_amp=True))
        self.assertLess(small, large)
        self.assertLess(amp, large)

    def test_dependency_report(self):
        status = check_transformer_dependencies()
        json.dumps(status)
        self.assertEqual(status["torch"] is not None, HAS_TORCH)

    def test_missing_torch_gives_clear_error(self):
        real_import = builtins.__import__

        def fake_import(name, *args, **kwargs):
            if name == "torch" or name.startswith("torch."):
                raise ImportError("No module named 'torch'")
            return real_import(name, *args, **kwargs)

        train, _ = split_frame(synthetic_frame(rows_per_class=5))
        classifier = TextTransformerClassifier("text", tiny_config())
        with mock.patch.dict(sys.modules, {"torch": None}):
            with mock.patch("builtins.__import__", side_effect=fake_import):
                with self.assertRaises(TransformerDependencyError) as context:
                    classifier.fit(train, "label")
                status = check_transformer_dependencies()
        self.assertIn("not installed", str(context.exception))
        self.assertIn(".venv", str(context.exception))
        self.assertIsNone(status["torch"])

    def test_missing_transformers_gives_clear_error(self):
        from src.nlp import text_transformer as module

        with mock.patch.dict(sys.modules, {"transformers": None}):
            with self.assertRaises(TransformerDependencyError) as context:
                module._import_transformers()
        self.assertIn(SCRATCH_MODEL_ID, str(context.exception))

    def test_input_validation_before_torch(self):
        classifier = TextTransformerClassifier("text", tiny_config())
        frame = synthetic_frame(rows_per_class=3)
        with self.assertRaises(ValueError):
            classifier.fit(frame, "missing")
        with self.assertRaises(ValueError):
            classifier.fit(frame.assign(label="one"), "label")
        with self.assertRaises(ValueError):
            classifier.fit(frame.iloc[0:0], "label")
        with self.assertRaises(ValueError):
            TextTransformerClassifier("label").fit(frame, "label")
        with self.assertRaises(RuntimeError):
            classifier.predict(frame)
        with self.assertRaises(TypeError):
            TextTransformerClassifier("text", config="cfg")


class TestCompareWithBaseline(unittest.TestCase):

    def _report(self, phase, value, rows=10, config=None):
        return {
            "phase": phase,
            "config": config or {},
            "rows": {"valid": rows},
            "target_column": "label",
            "text_columns": ["text"],
            "label_distribution": {"valid": {"a": 5, "b": 5}},
            "validation": {"metrics": {"accuracy": value, "macro_f1": value}},
        }

    def test_comparison(self):
        base = self._report("6.5", 0.8, config={"model": "logistic_regression"})
        trans = self._report("6.6", 0.9, config={"model_id": SCRATCH_MODEL_ID})
        result = compare_with_baseline(base, trans)
        self.assertTrue(result["comparable"])
        self.assertEqual(result["metrics"][0]["better"], "transformer")
        self.assertAlmostEqual(result["metrics"][0]["difference"], 0.1)
        self.assertEqual(result["transformer_model"], SCRATCH_MODEL_ID)
        json.dumps(result)

    def test_mismatch_flagged(self):
        result = compare_with_baseline(self._report("6.5", 0.8), self._report("6.6", 0.7, rows=12))
        self.assertFalse(result["comparable"])
        self.assertEqual(result["metrics"][0]["better"], "baseline")
        with self.assertRaises(ValueError):
            compare_with_baseline({}, self._report("6.6", 0.7))
        with self.assertRaises(ValueError):
            compare_with_baseline(self._report("6.5", 0.8), self._report("6.6", 0.7), metrics="roc")


@unittest.skipUnless(HAS_TORCH, "PyTorch is not installed")
class TestScratchTransformer(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.frame = synthetic_frame()
        cls.train, cls.valid = split_frame(cls.frame)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def test_parameter_estimate_matches_model(self):
        config = tiny_config()
        classifier = TextTransformerClassifier("text", config).fit(self.train, "label")
        actual = sum(p.numel() for p in classifier.model_.parameters())
        self.assertEqual(
            actual,
            estimate_scratch_parameters(config, classifier.tokenizer_.vocab_size, 3),
        )
        self.assertEqual(classifier.resources_["parameters"], actual)
        classifier.release()

    def test_end_to_end_learns_synthetic_keywords(self):
        test = self.valid.drop(columns=["label"])
        result = run_text_transformer(
            config=tiny_config(),
            train=self.train,
            valid=self.valid,
            test=test,
            text_columns=["title", "text"],
            target_column="label",
            id_column="id",
            metrics=["macro_f1", "accuracy"],
        )
        self.assertIsInstance(result, TextTransformerResult)
        report = result.report
        json.dumps(report)
        self.assertEqual(report["phase"], "6.6")
        self.assertEqual(report["primary_metric"]["name"], "macro_f1")
        self.assertGreaterEqual(report["validation"]["metrics"]["accuracy"], 0.9)
        self.assertEqual(report["classes"], ["neg", "net", "pos"])
        self.assertFalse(report["model_source"]["downloads"])
        self.assertFalse(report["model_source"]["pretrained_weights"])
        self.assertEqual(report["leakage_guards"]["valid_used_for"], "evaluation only")
        self.assertEqual(report["leakage_guards"]["tokenizer_vocab_fit_on"], "train")
        self.assertEqual(report["disclaimer"], DISCLAIMER)
        self.assertEqual(report["resources"]["device"], "cpu")
        self.assertEqual(report["training"]["epochs_completed"], 6)
        self.assertEqual(list(result.valid_predictions.columns), ["id", "label", "prediction", "correct"])
        self.assertEqual(list(result.test_predictions.columns), ["id", "prediction"])
        self.assertFalse(report["test"]["labels_used"])
        self.assertTrue(any("Fewer than 200" in w for w in report["warnings"]))
        probabilities = result.classifier.predict_proba(self.valid)
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, rtol=1e-5)

    def test_same_seed_same_predictions(self):
        first = run_text_transformer(
            config=tiny_config(), train=self.train, valid=self.valid,
            text_columns="text", target_column="label",
        )
        second = run_text_transformer(
            config=tiny_config(), train=self.train, valid=self.valid,
            text_columns="text", target_column="label",
        )
        np.testing.assert_allclose(
            first.classifier.predict_proba(self.valid),
            second.classifier.predict_proba(self.valid),
            rtol=1e-5,
            atol=1e-6,
        )
        self.assertEqual(first.report["training"]["history"], second.report["training"]["history"])

    def test_early_stopping_uses_train_holdout(self):
        config = tiny_config(epochs=30, early_stopping_patience=2, early_stopping_fraction=0.2)
        result = run_text_transformer(
            config=config, train=self.train, valid=self.valid,
            text_columns="text", target_column="label",
        )
        training = result.report["training"]
        self.assertEqual(training["holdout_rows"] + training["fit_rows"], len(self.train))
        self.assertGreater(training["holdout_rows"], 0)
        self.assertLess(training["epochs_completed"], 30)
        self.assertTrue(training["stopped_early"])
        self.assertIn("holdout_macro_f1", training["history"][0])
        self.assertEqual(result.report["leakage_guards"]["early_stopping_on"], "holdout from train")

    def test_labels_and_test_target_are_not_used(self):
        result = run_text_transformer(
            config=tiny_config(epochs=2), train=self.train, valid=self.valid,
            test=self.valid, text_columns="text", target_column="label",
        )
        self.assertIn("label", result.report["test"]["dropped_columns"])
        shuffled = self.valid.copy()
        shuffled["label"] = "pos"
        np.testing.assert_array_equal(
            result.classifier.predict(self.valid), result.classifier.predict(shuffled)
        )

    def test_class_weight_and_integer_labels(self):
        train = self.train.copy()
        valid = self.valid.copy()
        mapping = {"pos": 2, "neg": 0, "net": 1}
        train["label"] = train["label"].map(mapping)
        valid["label"] = valid["label"].map(mapping)
        result = run_text_transformer(
            config=tiny_config(class_weight="balanced", epochs=2),
            train=train, valid=valid, text_columns="text", target_column="label",
        )
        self.assertEqual(result.report["classes"], [0, 1, 2])
        self.assertTrue(all(isinstance(v, int) for v in result.valid_predictions["prediction"]))

    def test_with_prepared_data_and_baseline_comparison(self):
        dataset = TextDataset(
            dataframe=self.frame, text_columns=["text"], target_column="label",
            schema_profile={}, source_path="in-memory",
        )
        prepared = prepare_text_dataset(dataset, seed=3)
        transformer = run_text_transformer(prepared=prepared, config=tiny_config(epochs=3))
        baseline = run_text_baseline(prepared=prepared)
        self.assertEqual(transformer.report["preprocessing"]["seed"], 3)
        comparison = compare_with_baseline(baseline.report, transformer.report)
        self.assertTrue(comparison["comparable"], comparison["warnings"])
        self.assertEqual(
            [row["metric"] for row in comparison["metrics"]],
            ["accuracy", "macro_f1", "weighted_f1"],
        )

    def test_run_many_releases_models(self):
        configs = [tiny_config(epochs=1), tiny_config(epochs=2, seed=8)]
        results, comparison = run_text_transformers(
            configs=configs, train=self.train, valid=self.valid,
            text_columns="text", target_column="label",
        )
        self.assertEqual(len(results), 2)
        self.assertTrue(comparison["models_released"])
        for result in results:
            self.assertTrue(result.classifier.released)
            self.assertIsNone(result.classifier.model_)
            with self.assertRaises(RuntimeError):
                result.classifier.predict(self.valid)
        self.assertEqual(sorted(r["index"] for r in comparison["ranking"]), [0, 1])
        with self.assertRaises(ValueError):
            run_text_transformers(configs=[], train=self.train, valid=self.valid,
                                  text_columns="text", target_column="label")

    def test_save_and_load_never_overwrites(self):
        result = run_text_transformer(
            config=tiny_config(epochs=2), train=self.train, valid=self.valid,
            test=self.valid.drop(columns=["label"]), text_columns="text",
            target_column="label", id_column="id",
        )
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            paths = save_text_transformer_artifacts(result, tmp, save_model=True)
            for key in ("report", "valid_predictions", "test_predictions"):
                self.assertTrue(Path(paths[key]).is_file())
            report = json.loads(Path(paths["report"]).read_text(encoding="utf-8"))
            self.assertEqual(report["phase"], "6.6")
            loaded = load_scratch_classifier(Path(tmp) / "model")
            np.testing.assert_allclose(
                loaded.predict_proba(self.valid),
                result.classifier.predict_proba(self.valid),
                rtol=1e-5, atol=1e-6,
            )
            with self.assertRaises(FileExistsError):
                save_text_transformer_artifacts(result, tmp)
        with self.assertRaises(TypeError):
            save_text_transformer_artifacts("result", "out")

    def test_cuda_request_without_cuda(self):
        if HAS_CUDA:
            self.skipTest("CUDA is available on this machine")
        with self.assertRaises(RuntimeError):
            TextTransformerClassifier("text", tiny_config(device="cuda")).fit(self.train, "label")


@unittest.skipUnless(HAS_CUDA, "CUDA is not available")
class TestScratchTransformerCuda(unittest.TestCase):

    def test_small_cuda_run_reports_memory(self):
        train, valid = split_frame(synthetic_frame(rows_per_class=10))
        result = run_text_transformer(
            config=tiny_config(device="cuda", epochs=2, use_amp=True),
            train=train, valid=valid, text_columns="text", target_column="label",
        )
        resources = result.report["resources"]
        self.assertTrue(resources["device"].startswith("cuda"))
        self.assertIsNotNone(resources["free_cuda_memory_mb"])
        self.assertIsNotNone(resources["peak_cuda_memory_mb"])
        result.classifier.release()

    def test_memory_guard(self):
        train, _ = split_frame(synthetic_frame(rows_per_class=10))
        config = tiny_config(device="cuda", batch_size=4096, max_length=4096,
                             embedding_dim=64, num_heads=64, max_memory_fraction=0.01)
        with self.assertRaises(MemoryError):
            TextTransformerClassifier("text", config).fit(train, "label")


@unittest.skipUnless(HAS_TRANSFORMERS, "transformers is not installed")
class TestLocalPretrained(unittest.TestCase):
    """Builds a tiny random BERT in a temp folder; nothing is downloaded."""

    @classmethod
    def setUpClass(cls):
        transformers.logging.set_verbosity_error()

    def _make_local_model(self, folder):
        words = sorted({w for words in VOCAB.values() for w in words} | {"produk", "ini", "sekali", "ulasan"})
        vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + words
        vocab_file = Path(folder) / "vocab.txt"
        vocab_file.write_text("\n".join(vocab) + "\n", encoding="utf-8")
        tokenizer = transformers.BertTokenizer(vocab_file=str(vocab_file))
        config = transformers.BertConfig(
            vocab_size=len(vocab), hidden_size=32, num_hidden_layers=1,
            num_attention_heads=2, intermediate_size=64, max_position_embeddings=64,
        )
        torch.manual_seed(0)
        model = transformers.BertForSequenceClassification(config)
        model_dir = Path(folder) / "tiny-bert"
        model.save_pretrained(str(model_dir))
        tokenizer.save_pretrained(str(model_dir))
        return model_dir

    def test_fine_tune_local_directory(self):
        train, valid = split_frame(synthetic_frame(rows_per_class=12))
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            model_dir = self._make_local_model(tmp)
            config = tiny_config(
                model_id=LOCAL_PRETRAINED_MODEL_ID, model_path=str(model_dir),
                epochs=2, learning_rate=1e-3,
            )
            result = run_text_transformer(
                config=config, train=train, valid=valid,
                text_columns="text", target_column="label",
            )
            source = result.report["model_source"]
            self.assertEqual(source["model_id"], LOCAL_PRETRAINED_MODEL_ID)
            self.assertTrue(source["local_files_only"])
            self.assertFalse(source["trust_remote_code"])
            self.assertFalse(source["downloads"])
            self.assertEqual(source["model_type"], "bert")
            self.assertEqual(len(result.valid_predictions), len(valid))
            json.dumps(result.report)
            out = Path(tmp) / "artifacts"
            paths = save_text_transformer_artifacts(result, out, save_model=True)
            self.assertTrue((Path(paths["model"]["model_dir"]) / "config.json").is_file())
            result.classifier.release()

    def test_hub_name_never_loaded(self):
        train, _ = split_frame(synthetic_frame(rows_per_class=5))
        config = tiny_config(model_id=LOCAL_PRETRAINED_MODEL_ID, model_path="bert-base-uncased")
        with mock.patch.object(transformers.AutoModelForSequenceClassification, "from_pretrained") as loader:
            with self.assertRaises(ValueError):
                TextTransformerClassifier("text", config).fit(train, "label")
            loader.assert_not_called()


if __name__ == "__main__":
    unittest.main()
