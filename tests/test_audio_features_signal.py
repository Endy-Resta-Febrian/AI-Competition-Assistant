"""Phase 7.3 - signal-level tests for src/audio/audio_features.py.

All inputs are synthetic (sine waves, white noise, ramps) so every
expected value can be derived by hand. librosa/torchaudio comparisons run
only when those optional packages are installed.
"""

import importlib
import json
import unittest

import numpy as np

from src.audio.audio_features import (
    AudioFeatureConfig,
    AudioFeatureError,
    AudioFeatureExtractor,
    compute_deltas,
    frame_signal,
    hz_to_mel,
    log_mel_spectrogram,
    mel_filterbank,
    mel_to_hz,
    mfcc,
    power_to_db,
    rms_energy,
    spectral_centroid,
    spectral_rolloff,
    stft_power,
    zero_crossing_rate,
)

SR = 16000


def _optional_module(name, *attributes):
    """Import an optional comparison package; None if absent or broken."""
    try:
        module = importlib.import_module(name)
        for dotted in attributes:
            target = module
            for part in dotted.split("."):
                target = getattr(target, part)
    except Exception:  # any failure means "not usable here"
        return None
    return module


LIBROSA = _optional_module("librosa", "filters.mel", "feature.mfcc",
                           "feature.delta")
TORCHAUDIO_F = _optional_module("torchaudio.functional", "melscale_fbanks")


def sine(frequency=1000.0, duration=0.5, sample_rate=SR, amplitude=0.5):
    t = np.arange(int(round(duration * sample_rate))) / sample_rate
    return amplitude * np.sin(2 * np.pi * frequency * t)


def noise(duration=0.5, sample_rate=SR, seed=0, scale=0.1):
    rng = np.random.default_rng(seed)
    return scale * rng.standard_normal(int(round(duration * sample_rate)))


class MelScaleTest(unittest.TestCase):
    def test_reference_points(self):
        self.assertAlmostEqual(float(hz_to_mel(1000.0, "htk")), 1000.0, delta=0.1)
        self.assertAlmostEqual(float(hz_to_mel(1000.0, "slaney")), 15.0, places=9)
        self.assertAlmostEqual(float(hz_to_mel(0.0, "slaney")), 0.0)

    def test_roundtrip_and_monotonic(self):
        freqs = np.linspace(0.0, 8000.0, 101)
        for scale in ("slaney", "htk"):
            mels = hz_to_mel(freqs, scale)
            self.assertTrue(np.all(np.diff(mels) > 0))
            np.testing.assert_allclose(mel_to_hz(mels, scale), freqs, atol=1e-6)
        with self.assertRaises(ValueError):
            hz_to_mel(100.0, "bark")

    def test_filterbank_shape_and_properties(self):
        bank = mel_filterbank(SR, 512, n_mels=40)
        self.assertEqual(bank.shape, (40, 257))
        self.assertTrue(np.all(bank >= 0))
        self.assertTrue(np.all(bank.max(axis=1) > 0))
        peaks = bank.argmax(axis=1)
        self.assertTrue(np.all(np.diff(peaks) >= 0))
        raw = mel_filterbank(SR, 512, n_mels=40, norm="none")
        self.assertLessEqual(float(raw.max()), 1.0 + 1e-12)
        limited = mel_filterbank(SR, 512, n_mels=20, fmin=300.0, fmax=4000.0)
        freqs = np.linspace(0, SR / 2, 257)
        used = freqs[limited.sum(axis=0) > 0]
        self.assertGreaterEqual(used.min(), 300.0)
        self.assertLessEqual(used.max(), 4000.0)

    def test_filterbank_validation(self):
        with self.assertRaises(ValueError):
            mel_filterbank(SR, 512, fmin=5000.0, fmax=4000.0)
        with self.assertRaises(ValueError):
            mel_filterbank(SR, 512, fmax=SR)
        with self.assertRaises(ValueError):
            mel_filterbank(SR, 512, norm="l2")


class SpectrumTest(unittest.TestCase):
    def test_frame_counts(self):
        y = np.arange(1000, dtype=float)
        frames = frame_signal(y, 256, 100, center=True)
        self.assertEqual(frames.shape, (1 + 1000 // 100, 256))
        np.testing.assert_array_equal(frames[1, 128:130], [100.0, 101.0])
        frames = frame_signal(y, 256, 100, center=False)
        self.assertEqual(frames.shape, (1 + (1000 - 256) // 100, 256))
        short = frame_signal(np.ones(10), 64, 32, center=False)
        self.assertEqual(short.shape, (1, 64))

    def test_sine_peak_bin(self):
        for frequency in (500.0, 1000.0, 3000.0):
            power = stft_power(sine(frequency), n_fft=512, hop_length=160)
            self.assertEqual(power.shape, (257, 1 + 8000 // 160))
            middle = power[:, power.shape[1] // 2]
            expected_bin = int(round(frequency * 512 / SR))
            self.assertEqual(int(middle.argmax()), expected_bin)

    def test_power_and_magnitude_consistent(self):
        y = noise()
        magnitude = stft_power(y, power=1.0)
        power = stft_power(y, power=2.0)
        np.testing.assert_allclose(power, magnitude ** 2, rtol=1e-12)

    def test_power_to_db(self):
        values = np.array([1.0, 0.1, 1e-12, 0.0])
        db = power_to_db(values, top_db=None)
        np.testing.assert_allclose(db, [0.0, -10.0, -100.0, -100.0])
        clipped = power_to_db(values, top_db=50.0)
        self.assertAlmostEqual(float(clipped.min()), -50.0)
        np.testing.assert_allclose(power_to_db(np.array([4.0]), ref=4.0,
                                               top_db=None), [0.0])
        with self.assertRaises(ValueError):
            power_to_db(values, amin=0.0)

    def test_log_mel_shape(self):
        log_mel = log_mel_spectrogram(sine(), SR, n_fft=512, hop_length=256,
                                      n_mels=32)
        self.assertEqual(log_mel.shape, (32, 1 + 8000 // 256))
        self.assertLessEqual(float(log_mel.max() - log_mel.min()), 80.0 + 1e-9)


class MfccAndDeltaTest(unittest.TestCase):
    def test_constant_log_mel_only_c0(self):
        log_mel = np.full((40, 7), 3.0)
        coeffs = mfcc(log_mel, n_mfcc=13)
        self.assertEqual(coeffs.shape, (13, 7))
        np.testing.assert_allclose(coeffs[0], 3.0 * np.sqrt(40.0))
        np.testing.assert_allclose(coeffs[1:], 0.0, atol=1e-10)

    def test_dct_is_orthonormal(self):
        rng = np.random.default_rng(1)
        log_mel = rng.standard_normal((20, 5))
        coeffs = mfcc(log_mel, n_mfcc=20)
        np.testing.assert_allclose(np.sum(coeffs ** 2, axis=0),
                                   np.sum(log_mel ** 2, axis=0))
        with self.assertRaises(ValueError):
            mfcc(log_mel, n_mfcc=21)

    def test_lifter_scales_coefficients(self):
        rng = np.random.default_rng(2)
        log_mel = rng.standard_normal((20, 4))
        plain = mfcc(log_mel, n_mfcc=12)
        liftered = mfcc(log_mel, n_mfcc=12, lifter=22)
        k = np.arange(12)
        weights = 1 + 11 * np.sin(np.pi * (k + 1) / 22)
        np.testing.assert_allclose(liftered, plain * weights[:, None])

    def test_deltas(self):
        ramp = np.tile(np.arange(20, dtype=float) * 0.5, (3, 1))
        np.testing.assert_allclose(compute_deltas(ramp, width=9), 0.5)
        np.testing.assert_allclose(compute_deltas(ramp, order=2), 0.0, atol=1e-12)
        quad = np.arange(20, dtype=float) ** 2
        np.testing.assert_allclose(compute_deltas(quad, order=2), 2.0, atol=1e-9)
        np.testing.assert_allclose(compute_deltas(np.ones((2, 15))), 0.0, atol=1e-12)
        short = compute_deltas(np.arange(4, dtype=float)[None, :] * 2.0)
        np.testing.assert_allclose(short, 2.0)
        np.testing.assert_array_equal(compute_deltas(np.ones((2, 2))), 0.0)
        with self.assertRaises(ValueError):
            compute_deltas(ramp, width=4)


class FrameDescriptorTest(unittest.TestCase):
    def test_zero_crossing_rate_of_sine(self):
        for frequency in (250.0, 1000.0):
            zcr = zero_crossing_rate(sine(frequency), 512, 160)
            inner = zcr[3:-3]
            np.testing.assert_allclose(inner, 2 * frequency / SR, atol=2 / 512)

    def test_noise_statistics(self):
        y = noise(duration=1.0, scale=0.2)
        zcr = zero_crossing_rate(y, 512, 160)
        self.assertAlmostEqual(float(zcr[3:-3].mean()), 0.5, delta=0.03)
        magnitude = stft_power(y, power=1.0)
        centroid = spectral_centroid(magnitude, SR, 512)
        self.assertAlmostEqual(float(centroid[3:-3].mean()), SR / 4, delta=250)
        rolloff = spectral_rolloff(magnitude, SR, 512, 0.85)
        self.assertAlmostEqual(float(rolloff[3:-3].mean()), 0.85 * SR / 2, delta=350)

    def test_sine_centroid_rolloff_rms(self):
        y = sine(2000.0, amplitude=0.4)
        magnitude = stft_power(y, power=1.0)
        centroid = spectral_centroid(magnitude, SR, 512)[3:-3]
        rolloff = spectral_rolloff(magnitude, SR, 512)[3:-3]
        np.testing.assert_allclose(centroid, 2000.0, atol=40.0)
        self.assertTrue(np.all(np.abs(rolloff - 2000.0) <= 2 * SR / 512))
        rms = rms_energy(y, 512, 160)[3:-3]
        np.testing.assert_allclose(rms, 0.4 / np.sqrt(2), rtol=0.01)

    def test_silence_is_zero_not_nan(self):
        zeros = np.zeros(4000)
        magnitude = stft_power(zeros, power=1.0)
        self.assertTrue(np.all(spectral_centroid(magnitude, SR, 512) == 0))
        self.assertTrue(np.all(spectral_rolloff(magnitude, SR, 512) == 0))
        self.assertTrue(np.all(rms_energy(zeros) == 0))


class ConfigTest(unittest.TestCase):
    def test_defaults_serialize_and_hash(self):
        config = AudioFeatureConfig()
        data = json.loads(json.dumps(config.to_dict()))
        self.assertEqual(data["n_fft"], 512)
        self.assertEqual(data["stats"], ["mean", "std"])
        again = AudioFeatureConfig.from_dict(data)
        self.assertEqual(again.config_id, config.config_id)
        self.assertNotEqual(AudioFeatureConfig(n_mels=64).config_id,
                            config.config_id)

    def test_validation(self):
        bad = [
            {"n_fft": 8}, {"hop_length": 0}, {"win_length": 1024},
            {"n_mfcc": 50, "n_mels": 40}, {"fmin": -1.0},
            {"fmin": 500.0, "fmax": 400.0}, {"mel_scale": "bark"},
            {"window": "kaiser"}, {"delta_width": 4}, {"stats": ("mean", "p95")},
            {"stats": ()}, {"roll_percent": 1.5}, {"top_db": -1.0},
            {"sample_rate": 0}, {"pad_mode": "wrap"},
        ]
        for kwargs in bad:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    AudioFeatureConfig(**kwargs)


class ExtractorTest(unittest.TestCase):
    def test_vector_length_and_names(self):
        config = AudioFeatureConfig(n_mels=24, n_mfcc=10)
        extractor = AudioFeatureExtractor(config)
        names = extractor.feature_names()
        expected = 2 * (10 + 10 + 24 + 4) + 2
        self.assertEqual(len(names), expected)
        self.assertEqual(len(set(names)), expected)
        self.assertEqual(names[:2], ["mfcc_00_mean", "mfcc_00_std"])
        self.assertIn("logmel_23_std", names)
        self.assertEqual(names[-2:], ["duration_seconds", "n_frames"])
        vector, frames = extractor.extract_signal(sine(), SR)
        self.assertEqual(vector.shape, (expected,))
        self.assertEqual(frames["mfcc"].shape, (10, 1 + 8000 // 160))
        values = dict(zip(names, vector))
        self.assertAlmostEqual(values["duration_seconds"], 0.5)
        self.assertEqual(values["n_frames"], 51)
        self.assertAlmostEqual(values["mfcc_00_mean"],
                               float(frames["mfcc"][0].mean()))
        self.assertAlmostEqual(values["zcr_mean"], 0.125, delta=0.01)

    def test_options_change_layout(self):
        config = AudioFeatureConfig(n_mels=20, n_mfcc=8, include_delta=False,
                                    include_delta2=True,
                                    include_log_mel_stats=False,
                                    include_spectral=False,
                                    stats=("mean", "max", "median"))
        extractor = AudioFeatureExtractor(config)
        names = extractor.feature_names()
        self.assertEqual(len(names), 3 * (8 + 8) + 2)
        self.assertIn("mfcc_delta2_07_median", names)
        self.assertNotIn("zcr_mean", names)
        vector, _ = extractor.extract_signal(noise(), SR)
        self.assertEqual(vector.shape, (len(names),))

    def test_deterministic_and_input_untouched(self):
        y = noise(seed=5)
        copy = y.copy()
        extractor = AudioFeatureExtractor()
        first, _ = extractor.extract_signal(y, SR)
        second, _ = AudioFeatureExtractor().extract_signal(y, SR)
        np.testing.assert_array_equal(first, second)
        np.testing.assert_array_equal(y, copy)

    def test_distinguishes_tones(self):
        extractor = AudioFeatureExtractor()
        names = extractor.feature_names()
        low, _ = extractor.extract_signal(sine(300.0), SR)
        high, _ = extractor.extract_signal(sine(3000.0), SR)
        index = names.index("spectral_centroid_mean")
        self.assertLess(low[index], 600.0)
        self.assertGreater(high[index], 2500.0)

    def test_errors(self):
        extractor = AudioFeatureExtractor()
        with self.assertRaises(AudioFeatureError):
            extractor.extract_signal(np.array([]), SR)
        with self.assertRaises(AudioFeatureError):
            extractor.extract_signal(np.array([0.0, np.nan, 1.0]), SR)
        with self.assertRaises(AudioFeatureError):
            extractor.extract_signal(np.zeros((100, 2)), SR)
        with self.assertRaises(AudioFeatureError):
            AudioFeatureExtractor(AudioFeatureConfig(fmax=6000.0)).extract_signal(
                sine(duration=0.1, sample_rate=8000), 8000)
        with self.assertRaises(TypeError):
            AudioFeatureExtractor(config={"n_fft": 512})

    def test_very_short_signal(self):
        vector, frames = AudioFeatureExtractor().extract_signal(
            sine(duration=0.005), SR)
        self.assertEqual(frames["mfcc"].shape[1], 1)
        self.assertTrue(np.all(np.isfinite(vector)))


@unittest.skipUnless(LIBROSA is not None,
                     "librosa not installed (optional comparison)")
class LibrosaComparisonTest(unittest.TestCase):
    def test_matches_librosa(self):
        librosa = LIBROSA
        y = noise(scale=0.1) + sine(440.0, amplitude=0.3)
        np.testing.assert_allclose(
            mel_filterbank(SR, 512, 40),
            librosa.filters.mel(sr=SR, n_fft=512, n_mels=40), atol=1e-6)
        ours = mfcc(log_mel_spectrogram(y, SR), n_mfcc=13)
        theirs = librosa.feature.mfcc(y=y, sr=SR, n_fft=512, hop_length=160,
                                      n_mels=40, n_mfcc=13, pad_mode="constant")
        np.testing.assert_allclose(ours, theirs, atol=1e-3)
        np.testing.assert_allclose(compute_deltas(ours),
                                   librosa.feature.delta(ours), atol=1e-9)


@unittest.skipUnless(TORCHAUDIO_F is not None,
                     "torchaudio not installed (optional comparison)")
class TorchaudioComparisonTest(unittest.TestCase):
    def test_htk_filterbank_matches_torchaudio(self):
        F = TORCHAUDIO_F
        theirs = F.melscale_fbanks(257, 0.0, SR / 2, 40, SR, norm=None,
                                   mel_scale="htk").numpy().T
        ours = mel_filterbank(SR, 512, 40, scale="htk", norm="none")
        np.testing.assert_allclose(ours, theirs, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
