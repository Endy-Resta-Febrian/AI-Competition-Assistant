import struct
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

from src.audio import (
    AudioDecodeError,
    AudioDependencyError,
    AudioPreprocessingConfig,
    AudioPreprocessor,
    chunk_signal,
    decode_audio,
    fix_length,
    normalize_amplitude,
    resample_audio,
    to_mono,
    trim_silence,
    write_wav,
)
from src.audio.audio_inspector import available_audio_backends


def sine(duration=0.5, sample_rate=8000, frequency=440.0, amplitude=0.5):
    t = np.arange(int(round(duration * sample_rate))) / sample_rate
    return amplitude * np.sin(2 * np.pi * frequency * t)


def write_pcm(path, signal, sample_rate=8000, sampwidth=2):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    signal = np.asarray(signal, dtype=np.float64)
    if signal.ndim == 1:
        signal = signal[:, None]
    channels = signal.shape[1]
    flat = signal.reshape(-1)
    if sampwidth == 1:
        raw = np.round(flat * 127 + 128).astype(np.uint8).tobytes()
    elif sampwidth == 2:
        raw = np.round(flat * 32767).astype("<i2").tobytes()
    elif sampwidth == 3:
        ints = np.round(flat * 8388607).astype(np.int32)
        raw = b"".join(int(v).to_bytes(3, "little", signed=True)
                       for v in ints)
    else:
        raw = np.round(flat * 2147483647).astype("<i4").tobytes()
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(sampwidth)
        handle.setframerate(sample_rate)
        handle.writeframes(raw)
    return path


def write_fake_flac(path, sample_rate=16000, channels=1, bits=16,
                    total_samples=16000):
    path = Path(path)
    packed = (sample_rate << 44) | ((channels - 1) << 41) | (
        (bits - 1) << 36) | total_samples
    body = b"\x00" * 10 + packed.to_bytes(8, "big") + b"\x00" * 16
    path.write_bytes(b"fLaC" + bytes([0x80]) + (34).to_bytes(3, "big")
                     + body)
    return path


def dominant_frequency(signal, sample_rate):
    spectrum = np.abs(np.fft.rfft(signal.reshape(-1)))
    freqs = np.fft.rfftfreq(signal.shape[0], 1.0 / sample_rate)
    return float(freqs[int(np.argmax(spectrum))])


class DecodeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_decode_pcm_widths(self):
        signal = sine(0.1)
        for width, tolerance in ((1, 1e-2), (2, 1e-4), (3, 1e-6), (4, 1e-8)):
            path = write_pcm(self.root / f"w{width}.wav", signal,
                             sampwidth=width)
            samples, rate, backend = decode_audio(path)
            self.assertEqual(rate, 8000)
            self.assertEqual(backend, "builtin_wav")
            self.assertEqual(samples.shape, (800, 1))
            self.assertLess(np.max(np.abs(samples[:, 0] - signal)),
                            tolerance)

    def test_decode_stereo_and_float_roundtrip(self):
        stereo = np.stack([sine(0.1), -sine(0.1)], axis=1)
        path = self.root / "f.wav"
        write_wav(path, stereo, 8000, output_format="float32")
        samples, rate, _ = decode_audio(path)
        self.assertEqual(samples.shape, (800, 2))
        np.testing.assert_allclose(samples, stereo, atol=1e-6)

    def test_decode_errors(self):
        with self.assertRaises(AudioDecodeError):
            decode_audio(self.root / "missing.wav")
        bad = self.root / "bad.wav"
        bad.write_bytes(b"RIFF" + struct.pack("<I", 4) + b"WAVE")
        with self.assertRaises(AudioDecodeError):
            decode_audio(bad)
        empty = write_pcm(self.root / "empty.wav", np.zeros(0))
        with self.assertRaises(AudioDecodeError):
            decode_audio(empty)

    @unittest.skipIf(any(available_audio_backends().values()),
                     "an optional audio backend is installed")
    def test_flac_without_backend_raises_dependency_error(self):
        path = write_fake_flac(self.root / "a.flac")
        with self.assertRaises(AudioDependencyError) as ctx:
            decode_audio(path)
        self.assertIn("soundfile", str(ctx.exception))

    def test_write_wav_never_overwrites_and_counts_clipping(self):
        path = self.root / "out.wav"
        clipped = write_wav(path, np.array([0.0, 1.5, -2.0, 0.5]), 8000)
        self.assertEqual(clipped, 2)
        with self.assertRaises(FileExistsError):
            write_wav(path, np.zeros(4), 8000)
        with wave.open(str(path), "rb") as handle:
            self.assertEqual(handle.getframerate(), 8000)
            self.assertEqual(handle.getnframes(), 4)
            self.assertEqual(handle.getsampwidth(), 2)


class SignalOpsTest(unittest.TestCase):
    def test_to_mono_policies(self):
        stereo = np.array([[1.0, 0.0], [0.5, 0.5]])
        np.testing.assert_allclose(to_mono(stereo, "mean")[:, 0], [0.5, 0.5])
        np.testing.assert_allclose(to_mono(stereo, "first")[:, 0], [1.0, 0.5])
        self.assertEqual(to_mono(stereo, "keep").shape, (2, 2))
        with self.assertRaises(ValueError):
            to_mono(stereo, "sum")

    def test_inputs_are_not_modified(self):
        signal = sine(0.2)[:, None]
        original = signal.copy()
        to_mono(signal)
        resample_audio(signal, 8000, 16000)
        trim_silence(signal, 8000)
        normalize_amplitude(signal, "peak")
        fix_length(signal, 100)
        chunk_signal(signal, 300)
        np.testing.assert_array_equal(signal, original)

    def test_resample_length_and_frequency(self):
        signal = sine(0.5, 8000, 440.0)[:, None]
        for method in ("polyphase", "linear"):
            up = resample_audio(signal, 8000, 16000, method)
            self.assertEqual(up.shape, (8000, 1))
            self.assertAlmostEqual(dominant_frequency(up, 16000), 440.0,
                                   delta=4.0)
        down = resample_audio(sine(0.5, 44100, 440.0), 44100, 22050)
        self.assertEqual(down.shape[0], 11025)
        self.assertAlmostEqual(dominant_frequency(down, 22050), 440.0,
                               delta=4.0)
        same = resample_audio(signal, 8000, 8000)
        np.testing.assert_array_equal(same, signal)
        with self.assertRaises(ValueError):
            resample_audio(signal, 0, 8000)

    def test_polyphase_resampling_suppresses_aliasing(self):
        tone = sine(0.5, 16000, 6000.0)
        down = resample_audio(tone, 16000, 8000, "polyphase")
        self.assertLess(np.max(np.abs(down)), 0.1)

    def test_trim_silence(self):
        rate = 8000
        signal = np.concatenate([np.zeros(800), sine(0.25, rate),
                                 np.zeros(1600)])
        trimmed, start, end = trim_silence(signal, rate, -40.0, 20.0, 0.0)
        self.assertEqual(start, 800)
        # end is rounded up to the 20 ms analysis window (160 frames)
        self.assertGreaterEqual(end, 2800)
        self.assertLess(end, 2800 + 160)
        self.assertEqual(trimmed.shape[0], end - start)
        silent, start, end = trim_silence(np.zeros(800), rate)
        self.assertEqual(silent.shape[0], 0)
        with self.assertRaises(ValueError):
            trim_silence(signal, rate, threshold_dbfs=3.0)

    def test_normalize_peak_rms_and_gain_cap(self):
        signal = sine(0.2, amplitude=0.1)
        peak, info = normalize_amplitude(signal, "peak", -6.0)
        self.assertAlmostEqual(np.max(np.abs(peak)), 10 ** (-6 / 20),
                               places=6)
        self.assertGreater(info["gain_db"], 0)
        rms, _ = normalize_amplitude(signal, "rms", -20.0)
        self.assertAlmostEqual(np.sqrt(np.mean(rms ** 2)), 0.1, places=4)
        quiet = sine(0.2, amplitude=1e-4)
        capped, info = normalize_amplitude(quiet, "peak", -1.0, 20.0)
        self.assertTrue(info["gain_capped"])
        self.assertAlmostEqual(info["gain_db"], 20.0, places=6)
        loud, info = normalize_amplitude(signal, "rms", -1.0, None)
        self.assertTrue(info["peak_limited"])
        self.assertLessEqual(np.max(np.abs(loud)), 1.0 + 1e-12)
        zeros, info = normalize_amplitude(np.zeros(10), "peak")
        self.assertEqual(info["gain_db"], 0.0)

    def test_fix_length(self):
        signal = np.arange(10, dtype=float)
        cropped, action = fix_length(signal, 4, crop="center")
        self.assertEqual(action, "cropped")
        np.testing.assert_array_equal(cropped[:, 0], [3, 4, 5, 6])
        start, _ = fix_length(signal, 4, crop="start")
        np.testing.assert_array_equal(start[:, 0], [0, 1, 2, 3])
        padded, action = fix_length(signal, 14, pad="end")
        self.assertEqual(action, "padded")
        np.testing.assert_array_equal(padded[10:, 0], [0, 0, 0, 0])
        centered, _ = fix_length(signal, 14, pad="center")
        np.testing.assert_array_equal(centered[:2, 0], [0, 0])
        self.assertEqual(centered[2, 0], 0)
        self.assertEqual(centered[3, 0], 1)
        self.assertEqual(fix_length(signal, 10)[1], "unchanged")

    def test_chunk_signal(self):
        signal = np.arange(10, dtype=float)
        chunks = chunk_signal(signal, 4)
        self.assertEqual(len(chunks), 3)
        np.testing.assert_array_equal(chunks[2][:, 0], [8, 9, 0, 0])
        dropped = chunk_signal(signal, 4, min_last_fraction=0.75)
        self.assertEqual(len(dropped), 2)
        overlap = chunk_signal(signal, 4, hop_frames=2)
        self.assertEqual(len(overlap), 4)
        short = chunk_signal(np.ones(3), 8)
        self.assertEqual(len(short), 1)
        self.assertEqual(short[0].shape, (8, 1))


class ConfigAndPreprocessorTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_config_validation(self):
        AudioPreprocessingConfig(target_sample_rate="auto",
                                 target_duration_seconds="auto",
                                 normalization="rms", target_dbfs="auto")
        bad = [
            {"target_sample_rate": 0},
            {"target_sample_rate": True},
            {"mono": "sum"},
            {"normalization": "lufs"},
            {"target_dbfs": 3.0},
            {"target_dbfs": "auto"},
            {"length_mode": "random"},
            {"target_duration_seconds": 0},
            {"crop": "random"},
            {"output_format": "mp3"},
            {"trim_threshold_dbfs": 0.0},
        ]
        for kwargs in bad:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    AudioPreprocessingConfig(**kwargs)
        self.assertEqual(AudioPreprocessingConfig().to_dict()["mono"], "mean")

    def test_transform_requires_fit(self):
        path = write_pcm(self.root / "a.wav", sine(0.2))
        with self.assertRaises(RuntimeError):
            AudioPreprocessor().transform_file(path)
        with self.assertRaises(ValueError):
            AudioPreprocessor().fit([])

    def test_fit_learns_only_from_train_files(self):
        train = [
            write_pcm(self.root / "t0.wav", sine(0.5, 8000), 8000),
            write_pcm(self.root / "t1.wav", sine(0.3, 8000), 8000),
            write_pcm(self.root / "t2.wav", sine(0.4, 16000), 16000),
        ]
        other = write_pcm(self.root / "v.wav", sine(2.0, 22050), 22050)
        config = AudioPreprocessingConfig(
            target_sample_rate="auto", target_duration_seconds="auto",
            duration_percentile=100.0, normalization="rms",
            target_dbfs="auto",
        )
        preprocessor = AudioPreprocessor(config).fit(train)
        state = preprocessor.state_
        self.assertEqual(state["target_sample_rate"], 8000)
        self.assertAlmostEqual(state["target_duration_seconds"], 0.5,
                               delta=0.03)
        self.assertFalse(state["uses_labels"])
        self.assertEqual(state["fit_files"], 3)
        snapshot = dict(state)
        segments, rate, info = preprocessor.transform_file(other)
        self.assertEqual(preprocessor.state_, snapshot)
        self.assertEqual(rate, 8000)
        self.assertEqual(len(segments), 1)
        self.assertEqual(segments[0].shape[0], state["target_frames"])
        self.assertIn("resampled", info["steps"])
        self.assertIn("cropped", info["steps"])
        self.assertEqual(info["original_sample_rate"], 22050)

    def test_transform_stereo_chunk_mode(self):
        stereo = np.stack([sine(2.5, 8000), sine(2.5, 8000, 300.0)], axis=1)
        path = write_pcm(self.root / "s.wav", stereo, 8000)
        config = AudioPreprocessingConfig(
            target_sample_rate=8000, length_mode="chunk",
            target_duration_seconds=1.0, trim_silence=False,
        )
        preprocessor = AudioPreprocessor(config).fit([path])
        segments, rate, info = preprocessor.transform_file(path)
        self.assertEqual(len(segments), 3)
        self.assertTrue(all(s.shape == (8000, 1) for s in segments))
        self.assertIn("downmixed", info["steps"])
        self.assertIn("chunked", info["steps"])

    def test_silent_file_raises_after_trim(self):
        loud = write_pcm(self.root / "loud.wav", sine(0.3))
        silent = write_pcm(self.root / "silent.wav", np.zeros(2400))
        preprocessor = AudioPreprocessor().fit([loud])
        with self.assertRaises(AudioDecodeError) as ctx:
            preprocessor.transform_file(silent)
        self.assertEqual(str(ctx.exception), "silent_after_trim")
        self.assertIn("target_sample_rate", preprocessor.get_state()["state"])


if __name__ == "__main__":
    unittest.main()
