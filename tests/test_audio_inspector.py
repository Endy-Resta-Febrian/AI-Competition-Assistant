import struct
import tempfile
import unittest
import wave
from pathlib import Path
from unittest import mock

import numpy as np

from src.audio import audio_inspector
from src.audio.audio_inspector import (
    AudioFormatError,
    available_audio_backends,
    file_sha256,
    inspect_audio_file,
    parse_flac_streaminfo,
    parse_wav_header,
    sniff_audio_format,
)


def write_wav(path, duration=0.5, sample_rate=16000, channels=1,
              sample_width=2, frequency=440.0, amplitude=0.5):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = int(round(duration * sample_rate))
    t = np.arange(frames) / sample_rate
    signal = amplitude * np.sin(2 * np.pi * frequency * t)
    signal = np.repeat(signal[:, None], channels, axis=1).reshape(-1)
    if sample_width == 1:
        data = np.clip(signal * 127 + 128, 0, 255).astype(np.uint8).tobytes()
    elif sample_width == 2:
        data = (signal * 32767).astype("<i2").tobytes()
    elif sample_width == 3:
        ints = (signal * (2 ** 23 - 1)).astype("<i4")
        data = b"".join(
            int(value).to_bytes(4, "little", signed=True)[:3]
            for value in ints
        )
    else:
        data = (signal * (2 ** 31 - 1)).astype("<i4").tobytes()
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(sample_width)
        handle.setframerate(sample_rate)
        handle.writeframes(data)
    return path


def write_float_wav(path, duration=0.25, sample_rate=8000, amplitude=0.25,
                    extensible=False):
    frames = int(duration * sample_rate)
    samples = (
        amplitude * np.sin(2 * np.pi * 220 * np.arange(frames) / sample_rate)
    ).astype("<f4")
    data = samples.tobytes()
    if extensible:
        guid_tail = b"\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71"
        fmt = struct.pack(
            "<HHIIHHHHIH", 0xFFFE, 1, sample_rate, sample_rate * 4, 4, 32,
            22, 32, 0x4, 0x0003,
        ) + guid_tail
    else:
        fmt = struct.pack(
            "<HHIIHH", 3, 1, sample_rate, sample_rate * 4, 4, 32
        )
    body = (
        b"WAVE"
        + b"fmt " + struct.pack("<I", len(fmt)) + fmt
        + b"data" + struct.pack("<I", len(data)) + data
    )
    Path(path).write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)
    return Path(path)


def write_fake_flac(path, sample_rate=22050, channels=2, bits=16,
                    total_samples=44100):
    packed = (
        (sample_rate << 44)
        | ((channels - 1) << 41)
        | ((bits - 1) << 36)
        | total_samples
    )
    streaminfo = (
        struct.pack(">HH", 4096, 4096)
        + b"\x00\x00\x00" + b"\x00\x00\x00"
        + packed.to_bytes(8, "big")
        + b"\x00" * 16
    )
    header = bytes([0x80]) + len(streaminfo).to_bytes(3, "big")
    Path(path).write_bytes(b"fLaC" + header + streaminfo + b"\x00" * 32)
    return Path(path)


class AudioInspectorWavTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_pcm16_mono_metadata(self):
        path = write_wav(self.root / "a.wav", duration=0.5, sample_rate=16000)
        record = inspect_audio_file(path)
        self.assertEqual(record["status"], "ok")
        self.assertEqual(record["container"], "wav")
        self.assertEqual(record["codec"], "pcm")
        self.assertEqual(record["sample_rate"], 16000)
        self.assertEqual(record["channels"], 1)
        self.assertEqual(record["bit_depth"], 16)
        self.assertEqual(record["num_frames"], 8000)
        self.assertAlmostEqual(record["duration_seconds"], 0.5)
        self.assertEqual(record["sha256"], file_sha256(path))
        self.assertAlmostEqual(record["peak_amplitude"], 0.5, places=2)
        self.assertAlmostEqual(record["rms_amplitude"], 0.5 / np.sqrt(2),
                               places=2)
        self.assertLess(record["peak_dbfs"], 0)
        self.assertEqual(record["flags"], [])

    def test_stereo_8bit_24bit_32bit(self):
        cases = [(2, 1, 8), (1, 3, 24), (2, 4, 32)]
        for channels, width, bits in cases:
            with self.subTest(width=width):
                path = write_wav(
                    self.root / f"w{width}.wav", duration=0.2,
                    sample_rate=8000, channels=channels, sample_width=width,
                )
                record = inspect_audio_file(path)
                self.assertEqual(record["status"], "ok")
                self.assertEqual(record["channels"], channels)
                self.assertEqual(record["bit_depth"], bits)
                self.assertEqual(record["num_frames"], 1600)
                self.assertAlmostEqual(record["duration_seconds"], 0.2)
                self.assertAlmostEqual(
                    record["peak_amplitude"], 0.5, places=1
                )

    def test_float_and_extensible_wav(self):
        for extensible in (False, True):
            with self.subTest(extensible=extensible):
                path = write_float_wav(
                    self.root / f"f{extensible}.wav", extensible=extensible
                )
                record = inspect_audio_file(path)
                self.assertEqual(record["status"], "ok")
                self.assertEqual(record["codec"], "float")
                self.assertEqual(record["bit_depth"], 32)
                self.assertEqual(record["sample_rate"], 8000)
                self.assertAlmostEqual(record["duration_seconds"], 0.25)
                self.assertAlmostEqual(
                    record["peak_amplitude"], 0.25, places=2
                )

    def test_silent_wav_has_zero_peak(self):
        path = write_wav(self.root / "s.wav", amplitude=0.0)
        record = inspect_audio_file(path)
        self.assertEqual(record["status"], "ok")
        self.assertEqual(record["peak_amplitude"], 0.0)
        self.assertIsNone(record["peak_dbfs"])

    def test_header_only_wav_is_empty(self):
        path = write_wav(self.root / "e.wav", duration=0.0)
        record = inspect_audio_file(path)
        self.assertEqual(record["status"], "empty")
        self.assertEqual(record["num_frames"], 0)

    def test_zero_byte_file_is_empty(self):
        path = self.root / "zero.wav"
        path.write_bytes(b"")
        record = inspect_audio_file(path)
        self.assertEqual(record["status"], "empty")
        self.assertIsNone(record["sha256"])

    def test_missing_file(self):
        record = inspect_audio_file(self.root / "nope.wav")
        self.assertEqual(record["status"], "missing")

    def test_random_bytes_wav_is_corrupt(self):
        path = self.root / "bad.wav"
        path.write_bytes(b"this is not audio at all" * 10)
        record = inspect_audio_file(path)
        self.assertEqual(record["status"], "corrupt")
        self.assertIsNotNone(record["sha256"])

    def test_riff_without_data_chunk_is_corrupt(self):
        path = write_wav(self.root / "ok.wav", duration=0.1)
        raw = path.read_bytes()
        broken = self.root / "nodata.wav"
        broken.write_bytes(raw[:36])
        record = inspect_audio_file(broken)
        self.assertEqual(record["status"], "corrupt")
        self.assertIn("data", record["error"])

    def test_truncated_data_is_flagged(self):
        path = write_wav(self.root / "t.wav", duration=0.5)
        raw = path.read_bytes()
        cut = self.root / "cut.wav"
        cut.write_bytes(raw[: len(raw) // 2 + 1])
        record = inspect_audio_file(cut)
        self.assertEqual(record["status"], "ok")
        self.assertIn("truncated_data", record["flags"])
        self.assertLess(record["duration_seconds"], 0.5)

    def test_zero_channel_header_is_corrupt(self):
        path = write_wav(self.root / "z.wav", duration=0.1)
        raw = bytearray(path.read_bytes())
        raw[22:24] = b"\x00\x00"
        path.write_bytes(bytes(raw))
        with self.assertRaises(AudioFormatError):
            parse_wav_header(path)
        self.assertEqual(inspect_audio_file(path)["status"], "corrupt")

    def test_extension_mismatch_flag(self):
        path = write_wav(self.root / "x.wav", duration=0.1)
        renamed = self.root / "x.flac"
        renamed.write_bytes(path.read_bytes())
        record = inspect_audio_file(renamed)
        self.assertEqual(record["status"], "ok")
        self.assertIn("extension_mismatch", record["flags"])

    def test_signal_limit_and_no_hash_options(self):
        path = write_wav(self.root / "l.wav", duration=1.0)
        record = inspect_audio_file(
            path, compute_hash=False, max_signal_seconds=0.1
        )
        self.assertIsNone(record["sha256"])
        self.assertIsNotNone(record["peak_amplitude"])
        record = inspect_audio_file(path, analyze_signal=False)
        self.assertIsNone(record["peak_amplitude"])
        with self.assertRaises(ValueError):
            inspect_audio_file(path, max_signal_seconds=0)

    def test_file_is_not_modified(self):
        path = write_wav(self.root / "keep.wav")
        before = path.read_bytes()
        mtime = path.stat().st_mtime_ns
        inspect_audio_file(path)
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(path.stat().st_mtime_ns, mtime)


class AudioInspectorOtherFormatsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_flac_streaminfo_parsed_without_dependencies(self):
        path = write_fake_flac(self.root / "a.flac")
        info = parse_flac_streaminfo(path)
        self.assertEqual(info["sample_rate"], 22050)
        self.assertEqual(info["channels"], 2)
        self.assertEqual(info["bit_depth"], 16)
        record = inspect_audio_file(path, analyze_signal=False)
        self.assertEqual(record["status"], "ok")
        self.assertEqual(record["container"], "flac")
        self.assertAlmostEqual(record["duration_seconds"], 2.0)

    def test_flac_unknown_length_and_bad_header(self):
        path = write_fake_flac(self.root / "u.flac", total_samples=0)
        record = inspect_audio_file(path, analyze_signal=False)
        self.assertEqual(record["status"], "ok")
        self.assertIn("unknown_length", record["flags"])
        self.assertIsNone(record["duration_seconds"])
        bad = self.root / "b.flac"
        bad.write_bytes(b"fLaC" + b"\x05\x00\x00\x02" + b"\x00\x00")
        self.assertEqual(inspect_audio_file(bad)["status"], "corrupt")

    def test_mp3_without_backend_reports_dependency_missing(self):
        path = self.root / "a.mp3"
        path.write_bytes(b"ID3\x03\x00\x00\x00\x00\x00\x00" + b"\x00" * 64)
        with mock.patch.object(
            audio_inspector, "_try_import", return_value=None
        ):
            record = inspect_audio_file(path)
        self.assertEqual(record["status"], "dependency_missing")
        self.assertIn("soundfile", record["error"])
        self.assertIsNotNone(record["sha256"])

    def test_unsupported_extension(self):
        path = self.root / "a.m4a"
        path.write_bytes(b"\x00\x00\x00\x20ftypM4A " + b"\x00" * 32)
        record = inspect_audio_file(path)
        self.assertEqual(record["status"], "unsupported_format")

    def test_sniff_audio_format(self):
        self.assertEqual(sniff_audio_format(b"RIFF\x00\x00\x00\x00WAVE"), "wav")
        self.assertEqual(sniff_audio_format(b"fLaC\x00"), "flac")
        self.assertEqual(sniff_audio_format(b"ID3\x04"), "mp3")
        self.assertEqual(sniff_audio_format(b"\xff\xfb\x90"), "mp3")
        self.assertEqual(sniff_audio_format(b"OggS"), "ogg")
        self.assertIsNone(sniff_audio_format(b"hello"))

    def test_available_backends_is_plain_dict(self):
        backends = available_audio_backends()
        self.assertEqual(
            set(backends), {"soundfile", "torchaudio", "librosa"}
        )
        self.assertTrue(all(isinstance(v, bool) for v in backends.values()))


if __name__ == "__main__":
    unittest.main()
