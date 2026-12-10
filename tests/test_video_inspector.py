import hashlib
import struct
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from src.video import (
    VideoFormatError,
    inspect_video_file,
    parse_avi_header,
    parse_ffprobe_json,
    parse_iso_media,
    parse_matroska_header,
    sniff_video_format,
    write_synthetic_avi,
    write_synthetic_mkv,
    write_synthetic_mp4,
)
from src.video import video_inspector


class SniffTest(unittest.TestCase):
    def test_known_signatures(self):
        self.assertEqual(sniff_video_format(b"\x00\x00\x00\x18ftypisom"), "mp4")
        self.assertEqual(sniff_video_format(b"\x00\x00\x00\x14ftypqt  "), "mov")
        self.assertEqual(sniff_video_format(b"\x00\x00\x00\x08wide"), "mov")
        self.assertEqual(sniff_video_format(b"RIFF\x00\x00\x00\x00AVI "), "avi")
        self.assertEqual(sniff_video_format(b"\x00\x00\x01\xba\x44"), "mpeg_ps")
        self.assertEqual(sniff_video_format(b"FLV\x01"), "flv")
        self.assertEqual(sniff_video_format(b"\x30\x26\xb2\x75\x8e"), "asf")
        self.assertEqual(sniff_video_format(b"OggS\x00"), "ogg")
        ts = (b"\x47" + b"\x00" * 187) * 3
        self.assertEqual(sniff_video_format(ts), "mpeg_ts")

    def test_unknown_and_wav_are_not_video(self):
        self.assertIsNone(sniff_video_format(b"hello world, not a video"))
        self.assertIsNone(sniff_video_format(b"RIFF\x00\x00\x00\x00WAVEfmt "))

    def test_matroska_doc_type(self):
        with tempfile.TemporaryDirectory() as tmp:
            mkv = write_synthetic_mkv(Path(tmp) / "a.mkv")
            webm = write_synthetic_mkv(Path(tmp) / "b.webm", doc_type="webm")
            self.assertEqual(sniff_video_format(mkv.read_bytes()[:4096]),
                             "matroska")
            self.assertEqual(sniff_video_format(webm.read_bytes()[:4096]),
                             "webm")


class InspectorTestBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()


class Mp4InspectorTest(InspectorTestBase):
    def test_basic_mp4_metadata(self):
        path = write_synthetic_mp4(self.root / "a.mp4", width=64, height=48,
                                   fps=10, num_frames=20)
        record = inspect_video_file(path)
        self.assertEqual(record["status"], "ok")
        self.assertEqual(record["container"], "mp4")
        self.assertEqual(record["backend"], "builtin_iso")
        self.assertEqual(record["video_codec"], "avc1")
        self.assertEqual((record["width"], record["height"]), (64, 48))
        self.assertEqual(record["fps"], 10.0)
        self.assertEqual(record["fps_mode"], "constant")
        self.assertEqual(record["num_frames"], 20)
        self.assertAlmostEqual(record["duration_seconds"], 2.0)
        self.assertFalse(record["has_audio"])
        self.assertEqual(record["video_streams"], 1)
        self.assertGreater(record["bit_rate"], 0)
        self.assertEqual(record["flags"], [])

    def test_mov_with_audio_and_rotation(self):
        path = write_synthetic_mp4(self.root / "b.mov", brand="qt  ",
                                   with_audio=True, rotation=90,
                                   width=64, height=48)
        record = inspect_video_file(path)
        self.assertEqual(record["status"], "ok")
        self.assertEqual(record["container"], "mov")
        self.assertTrue(record["has_audio"])
        self.assertEqual(record["audio_codec"], "mp4a")
        self.assertEqual(record["rotation"], 90)
        self.assertEqual((record["display_width"], record["display_height"]),
                         (48, 64))
        self.assertIn("rotated", record["flags"])

    def test_rotation_angles(self):
        for angle in (180, 270):
            path = write_synthetic_mp4(self.root / f"r{angle}.mp4",
                                       rotation=angle)
            self.assertEqual(inspect_video_file(path)["rotation"], angle)

    def test_variable_frame_rate(self):
        deltas = [100, 100, 200, 100, 150] * 4
        path = write_synthetic_mp4(self.root / "vfr.mp4",
                                   variable_deltas=deltas)
        record = inspect_video_file(path)
        self.assertEqual(record["fps_mode"], "variable")
        self.assertIn("variable_frame_rate", record["flags"])
        self.assertEqual(record["num_frames"], 20)
        self.assertAlmostEqual(record["duration_seconds"], 2.6)
        self.assertAlmostEqual(record["fps"], round(20 / 2.6, 3))

    def test_trailing_odd_sample_is_still_constant(self):
        path = write_synthetic_mp4(self.root / "cfr.mp4",
                                   variable_deltas=[100] * 9 + [40])
        record = inspect_video_file(path)
        self.assertEqual(record["fps_mode"], "constant")
        self.assertEqual(record["fps"], 10.0)

    def test_missing_moov_is_corrupt(self):
        path = write_synthetic_mp4(self.root / "nomoov.mp4", omit_moov=True)
        record = inspect_video_file(path)
        self.assertEqual(record["status"], "corrupt")
        self.assertIn("moov", record["error"])

    def test_truncated_mdat_is_flagged(self):
        path = write_synthetic_mp4(self.root / "cut.mp4", truncate=True)
        record = inspect_video_file(path)
        self.assertEqual(record["status"], "ok")
        self.assertIn("truncated_data", record["flags"])

    def test_cut_before_moov_is_corrupt(self):
        path = write_synthetic_mp4(self.root / "full.mp4", moov_first=False)
        data = path.read_bytes()
        cut = self.root / "cut_end.mp4"
        cut.write_bytes(data[: len(data) // 2])
        record = inspect_video_file(cut)
        self.assertEqual(record["status"], "corrupt")
        self.assertIn("truncated", record["error"])

    def test_moov_at_end_flag(self):
        path = write_synthetic_mp4(self.root / "end.mp4", moov_first=False)
        record = inspect_video_file(path)
        self.assertEqual(record["status"], "ok")
        self.assertIn("moov_at_end", record["flags"])

    def test_audio_only_file(self):
        path = write_synthetic_mp4(self.root / "audio.mp4", no_video=True,
                                   with_audio=True)
        record = inspect_video_file(path)
        self.assertEqual(record["status"], "no_video_stream")
        self.assertTrue(record["has_audio"])

    def test_zero_frames_is_empty(self):
        path = write_synthetic_mp4(self.root / "zero.mp4", num_frames=0)
        self.assertEqual(inspect_video_file(path)["status"], "empty")

    def test_fragmented_mp4(self):
        path = write_synthetic_mp4(self.root / "frag.mp4", fps=12.5,
                                   fragments=[10, 10, 5])
        record = inspect_video_file(path)
        self.assertEqual(record["status"], "ok")
        self.assertIn("fragmented", record["flags"])
        self.assertEqual(record["num_frames"], 25)
        self.assertEqual(record["fps"], 12.5)
        self.assertAlmostEqual(record["duration_seconds"], 2.0)

    def test_parse_iso_media_tracks(self):
        path = write_synthetic_mp4(self.root / "t.mp4", with_audio=True)
        info = parse_iso_media(path)
        handlers = [track["handler"] for track in info["tracks"]]
        self.assertEqual(handlers, ["vide", "soun"])
        self.assertAlmostEqual(info["movie_duration"], 2.0)


class AviInspectorTest(InspectorTestBase):
    def test_uncompressed_avi_with_audio(self):
        path = write_synthetic_avi(self.root / "a.avi", width=32, height=24,
                                   fps=10, num_frames=10, with_audio=True)
        record = inspect_video_file(path)
        self.assertEqual(record["status"], "ok")
        self.assertEqual(record["backend"], "builtin_avi")
        self.assertEqual(record["video_codec"], "rawvideo")
        self.assertEqual((record["width"], record["height"]), (32, 24))
        self.assertEqual(record["fps"], 10.0)
        self.assertEqual(record["num_frames"], 10)
        self.assertAlmostEqual(record["duration_seconds"], 1.0)
        self.assertTrue(record["has_audio"])
        self.assertEqual(record["audio_codec"], "pcm_s16le")
        self.assertEqual(record["flags"], [])

    def test_avi_odd_width_and_header(self):
        path = write_synthetic_avi(self.root / "odd.avi", width=30,
                                   height=22, num_frames=3)
        info = parse_avi_header(path)
        self.assertEqual(info["main"]["total_frames"], 3)
        self.assertEqual(info["streams"][0]["type"], "vids")
        self.assertEqual(inspect_video_file(path)["width"], 30)

    def test_truncated_avi(self):
        path = write_synthetic_avi(self.root / "cut.avi", num_frames=30,
                                   truncate=True)
        record = inspect_video_file(path)
        self.assertEqual(record["status"], "ok")
        self.assertIn("truncated_data", record["flags"])
        self.assertIn("no_index", record["flags"])

    def test_avi_without_header_list_is_corrupt(self):
        path = self.root / "bad.avi"
        body = b"AVI " + b"JUNK" + struct.pack("<I", 4) + b"abcd"
        path.write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)
        record = inspect_video_file(path)
        self.assertEqual(record["status"], "corrupt")
        self.assertIn("hdrl", record["error"])


class MatroskaInspectorTest(InspectorTestBase):
    def test_mkv_with_audio(self):
        path = write_synthetic_mkv(self.root / "a.mkv", width=64, height=48,
                                   fps=25, duration_seconds=2.0,
                                   with_audio=True)
        record = inspect_video_file(path)
        self.assertEqual(record["status"], "ok")
        self.assertEqual(record["container"], "matroska")
        self.assertEqual(record["video_codec"], "h264")
        self.assertEqual(record["audio_codec"], "opus")
        self.assertEqual(record["fps"], 25.0)
        self.assertEqual(record["num_frames"], 50)
        self.assertAlmostEqual(record["duration_seconds"], 2.0)
        self.assertIn("frame_count_estimated", record["flags"])

    def test_webm(self):
        path = write_synthetic_mkv(self.root / "b.webm", doc_type="webm",
                                   video_codec="V_VP9")
        record = inspect_video_file(path)
        self.assertEqual(record["container"], "webm")
        self.assertEqual(record["video_codec"], "vp9")
        self.assertNotIn("extension_mismatch", record["flags"])

    def test_missing_duration_and_default_duration(self):
        path = write_synthetic_mkv(self.root / "live.webm", doc_type="webm",
                                   include_duration=False,
                                   include_default_duration=False)
        record = inspect_video_file(path)
        self.assertEqual(record["status"], "ok")
        self.assertIsNone(record["duration_seconds"])
        self.assertIsNone(record["num_frames"])
        self.assertIn("duration_unknown", record["flags"])
        self.assertIn("frame_count_unknown", record["flags"])

    def test_unknown_segment_size_and_truncation(self):
        streamed = write_synthetic_mkv(self.root / "s.mkv",
                                       unknown_segment_size=True)
        self.assertIn("unknown_segment_size",
                      inspect_video_file(streamed)["flags"])
        cut = write_synthetic_mkv(self.root / "c.mkv", truncate=True)
        record = inspect_video_file(cut)
        self.assertEqual(record["status"], "ok")
        self.assertIn("truncated_data", record["flags"])

    def test_header_without_segment_is_corrupt(self):
        path = write_synthetic_mkv(self.root / "x.mkv")
        data = path.read_bytes()
        segment = data.index(b"\x18\x53\x80\x67")
        bad = self.root / "bad.mkv"
        bad.write_bytes(data[:segment])
        record = inspect_video_file(bad)
        self.assertEqual(record["status"], "corrupt")
        with self.assertRaises(VideoFormatError):
            parse_matroska_header(bad)


class GeneralInspectorTest(InspectorTestBase):
    def test_missing_empty_garbage_unsupported(self):
        self.assertEqual(
            inspect_video_file(self.root / "nope.mp4")["status"], "missing")
        empty = self.root / "empty.mp4"
        empty.write_bytes(b"")
        self.assertEqual(inspect_video_file(empty)["status"], "empty")
        garbage = self.root / "garbage.mkv"
        garbage.write_bytes(b"this is not a video file at all" * 4)
        self.assertEqual(inspect_video_file(garbage)["status"], "corrupt")
        gif = self.root / "anim.gif"
        gif.write_bytes(b"GIF89a" + b"\x00" * 20)
        self.assertEqual(inspect_video_file(gif)["status"],
                         "unsupported_format")

    def test_extension_mismatch(self):
        path = write_synthetic_avi(self.root / "real.avi")
        renamed = self.root / "fake.mp4"
        renamed.write_bytes(path.read_bytes())
        record = inspect_video_file(renamed)
        self.assertEqual(record["container"], "avi")
        self.assertEqual(record["status"], "ok")
        self.assertIn("extension_mismatch", record["flags"])
        mov = write_synthetic_mp4(self.root / "brand.mov")
        self.assertNotIn("extension_mismatch",
                         inspect_video_file(mov)["flags"])

    def test_hash_and_read_only(self):
        path = write_synthetic_mp4(self.root / "h.mp4")
        before = path.read_bytes()
        mtime = path.stat().st_mtime_ns
        record = inspect_video_file(path)
        self.assertEqual(record["sha256"], hashlib.sha256(before).hexdigest())
        self.assertIsNone(inspect_video_file(path,
                                             compute_hash=False)["sha256"])
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(path.stat().st_mtime_ns, mtime)


FFPROBE_SAMPLE = {
    "streams": [
        {"codec_type": "video", "codec_name": "h264", "width": 1920,
         "height": 1080, "avg_frame_rate": "30000/1001",
         "r_frame_rate": "30000/1001", "duration": "4.004",
         "side_data_list": [{"rotation": -90}]},
        {"codec_type": "audio", "codec_name": "aac"},
        {"codec_type": "video", "codec_name": "mjpeg",
         "disposition": {"attached_pic": 1}},
    ],
    "format": {"format_name": "mov,mp4,m4a,3gp,3g2,mj2",
               "duration": "4.010", "bit_rate": "800000"},
}


class BackendTest(InspectorTestBase):
    def test_parse_ffprobe_json(self):
        result = parse_ffprobe_json(FFPROBE_SAMPLE)
        self.assertEqual(result["container"], "mov")
        self.assertEqual(result["video_streams"], 1)
        self.assertEqual(result["audio_codec"], "aac")
        self.assertEqual(result["rotation"], 90)
        self.assertAlmostEqual(result["fps"], 29.97, places=2)
        self.assertEqual(result["fps_mode"], "constant")
        self.assertEqual(result["num_frames"], 120)
        self.assertTrue(result["frame_count_estimated"])
        self.assertEqual(result["bit_rate"], 800000.0)

    def test_parse_ffprobe_json_variable_rate_and_frames(self):
        data = {"streams": [{"codec_type": "video", "codec_name": "vp9",
                             "width": 10, "height": 8,
                             "avg_frame_rate": "20/1",
                             "r_frame_rate": "30/1", "nb_frames": "40"}],
                "format": {"format_name": "matroska,webm", "duration": "2"}}
        result = parse_ffprobe_json(data)
        self.assertEqual(result["fps_mode"], "variable")
        self.assertEqual(result["num_frames"], 40)
        self.assertFalse(result["frame_count_estimated"])

    def _flv(self):
        path = self.root / "clip.flv"
        path.write_bytes(b"FLV\x01\x05" + b"\x00" * 64)
        return path

    def test_no_backend_gives_dependency_missing(self):
        none = {"ffprobe": False, "cv2": False, "av": False}
        with mock.patch.object(video_inspector, "available_video_backends",
                               return_value=none):
            record = inspect_video_file(self._flv())
        self.assertEqual(record["status"], "dependency_missing")
        self.assertIn("ffprobe", record["error"])

    def test_backend_result_is_used(self):
        fake = mock.Mock(return_value=dict(parse_ffprobe_json(
            FFPROBE_SAMPLE)))
        only = {"ffprobe": True, "cv2": False, "av": False}
        with mock.patch.object(video_inspector, "available_video_backends",
                               return_value=only), \
                mock.patch.dict(video_inspector._PROBES, {"ffprobe": fake}):
            record = inspect_video_file(self._flv())
        fake.assert_called_once()
        self.assertEqual(record["status"], "ok")
        self.assertEqual(record["backend"], "ffprobe")
        self.assertEqual(record["container"], "flv")
        self.assertEqual(record["display_width"], 1080)
        self.assertIn("frame_count_estimated", record["flags"])

    def test_backend_failure_is_corrupt(self):
        fake = mock.Mock(side_effect=VideoFormatError("ffprobe failed: x"))
        only = {"ffprobe": True, "cv2": False, "av": False}
        with mock.patch.object(video_inspector, "available_video_backends",
                               return_value=only), \
                mock.patch.dict(video_inspector._PROBES, {"ffprobe": fake}):
            record = inspect_video_file(self._flv())
        self.assertEqual(record["status"], "corrupt")


if __name__ == "__main__":
    unittest.main()
