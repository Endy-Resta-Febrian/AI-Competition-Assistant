"""Exam cheating pipeline on synthetic data (no real competition data)."""
import contextlib
import io
import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from src.exam_cheating import clip, features, frames, model, pose, submission, videos
from src.exam_cheating.__main__ import folder, main

try:
    import cv2
except ImportError:
    cv2 = None

RNG = np.random.default_rng(0)


def make_pose(steps=64, look_away=(), missing=()):
    """One seated person; the nose moves sideways during ``look_away`` steps."""
    array = np.full((pose.NUM_FRAMES, 33, 5), np.nan, np.float32)
    array[:, :, 4] = 0
    array[:steps, :, 4] = 1
    base = np.full((33, 2), 0.5)
    base[[11, 12]] = [[0.4, 0.4], [0.6, 0.4]]
    base[[23, 24]] = [[0.42, 0.8], [0.58, 0.8]]
    base[[15, 16]] = [[0.4, 0.7], [0.6, 0.7]]
    base[0] = [0.5, 0.2]
    for i in range(steps):
        points = base + RNG.normal(0, 0.001, base.shape)
        points[0, 0] += 0.3 * (i in look_away)
        array[i, :, :2], array[i, :, 2], array[i, :, 3] = points, 0, 0.9
    array[list(missing), :, :4] = np.nan
    return array


class EventTest(unittest.TestCase):
    def test_events_far_apart_are_not_joined(self):
        # two looks of 1 s, 14 s apart, with nobody detected in between
        look = [*range(0, 4), *range(60, 64)]
        f = features.pose_features(make_pose(80, look, missing=range(4, 60)))
        self.assertEqual(f["kepala_menoleh>0.35_kali"], 2)
        self.assertEqual(f["kepala_menoleh>0.35_terlama_dtk"], 1.0)

    def test_a_short_miss_stays_inside_the_event(self):
        known = np.ones(12, bool)
        known[[4, 5]] = False
        active = np.zeros(12, bool)
        active[[2, 3, 6, 7]] = True
        self.assertEqual(features.events(active, known), (1, 6))
        known[:] = True         # seen and not active: two events
        self.assertEqual(features.events(active, known), (2, 2))
        self.assertEqual(features.events([False] * 5, [True] * 5), (0, 0))

    def test_nobody_detected(self):
        f = features.pose_features(make_pose(40, missing=range(40)))
        self.assertEqual(f, {"frame_terdeteksi": 0.0, "durasi_dtk": 10.0})


class VideoIndexTest(unittest.TestCase):
    def test_describe(self):
        root = Path("root")
        row = videos.describe(root / "cheat/subject_1/front_Looking_Around.MOV", root, "train")
        self.assertEqual((row["kelas"], row["subjek"], row["sudut"], row["aksi"]),
                         ("cheat", "subject_1", "front", "looking_around"))
        row = videos.describe(root / "video_001.mov", root, "test")
        self.assertEqual((row["kelas"], row["subjek"], row["sudut"], row["aksi"]), ("", "", "", ""))
        with self.assertRaises(ValueError):
            videos.describe(root / "video_001.mov", root, "train")
        self.assertEqual(videos.video_key("cheat\\s\\a.MOV"), "cheat/s/a.MOV")

    def test_extraction_resumes_and_records_failures(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, out = Path(tmp) / "in", Path(tmp) / "out"
            root.mkdir()
            for name in ("a.mp4", "b.mp4", "c.mp4"):
                (root / name).touch()
            calls = []

            def make(path):
                calls.append(path.name)
                if path.name == "b.mp4":
                    raise RuntimeError("broken")
                return np.zeros(3)

            for _ in range(2):
                rows = videos.extract_arrays(root, out, "test", make, "index.csv", say=lambda *_: None)
            self.assertEqual(calls, ["a.mp4", "b.mp4", "c.mp4", "b.mp4"])
            self.assertEqual([r["status"] for r in rows], ["ok", "gagal:RuntimeError", "ok"])
            self.assertEqual(len(pd.read_csv(out / "index.csv")), 3)


def make_or_fail(path):         # at module level, so that worker processes can import it
    if path.name == "b.mp4":
        raise RuntimeError("broken")
    return np.full(3, ord(path.name[0]))


class WorkersTest(unittest.TestCase):
    def test_several_processes_give_the_same_files_and_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "in"
            root.mkdir()
            for name in ("a.mp4", "b.mp4", "c.mp4", "d.mp4"):
                (root / name).touch()
            one, two = (videos.extract_arrays(root, Path(tmp) / str(n), "test", make_or_fail, "index.csv",
                                              say=lambda *_: None, workers=n) for n in (1, 2))
            self.assertEqual(one, two)
            self.assertEqual([r["status"] for r in two], ["ok", "gagal:RuntimeError", "ok", "ok"])
            self.assertEqual(np.load(Path(tmp) / "2" / "d.npy").tolist(), [ord("d")] * 3)
            self.assertEqual((Path(tmp) / "1/index.csv").read_text(), (Path(tmp) / "2/index.csv").read_text())


def write_video(path, frames, rate=30, keep=lambda i: True):
    import av
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=rate)
        stream.width, stream.height, stream.pix_fmt = 320, 180, "yuv420p"
        for i in filter(keep, range(frames)):
            picture = np.full((180, 320, 3), 40, np.uint8)
            picture[:, i % 300:i % 300 + 20] = 200, 80, i % 256
            frame = av.VideoFrame.from_ndarray(picture, "rgb24")
            frame.pts = i
            container.mux(stream.encode(frame))
        container.mux(stream.encode())


def videos_rotation(path):
    from src.video.video_inspector import inspect_video_file
    return inspect_video_file(path, compute_hash=False)["rotation"]


@unittest.skipIf(cv2 is None, "needs OpenCV")
class DecodeOnceTest(unittest.TestCase):
    """The pose step saves the frames that the frames step would decode."""

    def read(self, **options):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "clip.mov"
            write_video(path, **options)
            poses, even = pose.read_video(path, (frames.NUM_FRAMES, frames.SIZE))
            return poses, even, frames.read_frames(path)

    def test_same_pixels_as_the_frames_step(self):
        # 16 s puts targets exactly on a frame; 25 s goes on after the last pose frame
        for count, poses in ((480, 60), (750, pose.NUM_FRAMES), (37, 5)):
            read, even, expected = self.read(frames=count)
            self.assertEqual(len(read), poses)
            np.testing.assert_array_equal(even, expected)

    def test_a_turned_video(self):
        for automatic in (0, 1):        # OpenCV versions differ in what they do by default
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "clip.mov"
                write_video(path, 60)
                content = path.read_bytes()
                start = content.index(b"tkhd") + 4 + 40         # the matrix of the picture track
                turned = struct.pack(">9i", 0, 1 << 16, 0, -(1 << 16), 0, 0, 0, 0, 1 << 30)
                path.write_bytes(content[:start] + turned + content[start + 36:])
                expected = frames.read_frames(path)

                def opened(name, make=cv2.VideoCapture):
                    capture = make(name)
                    capture.set(cv2.CAP_PROP_ORIENTATION_AUTO, automatic)
                    return capture

                with mock.patch.object(cv2, "VideoCapture", opened):
                    poses, even = pose.read_video(path, (frames.NUM_FRAMES, frames.SIZE))
                self.assertEqual(videos_rotation(path), 90)
                self.assertEqual(poses[0].shape, (1137, 640, 3))        # upright, 180 x 320
                np.testing.assert_array_equal(even, expected)

    def test_a_gap_in_time_is_left_to_the_frames_step(self):
        _, even, expected = self.read(frames=480, keep=lambda i: not 100 < i < 200)
        self.assertIsNone(even)
        self.assertEqual(len(expected), frames.NUM_FRAMES)


def write_sequence(folder, count=30):
    """Pictures 01.jpg, 02.jpg, ...; the brightness of a picture is 8 times its number."""
    from PIL import Image
    folder.mkdir(parents=True)
    for i in range(1, count + 1):
        Image.new("RGB", (64, 48), (8 * i,) * 3).save(folder / f"{i:02d}.jpg", quality=95)


class SequenceTest(unittest.TestCase):
    """Test clips that are folders of numbered pictures."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "test"
        for name in ("test_seq_00002", "test_seq_00001", "seq.v3"):
            write_sequence(self.root / name)

    def test_folders_are_clips(self):
        (self.root / "cover.jpg").touch()       # a picture in the root is not a clip
        clips = videos.list_videos(self.root)
        self.assertEqual([c.name for c in clips], ["seq.v3", "test_seq_00001", "test_seq_00002"])
        self.assertEqual([videos.array_name(c, self.root) for c in clips],
                         ["seq.v3.npy", "test_seq_00001.npy", "test_seq_00002.npy"])
        row = videos.describe(clips[1], self.root, "test")
        self.assertEqual((row["video"], row["sudut"], row["jenis"]), ("test_seq_00001", "", "sequence"))
        (self.root / "seq.v3" / "clip.mp4").touch()     # videos win over pictures
        self.assertEqual([c.name for c in videos.list_videos(self.root)], ["clip.mp4"])

    def test_pictures_in_number_order(self):
        folder = self.root / "mixed"
        folder.mkdir()
        for name in ("10.jpg", "2.jpg", "1.jpg", "Thumbs.db", "frame_3.PNG"):
            (folder / name).touch()
        self.assertEqual([p.name for p in videos.pictures(folder)], ["1.jpg", "2.jpg", "10.jpg", "frame_3.PNG"])

    def test_frames_are_spread_over_the_sequence(self):
        array = frames.read_frames(self.root / "test_seq_00001")
        self.assertEqual((array.shape, array.dtype), ((16, *frames.SIZE, 3), np.uint8))
        shown = np.round(array.mean(axis=(1, 2, 3)) / 8).astype(int) - 1
        self.assertEqual(shown.tolist(), videos.spread(30, 16))

    @unittest.skipIf(cv2 is None, "needs OpenCV")
    def test_pose_reads_every_picture(self):
        read = pose.read_frames(self.root / "test_seq_00001")
        self.assertEqual([round(f.mean() / 8) for f in read], list(range(1, 31)))
        write_sequence(self.root / "long", 100)
        self.assertEqual(len(pose.read_frames(self.root / "long")), pose.NUM_FRAMES)
        (self.root / "seq.v3" / "05.jpg").write_bytes(b"broken")
        with self.assertRaisesRegex(RuntimeError, "05.jpg"):
            pose.read_frames(self.root / "seq.v3")

    def test_features_by_clip_ignore_the_frame_rate(self):
        # the same movement (looking away in the second quarter), as 64 and as 32 steps
        long = features.pose_features(make_pose(64, range(16, 32)), by_clip=True)
        short = features.pose_features(make_pose(32, range(8, 16)), by_clip=True)
        self.assertEqual(set(long), set(short))
        self.assertNotIn("durasi_dtk", long)
        for f in (long, short):
            self.assertEqual((f["kepala_menoleh>0.35_kali"], f["kepala_menoleh>0.35_terlama_dtk"]), (1, 0.25))
        self.assertAlmostEqual(long["kecepatan_hidung_maks"], short["kecepatan_hidung_maks"], delta=0.5)


class SubmissionTest(unittest.TestCase):
    VIDEOS = ["x/v1.mov", "x/v2.mov", "y/v3.mov"]
    LABELS = ["cheat", "normal", "cheat"]

    def sample(self, text):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "sample.csv"
        path.write_text(text, encoding="utf-8")
        return path

    def test_follows_the_sample(self):
        for ids in (["v3", "v1"], ["v3.mov", "v1.mov"], ["y/v3.mov", "x/v1.mov"], ["y\\v3", "x\\v1"]):
            path = self.sample("id,target\n" + "".join(f"{i},0\n" for i in ids))
            table = submission.build(self.VIDEOS, self.LABELS, path, {"cheat": "1", "normal": "0"})
            self.assertEqual(list(table.columns), ["id", "target"])
            self.assertEqual(table["id"].tolist(), ids)
            self.assertEqual(table["target"].tolist(), ["1", "1"])

    def test_refuses_to_guess(self):
        with self.assertRaisesRegex(ValueError, "--labels"):
            submission.build(self.VIDEOS, self.LABELS, self.sample("id,target\nv1,0\n"))
        with self.assertRaisesRegex(ValueError, "match no video"):
            submission.build(self.VIDEOS, self.LABELS, self.sample("id,target\nv9,cheat\n"))
        with self.assertRaisesRegex(ValueError, "uniquely"):
            submission.build(["x/v1.mov", "y/v1.mov"], ["cheat", "normal"], self.sample("id,target\nv1,cheat\n"))
        with self.assertRaises(ValueError):
            submission.parse_labels("cheat=1")

    def test_without_a_sample(self):
        table = submission.build(self.VIDEOS, self.LABELS)
        self.assertEqual(table.values.tolist(), [["v1.mov", "cheat"], ["v2.mov", "normal"], ["v3.mov", "cheat"]])


class PipelineTest(unittest.TestCase):
    """Train and predict from extracted arrays; cheaters look away, others do not."""

    def write(self, work, split, names):
        folders = {k: work / (v if split == "train" else f"{v}_test") for k, v in
                   {"frames": "exam_frames", "pose": "exam_pose_rapat", "clip": "exam_clip"}.items()}
        rows, vectors = [], []
        for name, cheat in names:
            path = Path("r") / name
            row = {**videos.describe(path, "r", split), "status": "ok", "file_npy": videos.array_name(path, "r")}
            look = RNG.choice(60, 12, replace=False) if cheat else ()
            for key, array in (("frames", RNG.integers(0, 255, (16, 18, 32, 3), np.uint8)),
                               ("pose", make_pose(60, set(look)))):
                folders[key].mkdir(parents=True, exist_ok=True)
                np.save(folders[key] / row["file_npy"], array)
            rows.append(row)
            vectors.append(RNG.normal(size=(16, 24)).astype(np.float16))
        videos.write_index(folders["frames"] / frames.INDEX, rows)
        videos.write_index(folders["pose"] / pose.INDEX, [{**r, "tingkat_deteksi": "1.0"} for r in rows],
                           ("tingkat_deteksi",))
        folders["clip"].mkdir(parents=True)
        # as written on Windows by the first version of the script
        table = pd.DataFrame(rows)
        table["video"] = table["video"].str.replace("/", "\\")
        table.to_csv(folders["clip"] / clip.INDEX, index=False)
        np.savez(folders["clip"] / clip.EMBEDDINGS, frames=np.stack(vectors), video=table["video"].to_numpy(object))
        return folders

    def run_main(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main([str(a) for a in args])
        return code, out.getvalue() + err.getvalue()

    def test_train_and_predict(self):
        with tempfile.TemporaryDirectory() as tmp:
            work, run = Path(tmp) / "work", Path(tmp) / "run"
            self.write(work, "train", [(f"{label}/subject_{s}/{view}_act.mov", label == "cheat")
                                       for label in ("cheat", "normal") for s in range(8) for view in ("front", "side")])
            with mock.patch.object(model, "REPEATS", 1):
                code, text = self.run_main("--work", work, "train", "--output", run)
            self.assertEqual(code, 0, text)
            meta = json.loads((run / "model.json").read_text(encoding="utf-8"))
            self.assertEqual(len(meta["candidates"]), 10)
            self.assertFalse(any("act" in c for c in meta["columns"]))
            best = max(c["score"] for c in meta["candidates"])
            self.assertGreater(best, 0.85, text)
            self.assertEqual(self.run_main("--work", work, "train", "--output", run)[0], 2)

            truth = [("a1.mov", True), ("a2.mov", False), ("a3.mov", True), ("a4.mov", False)]
            folders = self.write(work, "test", truth)
            index = pd.read_csv(folders["pose"] / pose.INDEX, keep_default_na=False)
            index.loc[3, ["status", "file_npy"]] = ["gagal:RuntimeError", ""]
            index.to_csv(folders["pose"] / pose.INDEX, index=False)
            sample = Path(tmp) / "sample.csv"
            sample.write_text("video,label\na4,0\na3,0\na2,0\na1,0\n", encoding="utf-8")
            target = Path(tmp) / "submission.csv"
            command = ("--work", work, "predict", "--model", run, "--output", target, "--sample", sample,
                       "--labels", "cheat=1,normal=0")
            code, text = self.run_main(*command)
            self.assertEqual(code, 0, text)
            if "pose" in meta["blocks"]:
                self.assertIn("1 of 4 videos have no pose features", text)
            table = pd.read_csv(target)
            self.assertEqual(table["video"].tolist(), ["a4", "a3", "a2", "a1"])
            self.assertEqual(table["label"].tolist()[1:], [1, 0, 1])
            self.assertEqual(self.run_main(*command)[0], 2)         # never overwrites

    def test_a_set_with_another_name_is_found(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / "video_frames").mkdir()                             # not a pose set, so not used
            self.assertEqual(folder(work, "frames", "train").name, "exam_frames")
            (work / "older_pose_rapat").mkdir()
            self.assertEqual([folder(work, "pose", "test").name, folder(work, "frames", "train").name],
                             ["older_pose_rapat_test", "older_frames"])
            (work / "other_pose_rapat_test").mkdir()                    # two sets: do not guess
            self.assertEqual(folder(work, "clip", "train").name, "exam_clip")
            (work / "other_pose_rapat_test").rmdir()
            (work / "exam_frames").mkdir()
            self.assertEqual(folder(work, "pose", "train").name, "exam_pose_rapat")

    def test_sequences(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            work = tmp / "work"
            self.write(work, "train", [(f"{label}/subject_{s}/{view}_act.mov", label == "cheat")
                                       for label in ("cheat", "normal") for s in range(8) for view in ("front", "side")])
            for name in ("test_seq_00001", "test_seq_00002", "test_seq_00003"):
                write_sequence(tmp / "test" / name)
            code, text = self.run_main("--work", work, "frames", "--split", "test", "--root", tmp / "test")
            self.assertEqual(code, 0, text)
            rows = [videos.describe(tmp / "test" / n, tmp / "test", "test") for n in
                    ("test_seq_00001", "test_seq_00002", "test_seq_00003")]
            folder = work / "exam_pose_rapat_test"
            folder.mkdir()
            for row, look in zip(rows, (range(5, 12), (), range(20, 26))):
                row.update(status="ok", file_npy=row["video"] + ".npy")
                np.save(folder / row["file_npy"], make_pose(30, look))
            videos.write_index(folder / pose.INDEX, rows)
            sample = tmp / "sample.csv"
            sample.write_text("id,label\n" + "".join(f"test_seq_0000{i},0\n" for i in (1, 2, 3)), encoding="utf-8")
            predict = ("--output", tmp / "out.csv", "--sample", sample, "--labels", "cheat=1,normal=0")

            # only the pose block, so the test does not depend on which block wins
            (work / "exam_frames").rename(tmp / "aside")
            (work / "exam_clip").rename(tmp / "aside2")
            with mock.patch.object(model, "REPEATS", 1):
                self.assertEqual(self.run_main("--work", work, "train", "--output", tmp / "seconds")[0], 0)
                code, text = self.run_main("--work", work, "train", "--output", tmp / "clip", "--for-sequences")
            self.assertEqual(code, 0, text)
            code, text = self.run_main("--work", work, "predict", "--model", tmp / "seconds", *predict)
            self.assertEqual(code, 2)
            self.assertIn("--for-sequences", text)
            self.assertFalse((tmp / "out.csv").exists())

            meta = json.loads((tmp / "clip" / "model.json").read_text(encoding="utf-8"))
            self.assertTrue(meta["by_clip"])
            self.assertNotIn("view:side", meta["columns"])
            code, text = self.run_main("--work", work, "predict", "--model", tmp / "clip", *predict)
            self.assertEqual(code, 0, text)
            self.assertIn("outside the usual training range", text)
            self.assertNotIn("camera view", text)
            table = pd.read_csv(tmp / "out.csv")
            self.assertEqual(list(table.columns), ["id", "label"])
            self.assertEqual(table["label"].tolist(), [1, 0, 1])

    def test_a_subject_is_never_on_both_sides(self):
        subjects = np.repeat([f"s{i}" for i in range(11)], 4)
        seen = []
        for train, valid in model.subject_folds(subjects, 0):
            self.assertFalse(set(subjects[train]) & set(subjects[valid]))
            seen += valid.tolist()
        self.assertEqual(sorted(seen), list(range(44)))


if __name__ == "__main__":
    unittest.main()
