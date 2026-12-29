"""src/run_log: the log of runs, the table, the check and the error report."""
import json
import os
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path
from unittest import mock

from src.run_log import check, errors, report, results, store, table, tracker
from src.run_log.__main__ import main as cli

ROOT = Path(__file__).resolve().parents[1]


class Case(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name).resolve()
        self.log = self.dir / "log"
        env = mock.patch.dict(os.environ, {"AICA_RUN_LOG": str(self.log)})
        env.start()
        self.addCleanup(env.stop)
        printed = mock.patch("builtins.print")
        self.print = printed.start()
        self.addCleanup(printed.stop)

    def sheet(self, name="Percobaan"):
        from openpyxl import load_workbook
        book = load_workbook(self.log / "percobaan.xlsx")
        rows = list(book[name].iter_rows(values_only=True))
        book.close()
        return [dict(zip(rows[0], r)) for r in rows[1:]]

    def write(self, name, data):
        path = self.dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(data if isinstance(data, str) else json.dumps(data), encoding="utf-8")
        return path


def program(work):
    """A command line like the ones of the project: it catches its errors and returns 2."""
    import argparse

    def main(argv=None):
        p = argparse.ArgumentParser()
        p.add_argument("--output")
        p.add_argument("--run")
        p.add_argument("--train")
        p.add_argument("--hub-token")
        p.add_argument("--seed", type=int, default=42)
        a = p.parse_args(argv)
        try:
            return work(a)
        except ValueError as error:
            sys.stderr.write(f"ERROR: {error}\n")
            return 2
    return main


FOLDS = {"out_of_fold": {"macro_f1": 0.61, "accuracy": 0.7}, "out_of_fold_tuned": {"macro_f1": 0.64, "accuracy": 0.69}}


class TrackerTests(Case):
    def run_quiet(self, main, *arguments):
        with mock.patch("sys.stderr"):
            return tracker.run("src.demo", main, list(arguments))

    def train(self):
        return self.run_quiet(program(lambda a: self.write("r1/report.json", FOLDS) and 0),
                              "--output", str(self.dir / "r1"), "--train", "=data.csv")

    def test_a_training_gets_its_score_and_all_settings(self):
        self.assertEqual(self.train(), 0)
        record = store.get(1)
        self.assertEqual(record["status"], store.DONE)
        self.assertEqual(record["score"], {"metric": "macro_f1", "value": 0.64, "others": {"accuracy": 0.69}})
        self.assertEqual(record["settings"]["seed"], 42)            # a default that was not typed
        row, = self.sheet()
        self.assertEqual((row["Skor validasi"], row["Seed"], row["Data"]), (0.64, 42, "=data.csv"))

    def test_a_submission_gets_the_score_of_its_model(self):
        self.train()
        out = self.dir / "sub.csv"
        self.run_quiet(program(lambda a: self.write("sub.csv", "id,label\n1,a\n2,b\n") and 0),
                       "--output", str(out), "--run", str(self.dir / "r1"))
        row = self.sheet()[1]
        self.assertEqual((row["Submission"], row["Baris"], row["Skor validasi"]), (str(out), 2, 0.64))

    def test_a_result_from_an_earlier_run_is_not_counted_again(self):
        old = self.write("r1/report.json", FOLDS)
        os.utime(old, (time.time() - 60,) * 2)
        self.run_quiet(program(lambda a: 0), "--output", str(old.parent))
        self.assertEqual(store.load(), [])

    def test_a_caught_error_keeps_its_traceback_but_not_the_value(self):
        def work(a):
            person = "Budi Santoso"
            raise ValueError(f"cannot read {person}")
        self.assertEqual(self.run_quiet(program(work), "--train", "x.csv"), 2)
        text = (self.log / "laporan_error.txt").read_text(encoding="utf-8-sig")
        self.assertIn("raise ValueError(f\"cannot read {person}\")", text)
        self.assertNotIn("Santoso", text)
        self.assertEqual(self.sheet("Gagal")[0]["Status"], store.FAILED)

    def test_an_uncaught_error_is_logged_and_still_raised(self):
        def work(a):
            raise KeyError(" ".join(["nilai", "rahasia"]))
        with self.assertRaises(KeyError):
            self.run_quiet(program(work))
        self.assertNotIn("nilai rahasia", report.write().read_text(encoding="utf-8-sig"))

    def test_a_typing_mistake_is_explained(self):
        with self.assertRaises(SystemExit):
            self.run_quiet(program(lambda a: 0), "--seed", "x")
        self.assertEqual(store.get(1)["error"], "Perintah salah ketik: argument --seed: invalid int value: 'x'")

    def test_ctrl_c_is_not_an_error(self):
        def work(a):
            raise KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            self.run_quiet(program(work))
        self.assertEqual(store.get(1)["status"], store.STOPPED)

    def test_passwords_are_not_stored(self):
        self.run_quiet(program(lambda a: 2), "--hub-token", "abc123secret")
        self.assertNotIn("abc123secret", (self.log / "runs" / "0001.json").read_text(encoding="utf-8"))

    def test_the_command_is_untouched_when_the_log_cannot_be_written(self):
        self.write("log", "a file where the folder should be")
        self.assertEqual(self.train(), 0)

    def test_the_log_can_be_switched_off(self):
        with mock.patch.dict(os.environ, {"AICA_RUN_LOG": "off"}):
            self.assertEqual(self.train(), 0)
        self.assertFalse(self.log.exists())

    def test_tests_do_not_write_into_the_real_log(self):
        with mock.patch.dict(os.environ):
            del os.environ["AICA_RUN_LOG"]
            for runner in ("unittest.__main__", "pytest.__main__"):
                with mock.patch.object(sys.modules["__main__"], "__spec__", mock.Mock()) as spec:
                    spec.name = runner
                    self.assertIsNone(store.folder())
            with mock.patch.object(sys.modules["__main__"], "__spec__", None):
                self.assertEqual(store.folder(), ROOT / "logs" / "run_log")

    def test_everything_is_put_back_afterwards(self):
        import argparse
        before = sys.stderr, argparse.ArgumentParser.parse_args
        self.train()
        self.assertEqual((sys.stderr, argparse.ArgumentParser.parse_args), before)

    def test_result_object_of_a_terminal_command(self):
        class Final:
            metrics, selected_model_name = {"mae": 3.0, "rmse": 4.5, "sample_count": 9}, "ridge"
        tracker.call("/regression", r"D:\it's\a.csv --target harga", Final)
        row, = self.sheet()
        self.assertEqual((row["Metrik"], row["Skor validasi"], row["Model"]), ("rmse", 4.5, "ridge"))


class DeadProgramTests(Case):
    def child(self, code):
        body = textwrap.dedent(f"""
            import os, sys, time, faulthandler
            from src.run_log import tracker
            def main(argv):
                {code}
            tracker.run("src.demo", main, [])
        """)
        return subprocess.Popen([sys.executable, "-c", body], cwd=ROOT, stdout=subprocess.PIPE,
                                stderr=subprocess.DEVNULL, text=True)

    def test_a_killed_program_is_found_and_a_running_one_is_left_alone(self):
        child = self.child("print('ready', flush=True); time.sleep(60)")
        self.assertEqual(child.stdout.readline().strip(), "ready")
        self.assertEqual(store.load()[0]["status"], store.RUNNING)
        self.assertIsNone(child.poll())                     # looking must not end it
        child.kill()
        child.communicate()
        self.assertEqual(store.load()[0]["status"], store.KILLED)

    def test_a_crash_inside_a_library_leaves_its_place(self):
        self.child("faulthandler._read_null()").communicate()
        record, = store.load()
        self.assertEqual(record["status"], store.KILLED)
        self.assertIn("in main", record["error"])
        self.assertFalse(store.crash_path(1).exists())


class ErrorTextTests(Case):
    def message(self, error, words=()):
        try:
            raise error
        except Exception as caught:
            return errors.safe_message(caught, words)

    def test_values_quoted_by_libraries_are_hidden(self):
        shown = self.message(ValueError("could not convert string to float: 'Budi Santoso'"))
        self.assertEqual(shown, "could not convert string to float: '<12 huruf>'")
        self.assertNotIn("Aman", self.message(ValueError("unseen labels: ['Aman', 'Rusuh']")))

    def test_useful_parts_stay(self):
        self.assertIn("No module named 'torch'", self.message(ModuleNotFoundError("No module named 'torch'")))
        oom = "CUDA out of memory. Tried to allocate 2.00 GiB. GPU 0 has a total capacity of 6.00 GiB"
        self.assertEqual(self.message(RuntimeError(oom)), oom)
        self.assertIn("'harga'", self.message(KeyError("harga"), {"harga"}))

    def test_a_file_name_is_hidden_unless_it_was_typed(self):
        error = FileNotFoundError(2, "No such file", os.path.join("D:", "x", "pasien_7.jpg"))
        self.assertEqual(self.message(error), "[2] No such file: <file.jpg>")
        self.assertIn("pasien_7.jpg", self.message(error, {error.filename}))

    def test_own_messages_name_the_variable(self):
        from src.vision.fold_finetune import submission_table
        sample = self.write("sample.csv", "id,label\nbudi_7,\n")
        try:
            submission_table(["a.jpg"], ["x"], sample)
        except ValueError as error:
            self.assertEqual(errors.safe_message(error), "No single test image for sample id <name>")
        else:
            self.fail("no error")

    def test_secrets_home_and_mail(self):
        with mock.patch.dict(os.environ, {"MY_API_KEY": "zzz-very-secret"}):
            text = errors.scrub(f"zzz-very-secret a@b.com hf_{'a' * 34} {Path.home() / 'x'} --token abc")
        self.assertEqual(text, f"<rahasia> <email> <rahasia> ~{os.sep}x --token <rahasia>")


class ResultTests(Case):
    def test_layouts_of_the_project(self):
        cases = {
            "report.json": [
                ({"macro_f1_choice_on_other_folds": 0.5, "out_of_fold": {"macro_f1": 0.6, "accuracy": 0.7}}, "macro_f1", 0.5),
                ({"out_of_fold": {"pq": 0.3}, "out_of_fold_with_limits": {"pq": 0.4}}, "pq", 0.4),
                ({"metric": "f1", "constant_answer_score": 0.4, "candidates": [{"score": 0.8, "accuracy": 0.9}]}, "f1", 0.8),
                ({"validation": {"new_machine": {"accuracy_at_2": 0.2}}}, "accuracy_at_2 (new_machine)", 0.2),
                ({"config": {"metric": "accuracy"}, "model": {"accuracy": 0.7, "macro_f1": 0.3}, "majority": {}}, "accuracy", 0.7)],
            "model.json": [({"metric": "f1", "features": "pose", "model": "logistic", "always_cheat_score": 0.6,
                             "candidates": [{"features": "pose", "model": "logistic", "score": 0.7, "tuned": 0.72,
                                             "accuracy": 0.8}]}, "f1", 0.72)],
            "valid_report.json": [({"metrics": {"macro_f1_tuned": 0.6, "macro_f1_tuned_half_split": 0.59}},
                                   "macro_f1_tuned_half_split", 0.59)],
            "pipeline_report.json": [
                ({"config": {"metrics": ["macro_f1"]}, "evaluation": {"metrics": {"accuracy": 1, "macro_f1": 0.9}}}, "macro_f1", 0.9),
                ({"config": {"primary_metric": "accuracy"}, "recommendation": {"recommended": {"name": "b"}},
                  "candidates": [{"name": "a", "metrics": {"accuracy": 1}}, {"name": "b", "metrics": {"accuracy": 0.8}}]},
                 "accuracy", 0.8)],
            "validation_summary.json": [({"metrics": {"rmse": 2.0, "r2": 0.5}, "primary": {"name": "r2"}}, "r2", 0.5)],
        }
        for name, layouts in cases.items():
            for data, metric, value in layouts:
                with self.subTest(name=name, metric=metric):
                    found = results.read_score(self.write(name, data))
                    self.assertEqual((found["metric"], found["value"]), (metric, value))

    def test_an_unknown_file_gives_no_score(self):
        self.assertIsNone(results.read_score(self.write("report.json", {"x": 1})))
        self.assertIsNone(results.read_score(self.write("report.json", "not json")))


class CheckTests(Case):
    def rows(self, folder, **options):
        return [(r["status"], r["detail"]) for r in check.data_rows(folder, **options)]

    def test_data_problems_are_counted_without_names(self):
        from PIL import Image
        (self.dir / "data").mkdir()
        Image.new("RGB", (4, 4)).save(self.dir / "data" / "ok.png")
        self.write("data/pasien_rusak.jpg", "this is no picture")
        self.write("data/kosong.csv", "")
        self.write("data/titik.csv", "nama;umur\na;1\n")
        (self.dir / "data" / "lama.csv").write_bytes("nama,kota\né,x\n".encode("cp1252"))
        found = self.rows(self.dir / "data")
        text = str(found)
        for part in ("5 file", "2 gambar, 3 CSV/TSV", "1 file berukuran 0 byte", "1 dari 2 gambar contoh rusak",
                     "titik koma", "bukan UTF-8"):
            self.assertIn(part, text)
        for name in ("pasien", "nama", "umur", "kota"):
            self.assertNotIn(name, text)

    def test_missing_and_empty_folders_fail(self):
        self.assertEqual(self.rows(self.dir / "none")[0][0], check.FAIL)
        self.assertEqual(self.rows(self.dir)[0][0], check.FAIL)

    def test_a_table_larger_than_the_memory(self):
        self.write("data/a.csv", "a,b\n" * 1000)
        self.assertIn("RAM", str(self.rows(self.dir / "data", free_ram=1e-6)))

    def fake(self, out="", err="", code=0):
        return lambda command, timeout: subprocess.CompletedProcess(command, code, out, err)

    def test_gpu(self):
        free = check.gpu_row(self.fake("RTX 4050, 6144, 5900, 560.1\n"))
        busy = check.gpu_row(self.fake("RTX 4050, 6144, 900, 560.1\n"))
        self.assertEqual((free["status"], busy["status"]), (check.OK, check.WARN))
        self.assertIn("lms unload", busy["detail"])
        self.assertEqual(check.gpu_row(self.fake("", "x", 9))["status"], check.WARN)

    def test_torch(self):
        gpu, none = check.row(check.OK, "GPU", "RTX"), check.gpu_row(self.fake())
        cpu = self.fake('{"version": "2.14.1+cpu", "cuda": false}')
        self.assertEqual(check.torch_row(gpu, cpu)["status"], check.FAIL)
        self.assertEqual(check.torch_row(none, cpu)["status"], check.OK)
        self.assertEqual(check.torch_row(gpu, self.fake('x\n{"version": "2", "cuda": true}'))["status"], check.OK)
        broken = check.torch_row(gpu, self.fake("", "OSError: [WinError 126] torch_cuda.dll", 1))
        self.assertIn("WinError 126", broken["detail"])

    def test_packages(self):
        def version(name):
            if name == "pandas":
                raise check.metadata.PackageNotFoundError(name)
            return "0.0.1"
        missing, other = check.package_rows(("requirements.txt",), version)
        self.assertIn("pandas", missing["detail"])
        self.assertIn("numpy 0.0.1", other["detail"])

    def test_the_command_writes_the_report(self):
        with mock.patch.object(check, "torch_row", lambda gpu: check.row(check.OK, "PyTorch", "x")):
            code = cli(["check", "--data", str(self.dir / "folder_pasien")])
        self.assertEqual(code, 2)
        text = (self.log / "laporan_error.txt").read_text(encoding="utf-8-sig")
        self.assertIn("[GAGAL] Data 1: folder tidak ditemukan", text)
        self.assertNotIn("folder_pasien", text)


class CommandTests(Case):
    def test_leaderboard_score_and_note_reach_the_table(self):
        with mock.patch("sys.stderr"):
            tracker.run("src.demo", program(lambda a: self.write("r/report.json", FOLDS) and 0),
                        ["--output", str(self.dir / "r")])
        self.assertEqual(cli(["score", "1", "0.58", "--private", "0.57"]), 0)
        self.assertEqual(cli(["note", "1", "fold", "sama"]), 0)
        row, = self.sheet()
        self.assertEqual((row["LB publik"], row["LB privat"], row["Catatan"]), (0.58, 0.57, "fold sama"))
        self.assertIn("0.5800", table.text(store.load()))

    def test_an_unknown_number(self):
        with mock.patch("sys.stderr"):
            self.assertEqual(cli(["score", "9", "0.5"]), 2)

    def test_a_table_that_is_open_in_excel(self):
        table.write([])
        with mock.patch.object(table.os, "replace", side_effect=PermissionError):
            self.assertIn("terbuka di Excel", table.write([]))
        self.assertEqual([p.name for p in self.log.iterdir()], ["percobaan.xlsx"])

    def test_every_training_command_is_logged(self):
        for name in ("vision/fold_finetune", "vision/panoptic_finetune", "vision/classification_baseline",
                     "vision/zero_shot_pairs", "nlp/fold_finetune", "nlp/few_shot_cipher", "nlp/text_pipeline",
                     "audio/audio_pipeline", "video/video_pipeline", "multimodal/multimodal_pipeline",
                     "pretrained/__main__", "exam_cheating/__main__", "task_intelligence/__main__",
                     "shared_training/__main__"):
            self.assertIn("tracker.run(", (ROOT / "src" / f"{name}.py").read_text(encoding="utf-8"), name)


if __name__ == "__main__":
    unittest.main()
