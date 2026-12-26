"""Record a command: what was asked, how it ended, its score and its submission.

``sys.exit(run("src.x", main))`` behaves like ``sys.exit(main())``. A problem
in the log itself is printed and never stops or changes the command.
"""
import argparse
import faulthandler
import functools
import os
import re
import shlex
import sys
import time
from datetime import datetime

from src.run_log import store

ARGPARSE_ERROR = re.compile(r"error: (.+)")


class _Stderr:
    """Passes everything on, and remembers the exception that was being handled when a line was written.

    The commands catch their errors and print "ERROR: ..."; this keeps the
    traceback that such a line loses.
    """

    def __init__(self, stream):
        self._stream, self.error, self.usage = stream, None, None

    def write(self, text):
        if text.strip():
            self.error = sys.exc_info()[1]
            found = ARGPARSE_ERROR.search(text)
            self.usage = found[1].strip() if found else self.usage
        return self._stream.write(text)

    def __getattr__(self, name):
        return getattr(self._stream, name)


def _quietly(function):
    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except Exception as problem:            # the log must never cost a training run
            print(f"[run_log] catatan tidak tersimpan: {type(problem).__name__}: {problem}")
            return None
    return wrapper


def _plain(value):
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return str(value)


def _peak_vram():
    """Most GPU memory PyTorch used, in GB. Never imports PyTorch by itself."""
    torch = sys.modules.get("torch")
    if torch is None or not torch.cuda.is_available() or not torch.cuda.is_initialized():
        return None
    return round(torch.cuda.max_memory_allocated() / 1024 ** 3, 2) or None


class Track:
    """Context manager around one command."""

    def __init__(self, command, arguments, settings=None):
        self.command, self.arguments = command, [str(a) for a in arguments]
        self.settings, self.result, self.code = dict(settings or {}), None, 0
        self.number = self.crash = None

    def __enter__(self):
        self.began = time.time()
        self._start()
        self.stderr = sys.stderr = _Stderr(sys.stderr)
        self.parse_args = argparse.ArgumentParser.parse_args

        # The parsed options include the defaults, so every command logs its full settings the same way.
        def parse_args(parser, args=None, namespace=None):
            parsed = self.parse_args(parser, args, namespace)
            if not self.settings:
                self.settings = {k: _plain(v) for k, v in vars(parsed).items() if not callable(v)}
            return parsed
        argparse.ArgumentParser.parse_args = parse_args
        return self

    def __exit__(self, kind, error, trace):
        sys.stderr, argparse.ArgumentParser.parse_args = self.stderr._stream, self.parse_args
        self._finish(error)
        self.stderr.error = None
        return False

    @_quietly
    def _start(self):
        if store.folder() is None:
            return
        from src.experiment_management.environment import git_state
        from src.run_log.errors import scrub_arguments
        self.record = {"status": store.RUNNING, "started": datetime.now().isoformat(timespec="seconds"),
                       "command": self.command, "arguments": scrub_arguments(self.arguments),
                       "pid": os.getpid(), "git": git_state(store.ROOT)}
        self.number = store.create(self.record)
        self.record["id"] = self.number
        if not faulthandler.is_enabled():
            self.crash = store.crash_path(self.number).open("w", encoding="utf-8")
            faulthandler.enable(self.crash)     # writes the place of a crash inside a library

    @_quietly
    def _finish(self, error):
        if self.number is None:
            return
        if self.crash:
            faulthandler.disable()
            self.crash.close()
            store.crash_path(self.number).unlink(missing_ok=True)
        code = self.code
        if isinstance(error, SystemExit):
            code, error = error.code, None
            if self.stderr.usage:
                self.stderr.error = None        # argparse has explained it better than its own traceback
        self.record.update(finished=datetime.now().isoformat(timespec="seconds"),
                           seconds=round(time.time() - self.began, 1), settings=self.settings, vram_gb=_peak_vram())
        if isinstance(error, KeyboardInterrupt) or code == 130:
            self.record["status"] = store.STOPPED
        elif error is not None or code not in (0, None):
            self.record.update(status=store.FAILED, error=self._describe(error or self.stderr.error, code))
        else:
            self._succeed()
            if not self.record["score"] and not self.record["submission"]:
                store.drop(self.number)         # a look at the data, not an experiment
                return
        store.save(self._scrubbed())
        self._tell()

    def _scrubbed(self):
        from src.run_log.errors import SECRET_NAME
        settings = {k: "<rahasia>" if v and SECRET_NAME.search(k) else v for k, v in self.settings.items()}
        return {**self.record, "settings": settings}

    def _succeed(self):
        from src.run_log import results
        score, submission = results.collect(self.settings, self.began)
        final = getattr(self.result, "final_evaluation_result", self.result)
        if score is None and isinstance(getattr(final, "metrics", None), dict):
            score = results.from_metrics(final.metrics)
            self.settings.setdefault("model", getattr(final, "selected_model_name", None))
        self.record.update(status=store.DONE, score=score, submission=submission)

    def _describe(self, error, code):
        from src.run_log import errors
        words = set(self.arguments) | {v for v in self.settings.values() if isinstance(v, str)}
        if error is not None:
            return errors.describe(error, words)
        if self.stderr.usage:
            return "Perintah salah ketik: " + errors.scrub(errors.hide_quotes(self.stderr.usage, words))
        return f"Perintah berhenti dengan kode {code} tanpa error Python; alasannya tertulis di terminal."

    def _tell(self):
        from src.run_log import report, table
        number, score = self.number, self.record.get("score")
        saved = table.write()
        if self.record["status"] == store.FAILED:
            print(f"[run_log] Percobaan {number} gagal. File untuk dikirim: {report.write()}")
        elif score:
            print(f"[run_log] Percobaan {number}: {score['metric']} {score['value']:.4f}. Tabel: {saved}")
        else:
            print(f"[run_log] Percobaan {number} tersimpan. Tabel: {saved}")


def run(command, main, argv=None, **options):
    """Call a ``main(argv)`` and return its exit code."""
    arguments = list(sys.argv[1:] if argv is None else argv)
    with Track(command, arguments) as track:
        track.code = main(arguments, **options)
    return track.code


def call(command, text, action):
    """Call a function of the terminal program that has no command line of its own."""
    try:
        arguments = [a.strip("\"'") for a in shlex.split(text, posix=False)]
    except ValueError:                          # an apostrophe in a file name
        arguments = text.split()
    with Track(command, arguments, {"perintah": text}) as track:
        track.result = action()
    return track.result
