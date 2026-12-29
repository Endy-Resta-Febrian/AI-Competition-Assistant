"""Write, check, run and repair one script.

Every round: the model answers, ``guard`` reads the code, the script runs on a
sample, and only then on all rows. The first problem goes back to the model.
Each run has its own new folder below ``artifacts/code``.
"""

import json
import os
import re
import subprocess
import sys
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from src.code_assistant import guard, prompt
from src.code_assistant.run_script import ERROR_FILE, SAMPLE_FOLDER
from src.code_assistant.selection import asked_for
from src.run_log.errors import SECRET_NAME

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUNS_DIR = PROJECT_ROOT / "artifacts" / "code"
SAMPLE_ROWS = 2000
SAMPLE_SECONDS = 300
MAX_OUTPUT = 20000
NOTEBOOK_SECONDS = 300


@dataclass
class ScriptResult:
    ok: bool
    output: str
    error: str = ""


@dataclass
class CodeResult:
    folder: Path
    ok: bool
    attempts: int
    output: str = ""
    error: str = ""

    @property
    def error_type(self):
        """The name of the exception, for example ValueError."""
        found = re.findall(r"^(\w+(?:Error|Exception|Warning|Interrupt)):", self.error, re.MULTILINE)
        return found[-1] if found else "Error"


def create_folder(request, settings, runs_dir=None, now=None):
    """A new folder with run.json; the settings name the data files."""
    words = re.sub(r"[^a-z0-9]+", "-", request.lower()).strip("-")[:40].strip("-") or "kode"
    base = Path(runs_dir or RUNS_DIR) / f"{(now or datetime.now()):%Y%m%d_%H%M%S}_{words}"
    folder, number = base, 1
    while True:
        try:
            folder.mkdir(parents=True)
            break
        except FileExistsError:
            number += 1
            folder = base.with_name(f"{base.name}_{number}")
    text = json.dumps({"request": request, **settings}, indent=2, ensure_ascii=False)
    (folder / "run.json").write_text(text, encoding="utf-8")
    return folder


def _stop(process):
    """End the script and the workers it started."""
    if process.poll() is None and os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], capture_output=True, timeout=15)
    if process.poll() is None:
        process.kill()
    process.wait()


def run_script(folder, sample=None, timeout=SAMPLE_SECONDS, echo=None):
    """Run script.py of the folder in its own process. ``echo`` receives each line while it runs."""
    command = [sys.executable, "-m", "src.code_assistant.run_script", str(folder), "--seconds", str(timeout)]
    if sample:
        command += ["--sample", str(sample)]
    environment = {k: v for k, v in os.environ.items() if not SECRET_NAME.search(k)}
    environment.update(PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1", PYTHONWARNINGS="ignore")
    process = subprocess.Popen(command, cwd=PROJECT_ROOT, env=environment, stdin=subprocess.DEVNULL,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    late = threading.Event()

    def too_late():
        late.set()
        _stop(process)
    timer = threading.Timer(timeout, too_late)
    timer.start()
    lines, size = [], 0
    try:
        for raw in process.stdout:
            line = raw.decode("utf-8", errors="replace").rstrip()
            size += len(line)
            if size <= MAX_OUTPUT:
                lines.append(line)
                if echo:
                    echo(line)
        process.wait()
    except BaseException:           # Ctrl+C must not leave a training run behind
        _stop(process)
        raise
    finally:
        timer.cancel()
        process.stdout.close()
    output = "\n".join(lines).strip()
    if size > MAX_OUTPUT:
        output += "\n...(keluaran dipotong)"
    if late.is_set():
        return ScriptResult(False, output, f"TimeoutError: skrip belum selesai setelah {timeout:.0f} detik. "
                                           "Pakai lebih sedikit model atau fitur, atau cara yang lebih cepat.")
    if process.returncode != 0:
        file = Path(folder) / (SAMPLE_FOLDER if sample else ".") / ERROR_FILE
        error = file.read_text(encoding="utf-8") if file.is_file() else ""
        return ScriptResult(False, output, error or (
            f"RuntimeError: program berhenti mendadak (kode {process.returncode}), mungkin karena RAM habis.\n{output[-1500:]}"))
    if not output:
        return ScriptResult(False, output, "ValueError: skrip tidak menampilkan apa pun. Pakai print() untuk hasilnya.")
    return ScriptResult(True, output)


def write_notebook(folder):
    """Make notebook.ipynb in its own process, so a problem there cannot spoil the result. Returns (path or None, note)."""
    process = subprocess.Popen([sys.executable, "-m", "src.code_assistant.notebook", str(folder)], cwd=PROJECT_ROOT,
                               env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONWARNINGS": "ignore"},
                               stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    note = ""
    try:
        printed = process.communicate(timeout=NOTEBOOK_SECONDS)[0].decode("utf-8", errors="replace")
        note = next((line for line in printed.splitlines() if line.startswith("[catatan]")), "")
    except subprocess.TimeoutExpired:
        note = "[catatan] Grafik notebook belum terisi karena terlalu lama. Buka notebook lalu pilih Run All."
        _stop(process)
        process.stdout.close()
    except BaseException:
        _stop(process)
        raise
    path = Path(folder) / "notebook.ipynb"
    return (path, note) if path.is_file() else (None, "[catatan] Notebook tidak bisa dibuat untuk skrip ini.")


def _attempt(folder, code, tables, selection, sample, sample_only, full_timeout, say):
    """Check and run one script; the first problem ends the attempt."""
    try:
        guard.check(code, tables, selection)
    except guard.GuardError as error:
        return ScriptResult(False, "", str(error))
    (folder / "script.py").write_text(code, encoding="utf-8")
    if sample:
        say(f"Mencoba di sampel {sample} baris...")
        result = run_script(folder, sample, SAMPLE_SECONDS)
        if not result.ok or sample_only:
            return result
        say("Sampel berhasil. Menjalankan di semua data...\n")
    else:
        say("Menjalankan di semua data...\n")
    return run_script(folder, None, full_timeout, echo=say)


def write_and_run(ask, request, data_text, tables, folder, *, repairs=3, sample=SAMPLE_ROWS, sample_only=False,
                  full_timeout=1800, say=print, earlier=None):
    """``ask(messages)`` returns the text of the model; ``earlier`` is explained in ``prompt.first_messages``. Returns a CodeResult."""
    attempts_dir = folder / "percobaan"
    attempts_dir.mkdir()
    messages = prompt.first_messages(request, data_text, tables, earlier)
    code, causes, result = "", set(), None
    for number in range(1, repairs + 2):
        say("\nModel menulis kode..." if number == 1 else f"\nPerbaikan {number - 1} dari {repairs}: model memperbaiki kode...")
        answer = ask(messages)
        try:
            code = prompt.extract_code(answer)
        except prompt.AnswerError as error:
            result = ScriptResult(False, "", f"ValueError: {error}")
            (attempts_dir / f"{number}_jawaban.txt").write_text(answer or "", encoding="utf-8")
        else:
            (attempts_dir / f"{number}.py").write_text(code, encoding="utf-8")
            say("\n" + "\n".join(f"  | {line}" for line in code.rstrip().split("\n")) + "\n")
            result = _attempt(folder, code, tables, asked_for(request), sample, sample_only, full_timeout, say)
        if result.ok:
            (folder / "output.txt").write_text(result.output + "\n", encoding="utf-8")
            return CodeResult(folder, True, number, result.output)
        (attempts_dir / f"{number}_error.txt").write_text(result.error + "\n", encoding="utf-8")
        say("\nBelum berhasil:\n" + "\n".join(f"  {line}" for line in result.error[:1200].split("\n")))
        cause = result.error.strip().split("\n")[-1]
        messages = prompt.repair_messages(request, data_text, tables, code, result.error, repeated=cause in causes,
                                          earlier=earlier)
        causes.add(cause)
    return CodeResult(folder, False, repairs + 1, result.output, result.error)
