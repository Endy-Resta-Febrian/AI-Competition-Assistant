"""Run the script of a /code folder: ``python -m src.code_assistant.run_script FOLDER [--sample ROWS]``.

/code starts this in its own process. It can also be used by hand to run a
saved (or edited) script again; the files in the folder are then replaced.
"""

import argparse
import json
import linecache
import sys
import traceback
import warnings
from pathlib import Path

ERROR_FILE = "error.txt"
SAMPLE_FOLDER = "sampel"
MAX_MESSAGE = 1500


def explain(error, script):
    """The lines of the script that led to the error, the last line outside it, and the message."""
    lines = []
    frames = traceback.extract_tb(error.__traceback__)
    inside = [f for f in frames if f.filename == str(script)]
    for frame in inside[-3:]:
        lines.append(f"Baris {frame.lineno} di {frame.name}: {linecache.getline(str(script), frame.lineno).strip()}")
    if frames and frames[-1].filename != str(script):
        last = frames[-1]
        lines.append(f"Error muncul di {Path(last.filename).name}, fungsi {last.name}: {last.line or ''}")
    message = str(error)
    if len(message) > MAX_MESSAGE:
        message = message[:MAX_MESSAGE] + " ...(dipotong)"
    lines.append(f"{type(error).__name__}: {message}")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m src.code_assistant.run_script")
    parser.add_argument("folder", type=Path)
    parser.add_argument("--sample", type=int, default=None)
    parser.add_argument("--seconds", type=float, default=None, help="when /code will stop the script")
    options = parser.parse_args(argv)
    folder = options.folder.resolve()
    script = folder / "script.py"
    output = folder / SAMPLE_FOLDER if options.sample else folder
    output.mkdir(exist_ok=True)
    (output / ERROR_FILE).unlink(missing_ok=True)

    from src.code_assistant import kit
    kit.configure(json.loads((folder / "run.json").read_text(encoding="utf-8")), output, options.sample,
                  options.seconds)
    warnings.filterwarnings("ignore")
    try:
        code = compile(script.read_text(encoding="utf-8"), str(script), "exec")
        exec(code, {"__name__": "__main__", "__file__": str(script)})
    except Exception as error:
        text = explain(error, script)
        (output / ERROR_FILE).write_text(text, encoding="utf-8")
        print(text)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
