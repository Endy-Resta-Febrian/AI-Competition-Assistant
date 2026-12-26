"""Turn an exception into text that can be sent away: no data values, no passwords, no user name.

The code lines of a traceback are program text and are kept. The message is
the risky part, because it can quote a cell, an id or a file name:

* raised in this project: the f-string is looked up in the source, and every
  inserted value that is neither a number nor part of the command is replaced
  by its expression, for example ``No single test image for sample id <name>``;
* raised by a library: every quoted text is hidden, except in the kinds of
  errors that only quote names from program code.
"""
import ast
import linecache
import os
import re
import sys
import traceback
from pathlib import Path

from src.run_log.store import ROOT

NAMES_ONLY = (ImportError, AttributeError, NameError, SyntaxError, UnicodeError)
QUOTED = re.compile(r"""(?<!\w)(['"])((?:(?!\1).)+)\1""", re.S)
LISTED = re.compile(r"\[[^\[\]]*\]")
NUMBER = re.compile(r"[-+]?[\d.,]+(e[-+]?\d+)?%?", re.I)
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
SECRET_NAME = re.compile(r"TOKEN|SECRET|PASSWORD|PASSWD|API_?KEY|CREDENTIAL", re.I)
SECRET_OPTION = re.compile(r"(?i)((?:--)?[\w-]*(?:token|secret|password|passwd|api[_-]?key)[\w-]*[\s=:]+)(\S+)")
MAX_MESSAGE, MAX_FRAMES = 1500, 25


def scrub(text):
    """Hide passwords, tokens, mail addresses and the home folder."""
    from src.experiment_management.notebook_guard import SECRET_PATTERNS
    for _, pattern in SECRET_PATTERNS:
        text = pattern.sub("<rahasia>", text)
    for name, value in os.environ.items():
        if SECRET_NAME.search(name) and len(value) >= 6:
            text = text.replace(value, "<rahasia>")
    text = EMAIL.sub("<email>", SECRET_OPTION.sub(r"\1<rahasia>", text))
    home = str(Path.home())
    if len(home) > 3:
        for form in {home, home.replace("\\", "\\\\"), home.replace("\\", "/")}:
            text = re.sub(re.escape(form) + r"(?![\w-])", "~", text, flags=re.I if os.name == "nt" else 0)
    return text


def scrub_arguments(arguments):
    """``scrub`` for a list: also hides the value that follows an option such as --token."""
    return ["<rahasia>" if before.startswith("-") and SECRET_NAME.search(before.replace("-", "_")) else scrub(a)
            for before, a in zip(["", *arguments], arguments)]


def _known(value, words):
    """The value when it is a number or part of the command, else None."""
    value = value.strip()
    if not value or NUMBER.fullmatch(value) or value in words:
        return value
    plain = value.replace("\\\\", "\\")
    for word in sorted((w for w in words if len(w) > 2), key=len, reverse=True):
        rest = plain[len(word):]
        if plain.startswith(word) and rest[:1] in ("/", "\\"):
            suffix = Path(rest).suffix
            return f"{word}{rest[0]}<...{suffix if len(suffix) < 9 else ''}>"
    return None


def _raise_template(frame):
    """The f-string (or constant) of the ``raise`` statement at this frame, as an AST node."""
    try:
        tree = ast.parse(Path(frame.filename).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError, SyntaxError):
        return None
    for node in ast.walk(tree):
        if (isinstance(node, ast.Raise) and node.lineno <= frame.lineno <= node.end_lineno
                and isinstance(node.exc, ast.Call) and node.exc.args):
            return node.exc.args[0]
    return None


def _own_message(message, frame, words):
    template = _raise_template(frame)
    if isinstance(template, ast.Constant):
        return message if message == template.value else None
    if not isinstance(template, ast.JoinedStr):
        return None
    pattern, names = "", []
    for part in template.values:
        if isinstance(part, ast.Constant):
            pattern += re.escape(part.value)
        else:
            pattern += "(.*?)"
            names.append(ast.unparse(part.value))
    match = re.fullmatch(pattern, message, re.S)
    if not match:
        return None
    end, text = 0, ""
    for index, name in enumerate(names, 1):
        value = _known(match[index], words)
        text += message[end:match.start(index)] + (f"<{name}>" if value is None else value)
        end = match.end(index)
    return text + message[end:]


def hide_quotes(message, words):
    def replace(match):
        value = _known(match[2], words)
        return f"{match[1]}{f'<{len(match[2])} huruf>' if value is None else value}{match[1]}"
    return LISTED.sub(lambda m: m[0] if NUMBER.fullmatch(m[0][1:-1].replace(" ", "") or "0") else "[<daftar>]",
                      QUOTED.sub(replace, message))


def safe_message(error, words=()):
    message = str(error)
    frames = traceback.extract_tb(error.__traceback__)
    if isinstance(error, OSError) and error.strerror:
        name = "" if error.filename is None else f": {_known(str(error.filename), words) or '<file' + Path(str(error.filename)).suffix + '>'}"
        text = f"[{error.errno}] {error.strerror}{name}"
    elif isinstance(error, NAMES_ONLY):
        text = message
    else:
        place = Path(frames[-1].filename) if frames else Path()
        inside = place.is_relative_to(ROOT) and "site-packages" not in place.parts
        text = (_own_message(message, frames[-1], words) if inside else None) or hide_quotes(message, words)
    return scrub(text[:MAX_MESSAGE])


def _place(filename):
    path = Path(filename)
    for base in (ROOT, *map(Path, sys.path)):
        if str(base) != "." and path.is_absolute() and path.is_relative_to(base):
            return path.relative_to(base).as_posix()
    return path.name


def describe(error, words=()):
    """Traceback without data values; causes come first, as Python prints them."""
    parts, seen = [], set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        frames = traceback.extract_tb(error.__traceback__)
        lines = []
        for index, frame in enumerate(frames):
            if len(frames) > MAX_FRAMES and 5 <= index < len(frames) - MAX_FRAMES + 5:
                if index == 5:
                    lines.append(f"  ... {len(frames) - MAX_FRAMES} baris dilewati")
                continue
            lines.append(f"  {_place(frame.filename)}:{frame.lineno} {frame.name}")
            code = linecache.getline(frame.filename, frame.lineno).strip()
            if code:
                lines.append(f"      {code[:200]}")
        lines.append(f"{type(error).__name__}: {safe_message(error, words)}")
        parts.append(scrub("\n".join(lines)))
        error = error.__cause__ or (None if error.__suppress_context__ else error.__context__)
    return "\n\nLalu terjadi:\n".join(reversed(parts))
