"""Turn what the assistant sends into something a terminal can draw."""

import base64
import io
import re

from rich.color import Color
from rich.style import Style
from rich.text import Text

_ESCAPE = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)|[@-Z\\-_])")
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")


def clean(text):
    """Text without colour codes; of a progress bar only its last state stays."""
    lines = _ESCAPE.sub("", text.replace("\r\n", "\n")).split("\n")
    return "\n".join(_CONTROL.sub("", line.rstrip("\r").rsplit("\r", 1)[-1]).rstrip() for line in lines).strip("\n")


def picture(data_uri, width=48, height=18):
    """A small preview of an image, two pixels per character; None when it cannot be read."""
    try:
        from PIL import Image
        with Image.open(io.BytesIO(base64.b64decode(data_uri.partition(",")[2]))) as opened:
            image = opened.convert("RGB")
        image.thumbnail((width, height * 2))
    except Exception:                   # a preview is never worth an error
        return None
    columns, rows = image.size
    pixels, out = image.load(), Text(no_wrap=True)
    for y in range(0, rows, 2):
        for x in range(columns):
            below = Color.from_rgb(*pixels[x, y + 1]) if y + 1 < rows else None
            out.append("▀", Style(color=Color.from_rgb(*pixels[x, y]), bgcolor=below))
        out.append("\n")
    out.rstrip()
    return out
