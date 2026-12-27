"""Turn the text the assistant prints into parts the view can draw."""

import re
from dataclasses import dataclass, field

_ANSWER = re.compile(r"^(Assistant|Agent|Reason|Vision) > ", re.MULTILINE)
_TRACE = "\n=== AGENT TOOL TRACE ==="
_TOOL = re.compile(r"^Tool: (.+?) \| Status: (.+?) \| Step: ", re.MULTILINE)
_ESCAPE = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)|[@-Z\\-_])")
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")


@dataclass
class Parts:
    before: str                 # everything printed ahead of the answer
    speaker: str = ""
    answer: str = ""            # Markdown
    tools: list = field(default_factory=list)   # (name, status)


def clean(text):
    """Text without colour codes; of a progress bar only its last state stays."""
    lines = _ESCAPE.sub("", text.replace("\r\n", "\n")).split("\n")
    return "\n".join(_CONTROL.sub("", line.rstrip("\r").rsplit("\r", 1)[-1]).rstrip() for line in lines).strip("\n")


def split_answer(text):
    text = clean(text)
    found = _ANSWER.search(text)
    if not found:
        return Parts(text)
    speaker, answer, tools = found[1], text[found.end():], []
    if speaker == "Agent" and _TRACE in answer:
        answer, trace = answer.rsplit(_TRACE, 1)
        tools = _TOOL.findall(trace)
    return Parts(text[:found.start()].strip("\n"), speaker, answer.strip(), tools)
