"""Read the arguments of the data commands; every problem is a ValueError."""

import re

from src.orchestrator.stage_commands import split_arguments

_TARGET = " --target "
_TASK_TYPE = re.compile(r"\s--task-type(?:\s+(\S+))?(?=\s|$)")
_TASK_TYPES = {"classification", "regression"}


def _unquote(text):
    return text.strip().strip('"')


def parse_spec_path(arguments):
    path = _unquote(arguments)
    if not path:
        raise ValueError("Path spesifikasi kompetisi tidak boleh kosong.")
    return path


def _file_and_target(arguments):
    file_argument, target_argument = arguments.rsplit(_TARGET, 1)
    return _unquote(file_argument), _unquote(target_argument)


def parse_regression(arguments):
    """(file, target); the target is required."""
    if _TARGET not in arguments:
        raise ValueError("Gunakan format: /regression PATH --target COLUMN")
    file_path, target = _file_and_target(arguments)
    if not file_path:
        raise ValueError("Path file tidak boleh kosong.")
    if not target:
        raise ValueError("Nama target tidak boleh kosong.")
    return file_path, target


def parse_eda(arguments):
    """(file, target or None, task type or None); a path may hold spaces."""
    found = _TASK_TYPE.findall(arguments)
    if len(found) > 1:
        raise ValueError("Argumen duplikat: --task-type")
    task_type = found[0].strip('"').lower() if found else None
    if found and task_type not in _TASK_TYPES:
        raise ValueError("task-type harus classification atau regression.")
    arguments = _TASK_TYPE.sub("", arguments)
    if _TARGET not in arguments:
        file_path, target = _unquote(arguments), None
    else:
        file_path, target = _file_and_target(arguments)
    if not file_path:
        raise ValueError("Path file tidak boleh kosong.")
    if target == "":
        raise ValueError("Nama kolom target tidak boleh kosong.")
    if task_type and target is None:
        raise ValueError("--task-type memerlukan --target COLUMN.")
    return file_path, target, task_type


def parse_dataset_intelligence(arguments):
    """(file, target or None, task type or None)."""
    tokens = split_arguments(arguments)
    if not tokens or not tokens[0]:
        raise ValueError("Path dataset wajib diberikan.")

    options = {"--target": None, "--task-type": None}
    index = 1
    while index < len(tokens):
        option = tokens[index]
        if option not in options:
            raise ValueError(f"Argumen tidak dikenal: {option}")
        if options[option] is not None:
            raise ValueError(f"Argumen duplikat: {option}")
        if index + 1 >= len(tokens) or tokens[index + 1].startswith("--"):
            raise ValueError(f"Nilai untuk {option} wajib diberikan.")
        options[option] = tokens[index + 1]
        index += 2

    task_type = options["--task-type"]
    if task_type is not None:
        task_type = task_type.lower()
        if task_type not in _TASK_TYPES:
            raise ValueError("task-type harus classification atau regression.")
    return tokens[0], options["--target"], task_type
