import json
from pathlib import Path

from src.competition.spec import CompetitionSpec


def load_competition_spec(path):
    """Load and validate a competition specification from a JSON file."""
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Competition specification not found: {path}"
        )

    try:
        with path.open("r", encoding="utf-8") as file:
            data = json.load(file)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Invalid JSON in competition specification '{path}' "
            f"at line {exc.lineno}, column {exc.colno}: {exc.msg}"
        ) from exc

    spec = CompetitionSpec.from_dict(data)
    errors = spec.validate()

    if errors:
        details = "\n".join(f"- {error}" for error in errors)
        raise ValueError(
            f"Invalid competition specification '{path}':\n{details}"
        )

    return spec
