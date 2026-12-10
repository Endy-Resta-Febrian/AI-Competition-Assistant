"""CLI entry point: ``python -m src.model_recommendation recommend ...`` (Phase 11.1)."""

import sys


def run(argv=None):
    from src.model_recommendation.cli import main

    return main(list(sys.argv[1:] if argv is None else argv))


if __name__ == "__main__":
    raise SystemExit(run())
