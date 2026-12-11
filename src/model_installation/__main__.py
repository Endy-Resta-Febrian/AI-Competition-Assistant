"""``python -m src.model_installation preflight ...``"""

import sys

from src.model_installation.cli import main


def run(argv=None):
    return main(list(sys.argv[1:] if argv is None else argv))


if __name__ == "__main__":
    raise SystemExit(run())
