"""``python -m src.prediction_submission`` (Stage 14)."""

import sys

from src.prediction_submission.cli import main


def run(argv=None):
    return main(argv)


if __name__ == "__main__":
    sys.exit(run())
