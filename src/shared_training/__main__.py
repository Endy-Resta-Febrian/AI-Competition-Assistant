"""``python -m src.shared_training template | from-decision | validate | init | check``"""

import sys

from src.shared_training.cli import main


def run(argv=None):
    return main(list(sys.argv[1:] if argv is None else argv))


if __name__ == "__main__":
    from src.run_log import tracker
    raise SystemExit(tracker.run("src.shared_training", run))
