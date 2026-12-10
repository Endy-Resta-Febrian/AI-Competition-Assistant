"""CLI entry point.

``python -m src.model_discovery search | info | local``  (Phase 10.1)
``python -m src.model_discovery discover ...``           (Phase 10.2)
``python -m src.model_discovery assess ...``             (Phase 10.3)
"""

import sys


def run(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "discover":
        from src.model_discovery.ranking import main as discover_main

        return discover_main(argv[1:])
    if argv and argv[0] == "assess":
        from src.model_discovery.license_review import main as assess_main

        return assess_main(argv[1:])
    from src.model_discovery.hub_client import main as hub_main

    return hub_main(argv)


if __name__ == "__main__":
    raise SystemExit(run())
