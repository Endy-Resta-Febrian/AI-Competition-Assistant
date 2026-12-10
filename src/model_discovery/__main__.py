"""CLI entry point.

``python -m src.model_discovery search | info | local``  (Phase 10.1)
``python -m src.model_discovery discover ...``           (Phase 10.2)
``python -m src.model_discovery assess ...``             (Phase 10.3)
``python -m src.model_discovery policy template|check``  (Phase 10.4)
``python -m src.model_discovery hardware detect|fit``    (Phase 10.5)
``python -m src.model_discovery report ...``             (Phase 10.6, all checks)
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
    if argv and argv[0] == "policy":
        from src.model_discovery.competition_policy import main as policy_main

        return policy_main(argv[1:])
    if argv and argv[0] == "hardware":
        from src.model_discovery.hardware_fit import main as hardware_main

        return hardware_main(argv[1:])
    if argv and argv[0] == "report":
        from src.model_discovery.discovery_report import main as report_main

        return report_main(argv[1:])
    from src.model_discovery.hub_client import main as hub_main

    return hub_main(argv)


if __name__ == "__main__":
    raise SystemExit(run())
