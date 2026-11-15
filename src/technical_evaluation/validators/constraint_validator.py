from dataclasses import dataclass, asdict


@dataclass
class ConstraintValidationResult:
    status: str
    checks: dict
    issues: list

    def to_dict(self):
        return asdict(self)


class ConstraintValidator:
    """
    Generic competition constraint validator.

    Supported constraints:
    - max_audit_fraction
    - test_labels_used
    - cloud_allowed
    - require_reproducibility
    - max_training_rows
    - max_model_size_mb
    - max_training_time_seconds

    Missing evidence produces NOT_CHECKED, never an assumed PASS.
    """

    SUPPORTED_CONSTRAINTS = {
        "max_audit_fraction",
        "test_labels_used",
        "cloud_allowed",
        "require_reproducibility",
        "max_training_rows",
        "max_model_size_mb",
        "max_training_time_seconds",
    }

    def validate(self, constraints, evidence=None):
        evidence = evidence or {}

        checks = {}
        issues = []
        statuses = []

        if not isinstance(constraints, dict):
            return ConstraintValidationResult(
                status="FAIL",
                checks={},
                issues=[{
                    "level": "FAIL",
                    "constraint": "configuration",
                    "message": "Constraints must be provided as a dictionary.",
                }],
            )

        if not isinstance(evidence, dict):
            return ConstraintValidationResult(
                status="FAIL",
                checks={},
                issues=[{
                    "level": "FAIL",
                    "constraint": "evidence",
                    "message": "Evidence must be provided as a dictionary.",
                }],
            )

        def record(name, status, message):
            checks[name] = {
                "status": status,
                "message": message,
            }
            statuses.append(status)

            if status != "PASS":
                issues.append({
                    "level": status,
                    "constraint": name,
                    "message": message,
                })

        for name, limit in constraints.items():

            if name not in self.SUPPORTED_CONSTRAINTS:
                record(
                    name,
                    "NOT_CHECKED",
                    "Constraint is not supported by this validator.",
                )
                continue

            if name == "max_audit_fraction":
                if not isinstance(limit, (int, float)) or isinstance(limit, bool) or not 0 <= limit <= 1:
                    record(name, "FAIL", "Invalid audit fraction limit.")
                    continue

                actual = evidence.get("audit_fraction")

                if actual is None:
                    record(name, "NOT_CHECKED", "Audit fraction evidence is missing.")
                elif not isinstance(actual, (int, float)) or isinstance(actual, bool) or not 0 <= actual <= 1:
                    record(name, "FAIL", "Measured audit fraction is invalid.")
                elif actual <= limit:
                    record(name, "PASS", f"Audit fraction {actual} is within limit {limit}.")
                else:
                    record(name, "FAIL", f"Audit fraction {actual} exceeds limit {limit}.")

            elif name == "test_labels_used":
                if not isinstance(limit, bool):
                    record(name, "FAIL", "test_labels_used must be a boolean rule.")
                    continue

                actual = evidence.get("test_labels_used")

                if actual is None:
                    record(name, "NOT_CHECKED", "Test-label usage evidence is missing.")
                elif not isinstance(actual, bool):
                    record(name, "FAIL", "Test-label usage evidence must be boolean.")
                elif actual and not limit:
                    record(name, "FAIL", "Test labels were used, violating the competition constraint.")
                elif not actual and not limit:
                    record(name, "PASS", "No test labels were used.")
                else:
                    record(name, "PASS", "Test-label usage complies with the configured rule.")

            elif name == "cloud_allowed":
                if not isinstance(limit, bool):
                    record(name, "FAIL", "cloud_allowed must be a boolean rule.")
                    continue

                actual = evidence.get("cloud_used")

                if actual is None:
                    record(name, "NOT_CHECKED", "Cloud usage evidence is missing.")
                elif not isinstance(actual, bool):
                    record(name, "FAIL", "Cloud usage evidence must be boolean.")
                elif actual and not limit:
                    record(name, "FAIL", "Cloud services were used but are prohibited.")
                else:
                    record(name, "PASS", "Cloud usage complies with the configured rule.")

            elif name == "require_reproducibility":
                if not isinstance(limit, bool):
                    record(name, "FAIL", "require_reproducibility must be boolean.")
                    continue

                if not limit:
                    record(name, "PASS", "Reproducibility is not required by this rule.")
                    continue

                seed = evidence.get("random_seed")
                recorded = evidence.get("experiment_recorded")

                if seed is None or recorded is None:
                    record(name, "NOT_CHECKED", "Random seed or experiment record evidence is missing.")
                elif not isinstance(recorded, bool):
                    record(name, "FAIL", "experiment_recorded evidence must be boolean.")
                elif not isinstance(seed, int) or isinstance(seed, bool):
                    record(name, "FAIL", "Random seed must be an integer.")
                elif not recorded:
                    record(name, "FAIL", "Experiment record is missing.")
                else:
                    record(name, "PASS", "Random seed and experiment record are available.")

            elif name in {
                "max_training_rows",
                "max_model_size_mb",
                "max_training_time_seconds",
            }:
                if not isinstance(limit, (int, float)) or isinstance(limit, bool) or limit <= 0:
                    record(name, "FAIL", "Constraint limit must be a positive number.")
                    continue

                evidence_key = {
                    "max_training_rows": "training_rows",
                    "max_model_size_mb": "model_size_mb",
                    "max_training_time_seconds": "training_time_seconds",
                }[name]

                actual = evidence.get(evidence_key)

                if actual is None:
                    record(name, "NOT_CHECKED", f"Evidence '{evidence_key}' is missing.")
                elif not isinstance(actual, (int, float)) or isinstance(actual, bool) or actual < 0:
                    record(name, "FAIL", f"Evidence '{evidence_key}' must be a non-negative number.")
                elif actual <= limit:
                    record(name, "PASS", f"Measured value {actual} is within limit {limit}.")
                else:
                    record(name, "FAIL", f"Measured value {actual} exceeds limit {limit}.")

        if "FAIL" in statuses:
            overall_status = "FAIL"
        elif "WARNING" in statuses:
            overall_status = "WARNING"
        elif "NOT_CHECKED" in statuses:
            overall_status = "NOT_CHECKED"
        else:
            overall_status = "PASS"

        return ConstraintValidationResult(
            status=overall_status,
            checks=checks,
            issues=issues,
        )
