from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone


VALID_STATUSES = {
    "PASS",
    "WARNING",
    "FAIL",
    "NOT_CHECKED",
}


@dataclass
class TechnicalEvaluationResult:
    competition_name: str
    overall_status: str
    checks: dict = field(default_factory=dict)
    issues: list = field(default_factory=list)
    generated_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def __post_init__(self):
        if self.overall_status not in VALID_STATUSES:
            raise ValueError(
                f"Invalid evaluation status: {self.overall_status}"
            )

    @classmethod
    def from_checks(cls, competition_name, checks):
        issues = []
        statuses = []
        normalized_checks = {}

        for name, result in checks.items():
            if hasattr(result, "to_dict"):
                result = result.to_dict()

            if not isinstance(result, dict):
                raise TypeError(
                    f"Check '{name}' must be a dictionary or provide to_dict()."
                )

            normalized_checks[name] = result

            status = result.get("status")

            if status not in VALID_STATUSES:
                raise ValueError(
                    f"Invalid status for check '{name}': {status}"
                )

            statuses.append(status)

            for issue in result.get("issues", []):
                if isinstance(issue, dict):
                    issues.append({
                        "check": name,
                        **issue,
                    })
                else:
                    issues.append({
                        "check": name,
                        "level": status,
                        "message": str(issue),
                    })

        if not statuses:
            overall_status = "NOT_CHECKED"
        elif "FAIL" in statuses:
            overall_status = "FAIL"
        elif "WARNING" in statuses:
            overall_status = "WARNING"
        elif "NOT_CHECKED" in statuses:
            overall_status = "NOT_CHECKED"
        else:
            overall_status = "PASS"

        return cls(
            competition_name=competition_name,
            overall_status=overall_status,
            checks=normalized_checks,
            issues=issues,
        )

    def to_dict(self):
        return asdict(self)

    def summary(self):
        counts = {
            status: 0 for status in VALID_STATUSES
        }

        for result in self.checks.values():
            if hasattr(result, "status"):
                status = result.status
            else:
                status = result.get("status")

            if status in counts:
                counts[status] += 1

        return {
            "competition_name": self.competition_name,
            "overall_status": self.overall_status,
            "total_checks": len(self.checks),
            "status_counts": counts,
            "total_issues": len(self.issues),
            "generated_at": self.generated_at,
        }
