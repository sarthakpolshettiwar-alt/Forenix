"""
Normalized Finding data model for Forenix Module 4.
All analyzers emit findings following this standardized schema.
"""

from dataclasses import dataclass, field, asdict
from typing import Dict, Any, Optional

VALID_STATUSES = {"INFO", "PASS", "CLEAN", "SUSPICIOUS", "HIGH_RISK", "ERROR"}
VALID_SEVERITIES = {"INFO", "LOW", "MEDIUM", "HIGH", "CRITICAL"}


@dataclass
class Finding:
    category: str
    check_name: str
    status: str
    severity: str
    title: str
    explanation: str
    evidence: Dict[str, Any] = field(default_factory=dict)
    points: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        # Normalize status
        upper_status = self.status.upper()
        if upper_status in VALID_STATUSES:
            self.status = upper_status
        else:
            self.status = "INFO"

        # Normalize severity
        upper_sev = self.severity.upper()
        if upper_sev in VALID_SEVERITIES:
            self.severity = upper_sev
        else:
            self.severity = "LOW"

    def to_dict(self) -> Dict[str, Any]:
        """Serializes finding into a JSON-compatible dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Finding":
        """Reconstructs a Finding instance from a dictionary."""
        return cls(
            category=data.get("category", "General"),
            check_name=data.get("check_name", "Unknown Check"),
            status=data.get("status", "INFO"),
            severity=data.get("severity", "LOW"),
            title=data.get("title", ""),
            explanation=data.get("explanation", ""),
            evidence=data.get("evidence", {}),
            points=float(data.get("points", 0.0)),
            metadata=data.get("metadata", {})
        )
