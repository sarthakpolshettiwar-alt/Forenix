"""
Shannon Entropy Analyzer for Forenix Module 4.
Calculates byte-level randomness, packing indicators, and compression levels.
"""

from typing import Dict, Any, List, Tuple
from .base import BaseAnalyzer
from ..models.finding import Finding
from ..services.entropy_service import calculate_file_entropy


class EntropyAnalyzer(BaseAnalyzer):
    """Measures Shannon entropy across the file stream with honest forensic caveats."""

    @property
    def name(self) -> str:
        return "entropy_analyzer"

    @property
    def description(self) -> str:
        return "Calculates Shannon entropy (0-8 bits/byte) to identify compression, packing, or encryption."

    def can_analyze(self, file_path: str, metadata: Dict[str, Any]) -> bool:
        """Entropy analysis applies to all samples."""
        return True

    def analyze(self, file_path: str, metadata: Dict[str, Any]) -> Tuple[Dict[str, Any], List[Finding]]:
        entropy_data = calculate_file_entropy(file_path)
        findings: List[Finding] = []

        entropy_val = entropy_data["entropy"]
        points = 0.0

        if entropy_val >= 7.5:
            finding_status = "SUSPICIOUS"
            finding_sev = "MEDIUM"
            points = 20.0
            title = f"High Shannon Entropy Observed ({entropy_val:.2f} bits/byte)"
        elif entropy_val >= 7.0:
            finding_status = "INFO"
            finding_sev = "LOW"
            points = 5.0
            title = f"Elevated Shannon Entropy ({entropy_val:.2f} bits/byte)"
        else:
            finding_status = "CLEAN"
            finding_sev = "LOW"
            points = 0.0
            title = f"Normal Byte Distribution Entropy ({entropy_val:.2f} bits/byte)"

        findings.append(Finding(
            category="Entropy Analysis",
            check_name="Shannon Entropy Measurement",
            status=finding_status,
            severity=finding_sev,
            title=title,
            explanation=entropy_data["interpretation"],
            evidence={
                "entropy_score": entropy_val,
                "total_bytes_analyzed": entropy_data["total_bytes"],
                "scale": "0.00 to 8.00 bits/byte",
                "disclaimer": entropy_data["forensic_disclaimer"]
            },
            points=points
        ))

        return entropy_data, findings
