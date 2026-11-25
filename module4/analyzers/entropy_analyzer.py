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
        
        # Whole-file Shannon entropy is strictly an informational, unscored metric.
        # It never awards risk points or inflates the risk score.
        points = 0.0
        finding_status = "INFO"
        finding_sev = "INFO"
        title = f"Shannon Entropy Measurement ({entropy_val:.2f} bits/byte)"

        entropy_data["unscored_metric"] = entropy_val

        findings.append(Finding(
            category="Entropy Analysis",
            check_name="Shannon Entropy Measurement",
            status=finding_status,
            severity=finding_sev,
            title=title,
            explanation=entropy_data["interpretation"],
            evidence={
                "entropy_score": entropy_val,
                "unscored_metric": entropy_val,
                "total_bytes_analyzed": entropy_data["total_bytes"],
                "scale": "0.00 to 8.00 bits/byte",
                "disclaimer": entropy_data["forensic_disclaimer"]
            },
            points=0.0
        ))

        return entropy_data, findings
