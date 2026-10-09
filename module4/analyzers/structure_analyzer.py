"""
File Type & Structure Analyzer for Forenix Module 4.
Evaluates file magic bytes, MIME types, structure integrity, and extension mismatches.
"""

from typing import Dict, Any, List, Tuple
from .base import BaseAnalyzer
from ..models.finding import Finding
from ..services.file_type_service import identify_file_type


class StructureAnalyzer(BaseAnalyzer):
    """Analyzes file headers, format validity, and extension mismatches."""

    @property
    def name(self) -> str:
        return "structure_analyzer"

    @property
    def description(self) -> str:
        return "Evaluates magic-byte signatures, MIME classification, and file extension conformity."

    def can_analyze(self, file_path: str, metadata: Dict[str, Any]) -> bool:
        """Structure analysis applies unconditionally to all submitted samples."""
        return True

    def analyze(self, file_path: str, metadata: Dict[str, Any]) -> Tuple[Dict[str, Any], List[Finding]]:
        original_filename = metadata.get("original_filename", "")
        type_info = identify_file_type(file_path, original_filename)
        findings: List[Finding] = []

        # 1. Base identification finding
        findings.append(Finding(
            category="File Structure",
            check_name="File Format Identification",
            status="INFO",
            severity="INFO",
            title=f"File Identified: {type_info['detected_format']}",
            explanation=(
                f"File signature analysis classified the sample as '{type_info['detected_format']}' "
                f"(MIME: {type_info['detected_mime']})."
            ),
            evidence={
                "detected_mime": type_info["detected_mime"],
                "detected_format": type_info["detected_format"],
                "declared_extension": type_info["declared_extension"],
                "signature_match": type_info["signature_match"]
            }
        ))

        # 2. Extension Mismatch Finding
        if type_info["is_mismatch"]:
            findings.append(Finding(
                category="File Structure",
                check_name="Extension / Type Mismatch",
                status="SUSPICIOUS",
                severity="MEDIUM",
                title=f"Extension Mismatch Detected ({type_info['declared_extension']} vs {type_info['detected_extension']})",
                explanation=type_info["mismatch_details"],
                evidence={
                    "claimed_extension": type_info["declared_extension"],
                    "actual_format": type_info["detected_format"],
                    "canonical_extension": type_info["detected_extension"]
                },
                points=25.0
            ))
        else:
            findings.append(Finding(
                category="File Structure",
                check_name="Extension Integrity",
                status="PASS",
                severity="LOW",
                title="File Extension Matches Detected Structure",
                explanation=f"Declared extension '{type_info['declared_extension']}' is consistent with the verified binary structure.",
                evidence={"extension": type_info["declared_extension"]}
            ))

        return type_info, findings
