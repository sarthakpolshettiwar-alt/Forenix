"""
PE Binary Static Analyzer for Forenix Module 4.
Evaluates PE headers, architecture, entry points, sections, permissions, imports,
suspicious APIs, exports, resources, signatures, and structural anomalies.
"""

from typing import Dict, Any, List, Tuple
from .base import BaseAnalyzer
from ..models.finding import Finding
from ..services.pe_service import is_pe_file, analyze_pe_file


class PEAnalyzer(BaseAnalyzer):
    """Static binary analyzer for Portable Executables (PE32 / PE32+ / DLL)."""

    @property
    def name(self) -> str:
        return "pe_analyzer"

    @property
    def description(self) -> str:
        return "Inspects PE headers, architecture, entry point, section permissions (RWX), section entropy, imports, and suspicious APIs."

    def can_analyze(self, file_path: str, metadata: Dict[str, Any]) -> bool:
        """Determines if the sample is a Windows Portable Executable (PE)."""
        detected_fmt = metadata.get("detected_file_type", "")
        if "Portable Executable" in detected_fmt or "Windows Executable" in detected_fmt:
            return True
        return is_pe_file(file_path)

    def analyze(self, file_path: str, metadata: Dict[str, Any]) -> Tuple[Dict[str, Any], List[Finding]]:
        original_filename = metadata.get("original_filename", "")
        pe_data, findings = analyze_pe_file(file_path, original_filename)
        return pe_data, findings
