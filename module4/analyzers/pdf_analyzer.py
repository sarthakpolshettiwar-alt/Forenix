"""
PDF Static Analyzer for Forenix Module 4.
Evaluates Adobe PDF metadata, JavaScript, OpenAction, Launch actions,
embedded files, and external URI indicators.
"""

from typing import Dict, Any, List, Tuple
from .base import BaseAnalyzer
from ..models.finding import Finding
from ..services.pdf_service import is_pdf_file, analyze_pdf_file


class PDFAnalyzer(BaseAnalyzer):
    """Static document analyzer for Adobe Portable Document Format (PDF)."""

    @property
    def name(self) -> str:
        return "pdf_analyzer"

    @property
    def description(self) -> str:
        return "Statically inspects PDF document structure, metadata, JavaScript, OpenAction, Launch, and embedded files."

    def can_analyze(self, file_path: str, metadata: Dict[str, Any]) -> bool:
        """Determines if the target is a PDF binary."""
        detected_fmt = metadata.get("detected_file_type", "")
        detected_ext = metadata.get("extension", "").lower()
        if "PDF" in detected_fmt or detected_ext == ".pdf":
            return True
        return is_pdf_file(file_path)

    def analyze(self, file_path: str, metadata: Dict[str, Any]) -> Tuple[Dict[str, Any], List[Finding]]:
        original_filename = metadata.get("original_filename", "")
        pdf_data, findings = analyze_pdf_file(file_path, original_filename)
        return pdf_data, findings
