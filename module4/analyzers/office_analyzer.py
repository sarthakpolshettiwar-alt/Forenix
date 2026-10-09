"""
Microsoft Office Static Analyzer for Forenix Module 4.
Statically evaluates Office Open XML (DOCX, DOCM, XLSX, XLSM, PPTX, PPTM)
and legacy OLE Compound Documents (DOC, XLS, PPT).
Inspects VBA macros, auto-run triggers, suspicious APIs, external relationships,
hyperlinks, embedded OLE/PE objects, and DDE formulas.
"""

from typing import Dict, Any, List, Tuple
from .base import BaseAnalyzer
from ..models.finding import Finding
from ..services.office_service import is_office_file, analyze_office_file


class OfficeAnalyzer(BaseAnalyzer):
    """Static document analyzer for Microsoft Office and OOXML documents."""

    @property
    def name(self) -> str:
        return "office_analyzer"

    @property
    def description(self) -> str:
        return "Statically inspects Office document structure, VBA macros, external relationships, OLE objects, and DDE formulas."

    def can_analyze(self, file_path: str, metadata: Dict[str, Any]) -> bool:
        """Determines if the target is an Office or OOXML document."""
        detected_fmt = metadata.get("detected_file_type", "")
        detected_ext = metadata.get("extension", "").lower()
        original_fn = metadata.get("original_filename", "")

        office_exts = {'.docx', '.docm', '.xlsx', '.xlsm', '.pptx', '.pptm', '.doc', '.xls', '.ppt'}
        if detected_ext in office_exts:
            return True

        if any(term in detected_fmt for term in ["Word", "Excel", "PowerPoint", "Office", "Composite Document"]):
            return True

        return is_office_file(file_path, original_fn)

    def analyze(self, file_path: str, metadata: Dict[str, Any]) -> Tuple[Dict[str, Any], List[Finding]]:
        original_filename = metadata.get("original_filename", "")
        office_data, findings = analyze_office_file(file_path, original_filename)
        return office_data, findings
