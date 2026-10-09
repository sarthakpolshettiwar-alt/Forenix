"""
Archive Analyzer for Forenix Module 4.
Performs static analysis of archive containers, nested members, and zip bomb/traversal defenses.
"""

from typing import Dict, Any, List, Tuple
from .base import BaseAnalyzer
from ..models.finding import Finding
from ..services.archive_service import inspect_zip_archive


class ArchiveAnalyzer(BaseAnalyzer):
    """Analyzes archive files, nested containers, and member metadata."""

    @property
    def name(self) -> str:
        return "archive_analyzer"

    @property
    def description(self) -> str:
        return "Inspects ZIP archives, extracts member metadata, and defends against decompression bombs and traversal."

    def can_analyze(self, file_path: str, metadata: Dict[str, Any]) -> bool:
        """Runs if the file is identified as an archive or has a ZIP/archive extension."""
        is_archive = metadata.get("is_archive", False)
        ext = metadata.get("extension", "").lower()
        mime = metadata.get("detected_mime_type", "")
        return is_archive or ext in ('.zip', '.tar', '.gz') or 'zip' in mime

    def analyze(self, file_path: str, metadata: Dict[str, Any]) -> Tuple[Dict[str, Any], List[Finding]]:
        original_filename = metadata.get("original_filename", "")
        archive_res = inspect_zip_archive(file_path, original_filename)
        return archive_res.to_dict(), archive_res.findings
