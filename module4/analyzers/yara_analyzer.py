"""
YARA Static Pattern Analyzer for Forenix Module 4.
Scans files against configured YARA rules to detect threat indicators and behavioral primitives.
"""

from typing import Dict, Any, List, Tuple
from .base import BaseAnalyzer
from ..models.finding import Finding
from ..services.yara_service import scan_file_with_yara


class YARAAnalyzer(BaseAnalyzer):
    """Static pattern analyzer executing configured YARA rule sets."""

    @property
    def name(self) -> str:
        return "yara_analyzer"

    @property
    def description(self) -> str:
        return "Scans raw binary and text streams against local YARA rules for threat indicators."

    def can_analyze(self, file_path: str, metadata: Dict[str, Any]) -> bool:
        """YARA applies universally to all uploaded files."""
        return True

    def analyze(self, file_path: str, metadata: Dict[str, Any]) -> Tuple[Dict[str, Any], List[Finding]]:
        extra_buffers = []
        analyzers_data = metadata.get("analyzers_data", {})
        if "pdf_analyzer" in analyzers_data:
            pdf_data = analyzers_data["pdf_analyzer"]
            parts = []
            for t in pdf_data.get("extracted_text", []):
                if isinstance(t, str) and t:
                    parts.append(t.encode("utf-8", errors="ignore"))
            for s in pdf_data.get("stream_samples", []):
                if isinstance(s, str) and s:
                    parts.append(s.encode("latin1", errors="ignore"))
            for j in pdf_data.get("javascript_snippets", []):
                if isinstance(j, str) and j:
                    parts.append(j.encode("latin1", errors="ignore"))
            for lt in pdf_data.get("launch_targets", []):
                if isinstance(lt, str) and lt:
                    parts.append(lt.encode("latin1", errors="ignore"))
            if parts:
                extra_buffers.append(("PDF Decompressed Streams & Text", b"\n".join(parts)))

        yara_data, findings = scan_file_with_yara(file_path, extra_buffers=extra_buffers if extra_buffers else None)
        return yara_data, findings
