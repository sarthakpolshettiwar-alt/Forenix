"""
Analyzer Registry for Forenix Module 4.
Manages the lifecycle and execution pipeline of pluggable static analyzers.
"""

from typing import Dict, Any, List, Tuple
import logging
from ..analyzers.base import BaseAnalyzer
from ..analyzers.structure_analyzer import StructureAnalyzer
from ..analyzers.archive_analyzer import ArchiveAnalyzer
from ..analyzers.entropy_analyzer import EntropyAnalyzer
from ..analyzers.pe_analyzer import PEAnalyzer
from ..analyzers.pdf_analyzer import PDFAnalyzer
from ..analyzers.office_analyzer import OfficeAnalyzer
from ..analyzers.yara_analyzer import YARAAnalyzer
from ..analyzers.ioc_analyzer import IOCAnalyzer
from ..models.finding import Finding

logger = logging.getLogger(__name__)


class AnalyzerRegistry:
    """Registry coordinating static analysis workers."""

    def __init__(self):
        self._analyzers: List[BaseAnalyzer] = []
        self._register_default_analyzers()

    def _register_default_analyzers(self) -> None:
        """Registers the initial foundation, structure, document, and pattern analyzers."""
        self.register(StructureAnalyzer())
        self.register(ArchiveAnalyzer())
        self.register(EntropyAnalyzer())
        self.register(PEAnalyzer())
        self.register(PDFAnalyzer())
        self.register(OfficeAnalyzer())
        self.register(YARAAnalyzer())
        self.register(IOCAnalyzer())

    def register(self, analyzer: BaseAnalyzer) -> None:
        """Registers a new static forensic analyzer."""
        if not any(a.name == analyzer.name for a in self._analyzers):
            self._analyzers.append(analyzer)
            logger.info("Registered static analyzer: %s", analyzer.name)

    def run_analyzers(self, file_path: str, metadata: Dict[str, Any]) -> Tuple[Dict[str, Any], List[Finding]]:
        """
        Executes all applicable analyzers against the target file.
        Returns:
            Tuple of:
            - combined_data: Dict of analyzer outputs keyed by analyzer name
            - all_findings: Aggregated list of normalized Finding objects
        """
        combined_data: Dict[str, Any] = {}
        all_findings: List[Finding] = []

        for analyzer in self._analyzers:
            try:
                if analyzer.can_analyze(file_path, metadata):
                    logger.info("Executing analyzer: %s for %s", analyzer.name, metadata.get("original_filename"))
                    data, findings = analyzer.analyze(file_path, metadata)
                    combined_data[analyzer.name] = data
                    all_findings.extend(findings)
                    metadata["analyzers_data"] = combined_data
                    
                    # Update metadata with outputs (e.g. if structure analyzer detected archive format)
                    if analyzer.name == "structure_analyzer" and isinstance(data, dict):
                        metadata.update({
                            "is_archive": data.get("is_archive", False),
                            "detected_mime_type": data.get("detected_mime", metadata.get("detected_mime_type")),
                            "detected_file_type": data.get("detected_format", metadata.get("detected_file_type")),
                            "detected_extension": data.get("detected_extension", "")
                        })
            except Exception as exc:
                logger.error("Analyzer %s encountered an error: %s", analyzer.name, exc, exc_info=True)
                all_findings.append(Finding(
                    category="System",
                    check_name=analyzer.name,
                    status="ERROR",
                    severity="MEDIUM",
                    title=f"Analyzer Execution Notice ({analyzer.name})",
                    explanation=f"Analyzer encountered an issue during inspection: {str(exc)}",
                    evidence={"analyzer": analyzer.name}
                ))

        return combined_data, all_findings


# Global singleton instance
default_registry = AnalyzerRegistry()
