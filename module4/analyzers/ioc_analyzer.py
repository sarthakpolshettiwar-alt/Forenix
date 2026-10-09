"""
IOC Static Analyzer for Forenix Module 4.
Extracts, classifies, normalizes, and deduplicates Indicators of Compromise (IOCs).
"""

from typing import Dict, Any, List, Tuple
import logging

from .base import BaseAnalyzer
from ..models.finding import Finding
from ..services.ioc_service import IOCService

logger = logging.getLogger(__name__)


class IOCAnalyzer(BaseAnalyzer):
    """Forensic analyzer extracting indicators of compromise across sample streams and analysis metadata."""

    @property
    def name(self) -> str:
        return "ioc_analyzer"

    @property
    def description(self) -> str:
        return "Extracts and normalizes URLs, IPs, domains, emails, hashes, paths, registry, and command indicators."

    def can_analyze(self, file_path: str, metadata: Dict[str, Any]) -> bool:
        # IOC extraction applies universally to all ingested files
        return True

    def analyze(self, file_path: str, metadata: Dict[str, Any]) -> Tuple[Dict[str, Any], List[Finding]]:
        ioc_service = IOCService()

        # 1. Register sample's own cryptographic hashes from metadata
        hashes = metadata.get("hashes", {})
        if hashes:
            if hashes.get("sha256"):
                ioc_service.register_ioc("SHA256", hashes["sha256"].lower(), "File Intake", location="File Header")
            if hashes.get("sha1"):
                ioc_service.register_ioc("SHA1", hashes["sha1"].lower(), "File Intake", location="File Header")
            if hashes.get("md5"):
                ioc_service.register_ioc("MD5", hashes["md5"].lower(), "File Intake", location="File Header")

        # 2. Extract from any prior analyzer data passed via metadata
        analyzers_data = metadata.get("analyzers_data", {})
        if "pe_analyzer" in analyzers_data:
            ioc_service.extract_from_pe(analyzers_data["pe_analyzer"])
        if "pdf_analyzer" in analyzers_data:
            ioc_service.extract_from_pdf(analyzers_data["pdf_analyzer"])
        if "office_analyzer" in analyzers_data:
            ioc_service.extract_from_office(analyzers_data["office_analyzer"])
        if "archive_analyzer" in analyzers_data:
            ioc_service.extract_from_archive(analyzers_data["archive_analyzer"])
        if "yara_analyzer" in analyzers_data:
            ioc_service.extract_from_yara(analyzers_data["yara_analyzer"])

        # 3. Extract strings directly from raw file bytes
        ioc_service.extract_from_raw_file(file_path)

        data = ioc_service.get_results()
        findings = ioc_service.generate_findings()

        return data, findings
