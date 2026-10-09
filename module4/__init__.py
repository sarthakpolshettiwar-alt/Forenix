"""
Forenix Module 4: Malware Analysis & File Threat Intelligence.
Provides secure static file inspection, structural validation, defensive archive analysis,
and Shannon entropy analysis.
"""

from .routes import module4_bp
from .models.scan import ScanRecord
from .models.finding import Finding
from .services.intake_service import process_file_intake
from .services.analyzer_registry import AnalyzerRegistry, default_registry
from .database import init_malware_db

__all__ = [
    "module4_bp",
    "ScanRecord",
    "Finding",
    "process_file_intake",
    "AnalyzerRegistry",
    "default_registry",
    "init_malware_db"
]
