"""Module 4 services package."""
from .intake_service import process_file_intake, IntakeException
from .fingerprint_service import compute_file_hashes
from .file_type_service import identify_file_type
from .archive_service import inspect_zip_archive
from .entropy_service import calculate_file_entropy, calculate_region_entropy
from .analyzer_registry import AnalyzerRegistry, default_registry
from .risk_engine import evaluate_findings, RiskAssessment

__all__ = [
    "process_file_intake",
    "IntakeException",
    "compute_file_hashes",
    "identify_file_type",
    "inspect_zip_archive",
    "calculate_file_entropy",
    "calculate_region_entropy",
    "AnalyzerRegistry",
    "default_registry",
    "evaluate_findings",
    "RiskAssessment"
]
