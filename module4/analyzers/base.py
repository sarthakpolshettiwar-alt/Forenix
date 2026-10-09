"""
Base analyzer interface for Forenix Module 4.
All static analysis workers implement this contract to ensure modularity and extensibility.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, List, Tuple
from ..models.finding import Finding


class BaseAnalyzer(ABC):
    """Abstract base class for all Module 4 static forensic analyzers."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable unique identifier for this analyzer."""
        pass

    @property
    def description(self) -> str:
        """Brief summary of the analyzer's forensic scope."""
        return ""

    @abstractmethod
    def can_analyze(self, file_path: str, metadata: Dict[str, Any]) -> bool:
        """Determines whether this analyzer is applicable for the given sample."""
        pass

    @abstractmethod
    def analyze(self, file_path: str, metadata: Dict[str, Any]) -> Tuple[Dict[str, Any], List[Finding]]:
        """
        Executes static analysis on the target file.
        Returns:
            Tuple of:
            - structured_data: JSON-serializable dictionary with analyzer metrics
            - findings: List of normalized Finding instances
        """
        pass
