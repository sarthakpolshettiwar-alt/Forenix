"""
Threat Intelligence package for Forenix Module 4.
Provides adapter-based enrichment for file hashes, domains, IPs, and URLs.
"""

from .base import BaseTIProvider
from .cache import ThreatIntelCache
from .manager import ThreatIntelManager

__all__ = [
    "BaseTIProvider",
    "ThreatIntelCache",
    "ThreatIntelManager"
]
