"""
Local SQLite-backed cache manager for Forenix Threat Intelligence lookups.
Ensures repeated queries do not hit external rate limits or networks.
"""

from typing import Optional, Dict, Any
from datetime import datetime, timezone, timedelta
import logging

from ...database import get_cached_ti, set_cached_ti
from ...config import TI_CACHE_TTL_SECONDS

logger = logging.getLogger(__name__)


class ThreatIntelCache:
    """Manages persistence and retrieval of cached Threat Intelligence verdicts."""

    def __init__(self, ttl_seconds: int = TI_CACHE_TTL_SECONDS):
        self.ttl_seconds = ttl_seconds

    @staticmethod
    def build_cache_key(provider: str, ioc_type: str, ioc_value: str) -> str:
        """Derives a normalized canonical cache key."""
        return f"{provider.strip().lower()}:{ioc_type.strip().upper()}:{ioc_value.strip().lower()}"

    def get(self, provider: str, ioc_type: str, ioc_value: str) -> Optional[Dict[str, Any]]:
        """Retrieves a cached result if present and unexpired."""
        cache_key = self.build_cache_key(provider, ioc_type, ioc_value)
        try:
            cached = get_cached_ti(cache_key)
            if cached:
                return {
                    "provider": cached["provider"],
                    "ioc_type": cached["ioc_type"],
                    "ioc": cached["ioc_value"],
                    "verdict": cached["verdict"],
                    "confidence": cached["confidence"],
                    "detections": cached["detections"],
                    "checked_at": cached["checked_at_utc"],
                    "expires_at": cached["expires_at_utc"],
                    "raw_reference": cached.get("raw_reference", ""),
                    "status": cached.get("status", "CACHED"),
                    "cached": True
                }
        except Exception as exc:
            logger.warning("Error querying TI cache: %s", exc)
        return None

    def put(self, result: Dict[str, Any]) -> None:
        """Persists a fresh lookup result into the local cache."""
        try:
            cache_key = self.build_cache_key(
                result["provider"],
                result["ioc_type"],
                result["ioc"]
            )
            now = datetime.now(timezone.utc)
            expires = now + timedelta(seconds=self.ttl_seconds)

            entry = {
                "cache_key": cache_key,
                "provider": result["provider"],
                "ioc_type": result["ioc_type"],
                "ioc_value": result["ioc"],
                "verdict": result.get("verdict", "UNKNOWN"),
                "confidence": result.get("confidence", 0),
                "detections": result.get("detections", ""),
                "checked_at_utc": result.get("checked_at", now.isoformat()),
                "expires_at_utc": expires.isoformat(),
                "raw_reference": result.get("raw_reference", ""),
                "status": result.get("status", "SUCCESS")
            }
            set_cached_ti(entry)
        except Exception as exc:
            logger.warning("Error saving entry to TI cache: %s", exc)
