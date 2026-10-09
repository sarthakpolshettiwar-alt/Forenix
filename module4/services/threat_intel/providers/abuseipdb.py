"""
AbuseIPDB v2 API Threat Intelligence Provider Adapter for Forenix Module 4.
Queries AbuseIPDB for IPv4 and IPv6 abuse reports and confidence scores.
PRIVACY & SECURITY:
- Only IP addresses are queried.
- Keys are kept server-side only.
- HTTPS only.
"""

from typing import Dict, Any, Set
import logging

import os
from ..base import BaseTIProvider
from .... import config

logger = logging.getLogger(__name__)


class AbuseIPDBProvider(BaseTIProvider):
    """Adapter for AbuseIPDB API v2."""

    @property
    def name(self) -> str:
        return "AbuseIPDB"

    @property
    def supported_ioc_types(self) -> Set[str]:
        return {"IPV4", "IPV6"}

    def is_configured(self) -> bool:
        key = getattr(config, "ABUSEIPDB_API_KEY", "") or os.environ.get("ABUSEIPDB_API_KEY", "")
        return bool(key and key.strip())

    def lookup(self, ioc_type: str, ioc_value: str) -> Dict[str, Any]:
        """Queries AbuseIPDB API v2 for IP reputation."""
        api_key = getattr(config, "ABUSEIPDB_API_KEY", "") or os.environ.get("ABUSEIPDB_API_KEY", "")
        if not self.is_configured():
            return self.build_normalized_result(
                ioc_type=ioc_type,
                ioc_value=ioc_value,
                verdict="UNAVAILABLE",
                confidence=0,
                detections="AbuseIPDB API key not configured.",
                status="NOT_CONFIGURED"
            )

        ioc_type_upper = ioc_type.upper()
        if ioc_type_upper not in self.supported_ioc_types:
            return self.build_normalized_result(
                ioc_type=ioc_type,
                ioc_value=ioc_value,
                verdict="UNKNOWN",
                confidence=0,
                detections=f"Unsupported IOC type: {ioc_type}",
                status="UNSUPPORTED"
            )

        endpoint = "https://api.abuseipdb.com/api/v2/check"
        params = {
            "ipAddress": ioc_value.strip(),
            "maxAgeInDays": 90,
            "verbose": ""
        }
        headers = {
            "Key": api_key.strip(),
            "Accept": "application/json"
        }

        resp, err = self._safe_request(endpoint, method="GET", headers=headers, params=params)
        if err:
            return self.build_normalized_result(
                ioc_type=ioc_type,
                ioc_value=ioc_value,
                verdict="UNAVAILABLE",
                confidence=0,
                detections=f"Lookup failed: {err}",
                status="ERROR"
            )

        if not resp:
            return self.build_normalized_result(
                ioc_type=ioc_type,
                ioc_value=ioc_value,
                verdict="UNAVAILABLE",
                confidence=0,
                detections="Empty response from AbuseIPDB.",
                status="ERROR"
            )

        if resp.status_code in {401, 403}:
            return self.build_normalized_result(
                ioc_type=ioc_type,
                ioc_value=ioc_value,
                verdict="UNAVAILABLE",
                confidence=0,
                detections="AbuseIPDB authentication failed: invalid API key.",
                status="UNAUTHORIZED"
            )
        elif resp.status_code == 429:
            return self.build_normalized_result(
                ioc_type=ioc_type,
                ioc_value=ioc_value,
                verdict="UNAVAILABLE",
                confidence=0,
                detections="AbuseIPDB rate limit exceeded.",
                status="RATE_LIMITED"
            )
        elif resp.status_code != 200:
            return self.build_normalized_result(
                ioc_type=ioc_type,
                ioc_value=ioc_value,
                verdict="UNAVAILABLE",
                confidence=0,
                detections=f"AbuseIPDB returned HTTP {resp.status_code}.",
                status="ERROR"
            )

        try:
            payload = resp.json()
            data = payload.get("data", {})
            score = int(data.get("abuseConfidenceScore", 0))
            total_reports = data.get("totalReports", 0)
            country = data.get("countryCode") or "Unknown"
            isp = data.get("isp") or "Unknown ISP"

            detection_str = f"{score}% confidence score ({total_reports} reports, {isp} - {country})"

            if score >= 50:
                verdict = "MALICIOUS"
                confidence = max(50, score)
            elif score >= 15:
                verdict = "SUSPICIOUS"
                confidence = max(40, score)
            elif score == 0:
                verdict = "CLEAN"
                confidence = 80
            else:
                verdict = "UNKNOWN"
                confidence = 30

            return self.build_normalized_result(
                ioc_type=ioc_type,
                ioc_value=ioc_value,
                verdict=verdict,
                confidence=confidence,
                detections=detection_str,
                status="SUCCESS",
                raw_reference=str(score)
            )
        except Exception as exc:
            logger.warning("Error parsing AbuseIPDB response: %s", exc)
            return self.build_normalized_result(
                ioc_type=ioc_type,
                ioc_value=ioc_value,
                verdict="UNAVAILABLE",
                confidence=0,
                detections="Failed to parse AbuseIPDB response JSON.",
                status="PARSE_ERROR"
            )
