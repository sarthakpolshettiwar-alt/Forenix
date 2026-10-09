"""
VirusTotal v3 API Threat Intelligence Provider Adapter for Forenix Module 4.
Performs lookups for hashes, IPs, domains, and URLs.
PRIVACY & SECURITY:
- Only looks up cryptographic hashes or network indicators via the official VT API.
- NEVER uploads full binary files.
- NEVER requests or connects to extracted target URLs.
- Keys are kept server-side only.
"""

import base64
from typing import Dict, Any, Set
import logging

import os
from ..base import BaseTIProvider
from .... import config

logger = logging.getLogger(__name__)


class VirusTotalProvider(BaseTIProvider):
    """Adapter for VirusTotal API v3."""

    @property
    def name(self) -> str:
        return "VirusTotal"

    @property
    def supported_ioc_types(self) -> Set[str]:
        return {"SHA256", "MD5", "SHA1", "IPV4", "DOMAIN", "URL"}

    def is_configured(self) -> bool:
        key = getattr(config, "VT_API_KEY", "") or os.environ.get("VT_API_KEY") or os.environ.get("VIRUSTOTAL_API_KEY", "")
        return bool(key and key.strip())

    def lookup(self, ioc_type: str, ioc_value: str) -> Dict[str, Any]:
        """Queries VirusTotal API v3 for the requested indicator."""
        api_key = getattr(config, "VT_API_KEY", "") or os.environ.get("VT_API_KEY") or os.environ.get("VIRUSTOTAL_API_KEY", "")
        if not self.is_configured():
            return self.build_normalized_result(
                ioc_type=ioc_type,
                ioc_value=ioc_value,
                verdict="UNAVAILABLE",
                confidence=0,
                detections="VirusTotal API key not configured.",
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

        # Build endpoint URL based on indicator type
        if ioc_type_upper in {"SHA256", "MD5", "SHA1"}:
            endpoint = f"https://www.virustotal.com/api/v3/files/{ioc_value.lower()}"
        elif ioc_type_upper == "IPV4":
            endpoint = f"https://www.virustotal.com/api/v3/ip_addresses/{ioc_value}"
        elif ioc_type_upper == "DOMAIN":
            endpoint = f"https://www.virustotal.com/api/v3/domains/{ioc_value.lower()}"
        elif ioc_type_upper == "URL":
            # VT URL identifier: base64 encoded URL without trailing padding
            url_id = base64.urlsafe_b64encode(ioc_value.encode("utf-8")).decode("utf-8").strip("=")
            endpoint = f"https://www.virustotal.com/api/v3/urls/{url_id}"
        else:
            endpoint = f"https://www.virustotal.com/api/v3/files/{ioc_value}"

        headers = {
            "x-apikey": api_key.strip(),
            "Accept": "application/json"
        }

        resp, err = self._safe_request(endpoint, method="GET", headers=headers)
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
                detections="Empty response from VirusTotal.",
                status="ERROR"
            )

        # Handle HTTP status codes
        if resp.status_code == 404:
            return self.build_normalized_result(
                ioc_type=ioc_type,
                ioc_value=ioc_value,
                verdict="UNKNOWN",
                confidence=40,
                detections="No recorded detections in VirusTotal dataset.",
                status="SUCCESS"
            )
        elif resp.status_code in {401, 403}:
            return self.build_normalized_result(
                ioc_type=ioc_type,
                ioc_value=ioc_value,
                verdict="UNAVAILABLE",
                confidence=0,
                detections="VirusTotal authentication failed: invalid or restricted API key.",
                status="UNAUTHORIZED"
            )
        elif resp.status_code == 429:
            return self.build_normalized_result(
                ioc_type=ioc_type,
                ioc_value=ioc_value,
                verdict="UNAVAILABLE",
                confidence=0,
                detections="VirusTotal API quota or rate limit exceeded.",
                status="RATE_LIMITED"
            )
        elif resp.status_code != 200:
            return self.build_normalized_result(
                ioc_type=ioc_type,
                ioc_value=ioc_value,
                verdict="UNAVAILABLE",
                confidence=0,
                detections=f"VirusTotal responded with HTTP {resp.status_code}.",
                status="ERROR"
            )

        # Parse JSON
        try:
            payload = resp.json()
            data = payload.get("data", {})
            attributes = data.get("attributes", {})
            stats = attributes.get("last_analysis_stats", {})
            
            malicious = stats.get("malicious", 0)
            suspicious = stats.get("suspicious", 0)
            undetected = stats.get("undetected", 0)
            harmless = stats.get("harmless", 0)
            total = malicious + suspicious + undetected + harmless

            detection_str = f"{malicious}/{total} security vendors flagged as malicious"

            if malicious >= 3:
                verdict = "MALICIOUS"
                confidence = min(100, 60 + malicious * 2)
            elif malicious >= 1 or suspicious >= 2:
                verdict = "SUSPICIOUS"
                confidence = 65
            elif (undetected + harmless) > 0 and malicious == 0 and suspicious == 0:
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
                raw_reference=str(stats)
            )
        except Exception as exc:
            logger.warning("Error parsing VirusTotal response: %s", exc)
            return self.build_normalized_result(
                ioc_type=ioc_type,
                ioc_value=ioc_value,
                verdict="UNAVAILABLE",
                confidence=0,
                detections="Failed to parse VirusTotal response JSON.",
                status="PARSE_ERROR"
            )
