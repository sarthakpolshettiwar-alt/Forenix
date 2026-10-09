"""
AlienVault OTX API Threat Intelligence Provider Adapter for Forenix Module 4.
Queries AlienVault Open Threat Exchange for pulses on files, IPs, domains, and URLs.
PRIVACY & SECURITY:
- Only indicators are transmitted to OTX.
- NEVER contacts or executes target URLs or files.
- Keys are kept server-side only.
"""

from typing import Dict, Any, Set
import logging

import os
from ..base import BaseTIProvider
from .... import config

logger = logging.getLogger(__name__)


class AlienVaultOTXProvider(BaseTIProvider):
    """Adapter for AlienVault OTX API."""

    @property
    def name(self) -> str:
        return "AlienVault OTX"

    @property
    def supported_ioc_types(self) -> Set[str]:
        return {"IPV4", "DOMAIN", "SHA256", "MD5", "URL"}

    def is_configured(self) -> bool:
        key = getattr(config, "OTX_API_KEY", "") or os.environ.get("OTX_API_KEY", "")
        return bool(key and key.strip())

    def lookup(self, ioc_type: str, ioc_value: str) -> Dict[str, Any]:
        """Queries AlienVault OTX API for threat pulses."""
        api_key = getattr(config, "OTX_API_KEY", "") or os.environ.get("OTX_API_KEY", "")
        if not self.is_configured():
            return self.build_normalized_result(
                ioc_type=ioc_type,
                ioc_value=ioc_value,
                verdict="UNAVAILABLE",
                confidence=0,
                detections="AlienVault OTX API key not configured.",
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

        if ioc_type_upper in {"SHA256", "MD5"}:
            endpoint = f"https://otx.alienvault.com/api/v1/indicators/file/{ioc_value.lower()}/general"
        elif ioc_type_upper == "IPV4":
            endpoint = f"https://otx.alienvault.com/api/v1/indicators/IPv4/{ioc_value}/general"
        elif ioc_type_upper == "DOMAIN":
            endpoint = f"https://otx.alienvault.com/api/v1/indicators/domain/{ioc_value.lower()}/general"
        elif ioc_type_upper == "URL":
            endpoint = f"https://otx.alienvault.com/api/v1/indicators/url/{ioc_value}/general"
        else:
            return self.build_normalized_result(
                ioc_type=ioc_type,
                ioc_value=ioc_value,
                verdict="UNKNOWN",
                confidence=0,
                detections="Unsupported indicator type.",
                status="UNSUPPORTED"
            )

        headers = {
            "X-OTX-API-KEY": api_key.strip(),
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
                detections="Empty response from AlienVault OTX.",
                status="ERROR"
            )

        if resp.status_code in {401, 403}:
            return self.build_normalized_result(
                ioc_type=ioc_type,
                ioc_value=ioc_value,
                verdict="UNAVAILABLE",
                confidence=0,
                detections="AlienVault OTX authentication failed: invalid API key.",
                status="UNAUTHORIZED"
            )
        elif resp.status_code == 404:
            return self.build_normalized_result(
                ioc_type=ioc_type,
                ioc_value=ioc_value,
                verdict="UNKNOWN",
                confidence=40,
                detections="Indicator not present in AlienVault OTX database.",
                status="SUCCESS"
            )
        elif resp.status_code != 200:
            return self.build_normalized_result(
                ioc_type=ioc_type,
                ioc_value=ioc_value,
                verdict="UNAVAILABLE",
                confidence=0,
                detections=f"AlienVault OTX returned HTTP {resp.status_code}.",
                status="ERROR"
            )

        try:
            payload = resp.json()
            pulse_info = payload.get("pulse_info", {})
            pulse_count = int(pulse_info.get("count", 0))

            if pulse_count >= 3:
                verdict = "MALICIOUS"
                confidence = min(100, 60 + pulse_count * 5)
            elif pulse_count >= 1:
                verdict = "SUSPICIOUS"
                confidence = 60
            elif pulse_count == 0:
                verdict = "CLEAN"
                confidence = 70
            else:
                verdict = "UNKNOWN"
                confidence = 30

            pulses = pulse_info.get("pulses", [])
            pulse_names = [p.get("name", "") for p in pulses if p.get("name")][:2]
            name_suffix = f" ({', '.join(pulse_names)})" if pulse_names else ""
            detection_str = f"{pulse_count} active threat pulses{name_suffix}"

            return self.build_normalized_result(
                ioc_type=ioc_type,
                ioc_value=ioc_value,
                verdict=verdict,
                confidence=confidence,
                detections=detection_str,
                status="SUCCESS",
                raw_reference=str(pulse_count)
            )
        except Exception as exc:
            logger.warning("Error parsing AlienVault OTX response: %s", exc)
            return self.build_normalized_result(
                ioc_type=ioc_type,
                ioc_value=ioc_value,
                verdict="UNAVAILABLE",
                confidence=0,
                detections="Failed to parse AlienVault OTX response JSON.",
                status="PARSE_ERROR"
            )
