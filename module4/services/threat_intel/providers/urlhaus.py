"""
URLhaus API Threat Intelligence Provider Adapter for Forenix Module 4.
Queries abuse.ch URLhaus for malicious URLs, hosts/domains, and payload hashes.
PRIVACY & SECURITY:
- Only looks up indicator values via the official API.
- NEVER contacts or browses extracted target URLs.
- HTTPS only.
"""

from typing import Dict, Any, Set
import logging

from ..base import BaseTIProvider
from ....config import URLHAUS_API_KEY

logger = logging.getLogger(__name__)


class URLhausProvider(BaseTIProvider):
    """Adapter for abuse.ch URLhaus API."""

    @property
    def name(self) -> str:
        return "URLhaus"

    @property
    def supported_ioc_types(self) -> Set[str]:
        return {"URL", "DOMAIN", "SHA256", "MD5"}

    @property
    def requires_api_key(self) -> bool:
        return False  # URLhaus allows public querying without an API key

    def is_configured(self) -> bool:
        # Publicly accessible by default; optional API key enhances limits
        return True

    def lookup(self, ioc_type: str, ioc_value: str) -> Dict[str, Any]:
        """Queries URLhaus API for malicious URLs, domains, or payload hashes."""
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

        headers = {"Accept": "application/json"}
        if URLHAUS_API_KEY and URLHAUS_API_KEY.strip():
            headers["Auth-Key"] = URLHAUS_API_KEY.strip()

        if ioc_type_upper == "URL":
            endpoint = "https://urlhaus-api.abuse.ch/v1/url/"
            form_data = {"url": ioc_value}
        elif ioc_type_upper == "DOMAIN":
            endpoint = "https://urlhaus-api.abuse.ch/v1/host/"
            form_data = {"host": ioc_value.lower()}
        elif ioc_type_upper == "SHA256":
            endpoint = "https://urlhaus-api.abuse.ch/v1/payload/"
            form_data = {"sha256_hash": ioc_value.lower()}
        elif ioc_type_upper == "MD5":
            endpoint = "https://urlhaus-api.abuse.ch/v1/payload/"
            form_data = {"md5_hash": ioc_value.lower()}
        else:
            return self.build_normalized_result(
                ioc_type=ioc_type,
                ioc_value=ioc_value,
                verdict="UNKNOWN",
                confidence=0,
                detections="Unsupported parameter.",
                status="UNSUPPORTED"
            )

        resp, err = self._safe_request(endpoint, method="POST", headers=headers, data=form_data)
        if err:
            return self.build_normalized_result(
                ioc_type=ioc_type,
                ioc_value=ioc_value,
                verdict="UNAVAILABLE",
                confidence=0,
                detections=f"Lookup failed: {err}",
                status="ERROR"
            )

        if not resp or resp.status_code != 200:
            status_code = resp.status_code if resp else "None"
            return self.build_normalized_result(
                ioc_type=ioc_type,
                ioc_value=ioc_value,
                verdict="UNAVAILABLE",
                confidence=0,
                detections=f"URLhaus returned HTTP {status_code}.",
                status="ERROR"
            )

        try:
            payload = resp.json()
            query_status = payload.get("query_status", "").lower()

            if query_status == "ok":
                threat = payload.get("threat") or payload.get("url_status") or "malicious"
                url_count = payload.get("url_count") or 1
                return self.build_normalized_result(
                    ioc_type=ioc_type,
                    ioc_value=ioc_value,
                    verdict="MALICIOUS",
                    confidence=85,
                    detections=f"Flagged as active malware distribution ({threat}, {url_count} URLs)",
                    status="SUCCESS",
                    raw_reference=str(threat)
                )
            elif query_status == "no_results":
                return self.build_normalized_result(
                    ioc_type=ioc_type,
                    ioc_value=ioc_value,
                    verdict="UNKNOWN",
                    confidence=35,
                    detections="No active threat listing found in URLhaus dataset.",
                    status="SUCCESS"
                )
            else:
                return self.build_normalized_result(
                    ioc_type=ioc_type,
                    ioc_value=ioc_value,
                    verdict="UNKNOWN",
                    confidence=20,
                    detections=f"URLhaus status: {query_status}",
                    status="SUCCESS"
                )
        except Exception as exc:
            logger.warning("Error parsing URLhaus response: %s", exc)
            return self.build_normalized_result(
                ioc_type=ioc_type,
                ioc_value=ioc_value,
                verdict="UNAVAILABLE",
                confidence=0,
                detections="Failed to parse URLhaus response JSON.",
                status="PARSE_ERROR"
            )
