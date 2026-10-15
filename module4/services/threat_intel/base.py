"""
Base Threat Intelligence Provider contract for Forenix Module 4.
All external threat intelligence services implement this adapter interface.
CRITICAL SAFETY & PRIVACY:
- HTTPS only for all provider communications.
- Strict connection and read timeouts.
- Never upload full user file binaries by default.
- Never make outbound requests to extracted suspicious URLs.
- Never expose API keys to logs, clients, or exceptions.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Set, Optional, Tuple
from datetime import datetime, timezone
import logging
import requests

from ...config import TI_REQUEST_TIMEOUT_SECONDS

logger = logging.getLogger(__name__)

# Max allowable response payload from any external TI service (64 KB)
MAX_RESPONSE_SIZE_BYTES = 64 * 1024


class BaseTIProvider(ABC):
    """Abstract adapter defining standard Threat Intelligence provider behavior."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Provider identifier (e.g. VirusTotal, URLhaus)."""
        pass

    @property
    @abstractmethod
    def supported_ioc_types(self) -> Set[str]:
        """Set of supported IOC types (e.g. {'SHA256', 'MD5', 'IPV4', 'DOMAIN'})."""
        pass

    @property
    def requires_api_key(self) -> bool:
        """Indicates whether this provider mandates an API key for operation."""
        return True

    @abstractmethod
    def is_configured(self) -> bool:
        """Returns True if the provider is ready for queries (e.g. key is set)."""
        pass

    @abstractmethod
    def lookup(self, ioc_type: str, ioc_value: str) -> Dict[str, Any]:
        """
        Executes external lookup and returns normalized response dictionary.
        Must NEVER throw unhandled exceptions.
        """
        pass

    def build_normalized_result(
        self,
        ioc_type: str,
        ioc_value: str,
        verdict: str,
        confidence: int,
        detections: str,
        status: str = "SUCCESS",
        raw_reference: Optional[str] = None
    ) -> Dict[str, Any]:
        """Constructs a schema-conforming normalized threat intelligence result."""
        valid_verdicts = {"MALICIOUS", "SUSPICIOUS", "CLEAN", "UNKNOWN", "UNAVAILABLE"}
        norm_verdict = verdict.upper() if verdict.upper() in valid_verdicts else "UNKNOWN"
        checked_at = datetime.now(timezone.utc).isoformat()

        return {
            "provider": self.name,
            "ioc_type": ioc_type,
            "ioc": ioc_value,
            "verdict": norm_verdict,
            "confidence": max(0, min(100, int(confidence))),
            "detections": detections,
            "checked_at": checked_at,
            "raw_reference": (raw_reference or "")[:1024],
            "status": status
        }

    def _safe_request(
        self,
        url: str,
        method: str = "GET",
        headers: Optional[Dict[str, str]] = None,
        params: Optional[Dict[str, Any]] = None,
        data: Optional[Dict[str, Any]] = None,
        json_data: Optional[Dict[str, Any]] = None,
        timeout: Optional[int] = None
    ) -> Tuple[Optional[requests.Response], Optional[str]]:
        """
        Executes a secure outbound HTTPS request with bounded reading and error handling.
        Returns:
            Tuple of (Response object or None, error_string or None)
        """
        import ipaddress
        from urllib.parse import urlparse

        try:
            parsed = urlparse(url)
        except Exception:
            return None, "Invalid URL structure."

        if parsed.scheme.lower() != "https":
            return None, f"Insecure protocol '{parsed.scheme}': HTTPS is strictly required for TI communications."

        hostname = (parsed.hostname or "").lower().strip()
        if not hostname:
            return None, "Missing destination host in request."

        # Strict allowlist of authorized external threat intelligence provider hosts
        ALLOWED_TI_HOSTS = {
            "www.virustotal.com",
            "virustotal.com",
            "urlhaus-api.abuse.ch",
            "mb-api.abuse.ch",
            "api.abuseipdb.com",
            "otx.alienvault.com"
        }

        # Check for loopback, local, or private IP destinations (SSRF defense)
        if hostname in {"localhost", "127.0.0.1", "::1", "169.254.169.254"}:
            return None, f"SSRF blocked: Access to loopback/metadata address '{hostname}' is forbidden."

        try:
            ip_obj = ipaddress.ip_address(hostname)
            if ip_obj.is_private or ip_obj.is_loopback or ip_obj.is_link_local or ip_obj.is_reserved:
                return None, f"SSRF blocked: Outbound request to private/reserved IP '{hostname}' is strictly forbidden."
        except ValueError:
            pass  # Hostname is a domain name, not an IP address

        if hostname not in ALLOWED_TI_HOSTS:
            return None, f"SSRF blocked: Unauthorized TI destination host '{hostname}'. Only allowlisted providers may be contacted."

        req_timeout = timeout or TI_REQUEST_TIMEOUT_SECONDS
        clean_headers = dict(headers or {})
        
        # User-agent header
        clean_headers.setdefault("User-Agent", "Forenix-Threat-Intelligence/1.0")

        try:
            session = requests.Session()
            response = session.request(
                method=method.upper(),
                url=url,
                headers=clean_headers,
                params=params,
                data=data,
                json=json_data,
                timeout=req_timeout,
                stream=True
            )

            # Enforce bounded payload reading to prevent DoS from oversized responses
            content_chunks = []
            bytes_read = 0
            for chunk in response.iter_content(chunk_size=4096):
                if not chunk:
                    break
                bytes_read += len(chunk)
                if bytes_read > MAX_RESPONSE_SIZE_BYTES:
                    return None, f"Response size exceeded safety bound of {MAX_RESPONSE_SIZE_BYTES} bytes."
                content_chunks.append(chunk)

            # Re-assemble body safely
            response._content = b"".join(content_chunks)
            return response, None

        except requests.exceptions.Timeout:
            return None, f"Provider request timed out after {req_timeout}s."
        except requests.exceptions.ConnectionError:
            return None, "Provider connection failed or network is unreachable."
        except requests.exceptions.RequestException as req_err:
            # Mask any accidental sensitive query parameters or keys
            return None, f"HTTP request failed: {type(req_err).__name__}"
        except Exception as exc:
            return None, f"Unexpected error during TI lookup: {type(exc).__name__}"
