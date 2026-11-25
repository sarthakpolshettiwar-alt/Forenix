"""
Threat Intelligence Manager for Forenix Module 4.
Orchestrates adapter-based lookups, local caching, deduplication, rate limits, and multi-provider consensus.
CRITICAL SAFETY & PRIVACY:
- Only hashes or network indicators are queried; file contents are NEVER uploaded.
- Extracted URLs are NEVER visited or fetched.
- Quotas and timeouts are strictly enforced so static scans never hang.
- Static analysis NEVER fails if threat intelligence is unavailable.
"""

import time
from typing import Dict, Any, List, Optional, Set, Tuple
import logging

from .base import BaseTIProvider
from .cache import ThreatIntelCache
from .providers.virustotal import VirusTotalProvider
from .providers.urlhaus import URLhausProvider
from .providers.malwarebazaar import MalwareBazaarProvider
from .providers.abuseipdb import AbuseIPDBProvider
from .providers.otx import AlienVaultOTXProvider

from ...config import (
    TI_TOTAL_TIMEOUT_SECONDS,
    MAX_TI_LOOKUPS_PER_SCAN,
    TI_PROVIDERS_ENABLED
)
from ...models.finding import Finding

logger = logging.getLogger(__name__)


class ThreatIntelManager:
    """Coordinates threat intelligence enrichment across pluggable external providers."""

    def __init__(self, cache: Optional[ThreatIntelCache] = None):
        self.cache = cache or ThreatIntelCache()
        self.providers: Dict[str, BaseTIProvider] = {}
        self._register_default_providers()

    def _register_default_providers(self) -> None:
        """Instantiates and registers supported provider adapters."""
        all_providers = [
            VirusTotalProvider(),
            URLhausProvider(),
            MalwareBazaarProvider(),
            AbuseIPDBProvider(),
            AlienVaultOTXProvider()
        ]
        for prov in all_providers:
            # Check if provider name is permitted by TI_PROVIDERS_ENABLED configuration
            key = prov.name.lower().replace(" ", "")
            if any(p in key or key in p for p in TI_PROVIDERS_ENABLED):
                self.providers[prov.name] = prov

    def register_provider(self, provider: BaseTIProvider) -> None:
        """Allows registering custom or mock providers for testing."""
        self.providers[provider.name] = provider

    def get_configured_providers(self) -> List[str]:
        """Returns names of providers that have required credentials or open access."""
        return [p.name for p in self.providers.values() if p.is_configured()]

    def is_any_configured(self) -> bool:
        """Returns True if at least one provider is configured."""
        return len(self.get_configured_providers()) > 0

    def lookup_single(self, provider_name: str, ioc_type: str, ioc_value: str) -> Optional[Dict[str, Any]]:
        """Queries a single provider with local caching."""
        prov = self.providers.get(provider_name)
        if not prov or not prov.is_configured():
            return None

        # 1. Check local cache
        cached = self.cache.get(prov.name, ioc_type, ioc_value)
        if cached:
            return cached

        # 2. External query
        try:
            result = prov.lookup(ioc_type, ioc_value)
            # Store in cache if successful or valid unknown
            if result and result.get("status") in {"SUCCESS", "NOT_FOUND"}:
                self.cache.put(result)
            return result
        except Exception as exc:
            logger.error("Provider %s lookup error for %s: %s", prov.name, ioc_value, exc)
            return {
                "provider": prov.name,
                "ioc_type": ioc_type,
                "ioc": ioc_value,
                "verdict": "UNAVAILABLE",
                "confidence": 0,
                "detections": f"Provider error: {type(exc).__name__}",
                "checked_at": "",
                "status": "ERROR"
            }

    def enrich_iocs(
        self,
        iocs_data: Dict[str, Any],
        file_hashes: Optional[Dict[str, str]] = None
    ) -> Dict[str, Any]:
        """
        Enriches extracted indicators and file hashes with threat intelligence.
        Returns:
            Dict containing enriched results, provider consensus, and generated findings.
        """
        configured_providers = self.get_configured_providers()

        # If no threat intelligence providers are configured, exit gracefully
        if not configured_providers:
            return {
                "status": "NOT AVAILABLE",
                "configured_providers": [],
                "total_lookups": 0,
                "results": [],
                "verdict": "NOT AVAILABLE",
                "summary": "External threat intelligence was NOT AVAILABLE (API keys unconfigured). Local forensic inspection remains authoritative.",
                "findings": []
            }

        start_time = time.monotonic()
        total_queries = 0
        enriched_results: List[Dict[str, Any]] = []
        queried_keys: Set[Tuple[str, str, str]] = set()

        # 1. Prioritize Primary File Cryptographic Hashes (Safe hash lookup, ZERO file upload)
        hashes = file_hashes or {}
        hash_priority = [
            ("SHA256", hashes.get("sha256")),
            ("MD5", hashes.get("md5")),
            ("SHA1", hashes.get("sha1"))
        ]

        for ioc_type, val in hash_priority:
            if not val:
                continue
            for prov_name, prov in self.providers.items():
                if not prov.is_configured() or ioc_type not in prov.supported_ioc_types:
                    continue
                q_key = (prov_name, ioc_type, val.lower())
                if q_key in queried_keys:
                    continue

                if total_queries >= MAX_TI_LOOKUPS_PER_SCAN:
                    break
                if (time.monotonic() - start_time) > TI_TOTAL_TIMEOUT_SECONDS:
                    break

                queried_keys.add(q_key)
                total_queries += 1
                res = self.lookup_single(prov_name, ioc_type, val)
                if res:
                    enriched_results.append(res)

        # 2. Enrich Extracted Network Indicators (IPs, Domains, URLs)
        indicators = iocs_data.get("indicators", []) if isinstance(iocs_data, dict) else []
        for ind in indicators:
            if total_queries >= MAX_TI_LOOKUPS_PER_SCAN:
                break
            if (time.monotonic() - start_time) > TI_TOTAL_TIMEOUT_SECONDS:
                break

            i_type = ind.get("type", "").upper()
            i_val = ind.get("value", "")
            if not i_val or i_type not in {"IPV4", "DOMAIN", "URL", "SHA256", "MD5"}:
                continue

            for prov_name, prov in self.providers.items():
                if not prov.is_configured() or i_type not in prov.supported_ioc_types:
                    continue
                q_key = (prov_name, i_type, i_val.lower())
                if q_key in queried_keys:
                    continue

                if total_queries >= MAX_TI_LOOKUPS_PER_SCAN:
                    break
                if (time.monotonic() - start_time) > TI_TOTAL_TIMEOUT_SECONDS:
                    break

                queried_keys.add(q_key)
                total_queries += 1
                res = self.lookup_single(prov_name, i_type, i_val)
                if res:
                    enriched_results.append(res)

        # 3. Analyze Consensus and Detect Contradictions
        verdicts = [r.get("verdict", "UNKNOWN") for r in enriched_results if r.get("status") in {"SUCCESS", "CACHED"}]
        has_malicious = "MALICIOUS" in verdicts
        has_suspicious = "SUSPICIOUS" in verdicts
        has_clean = "CLEAN" in verdicts
        malicious_count = sum(1 for v in verdicts if v == "MALICIOUS")

        consensus_verdict = "UNKNOWN"
        summary = "No decisive reputation records were returned."
        conflict_detected = False

        if has_malicious and has_clean:
            # Explicit contradiction between providers
            consensus_verdict = "MIXED"
            conflict_detected = True
            summary = "Providers returned differing assessments (some clean, some malicious)."
        elif has_malicious:
            consensus_verdict = "MALICIOUS"
            if malicious_count > 1:
                summary = f"Multiple independent threat intelligence providers ({malicious_count}) confirmed malicious reputation."
            else:
                summary = "One threat intelligence provider flagged sample or associated indicator as malicious."
        elif has_suspicious:
            consensus_verdict = "SUSPICIOUS"
            summary = "Threat intelligence services reported suspicious reputation or elevated abuse scores."
        elif has_clean:
            clean_providers = sorted(list({r.get('provider', 'provider') for r in enriched_results if r.get('verdict') == 'CLEAN'}))
            consensus_verdict = "NO_DETECTIONS"
            summary = f"No detections reported by {', '.join(clean_providers)} (does not establish verified clean status)."
        elif not verdicts:
            consensus_verdict = "NOT AVAILABLE"
            summary = "External threat intelligence was NOT AVAILABLE (providers timed out, rate limited, or unreachable)."

        # 4. Generate Normalized Findings
        findings: List[Finding] = []
        if consensus_verdict in {"MALICIOUS", "MIXED"}:
            mal_detections = [f"{r['provider']} ({r['ioc_type']}: {r['detections']})" for r in enriched_results if r.get("verdict") == "MALICIOUS"]
            findings.append(Finding(
                category="Threat Intelligence",
                check_name="Threat Intelligence Reputation",
                status="HIGH_RISK",
                severity="HIGH",
                title="Malicious Reputation Confirmed by Threat Intelligence",
                explanation=summary,
                evidence={
                    "consensus": consensus_verdict,
                    "detections": mal_detections,
                    "conflict_detected": conflict_detected
                },
                points=40.0
            ))
        elif consensus_verdict == "SUSPICIOUS":
            susp_detections = [f"{r['provider']} ({r['ioc_type']}: {r['detections']})" for r in enriched_results if r.get("verdict") == "SUSPICIOUS"]
            findings.append(Finding(
                category="Threat Intelligence",
                check_name="Threat Intelligence Reputation",
                status="SUSPICIOUS",
                severity="MEDIUM",
                title="Suspicious Reputation Flagged by Threat Intelligence",
                explanation=summary,
                evidence={
                    "consensus": consensus_verdict,
                    "detections": susp_detections
                },
                points=20.0
            ))

        status_msg = "ENRICHED"
        if total_queries >= MAX_TI_LOOKUPS_PER_SCAN:
            status_msg = "LIMIT_REACHED"

        return {
            "status": status_msg,
            "configured_providers": configured_providers,
            "total_lookups": len(enriched_results),
            "results": enriched_results,
            "verdict": consensus_verdict,
            "conflict_detected": conflict_detected,
            "summary": summary,
            "findings": findings
        }
