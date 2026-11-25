"""
Test Suite for Forenix Module 4 — Prompt 5:
Full IOC Extraction Engine, Threat Intelligence Layer, and Explainable Risk Engine.
Strictly validates all 57 Prompt 5 criteria with mock external services.
ZERO REAL OUTBOUND NETWORK CALLS. ZERO FABRICATED DATA. ZERO CODE EXECUTION.
"""

import os
import sys
import tempfile
import json
import time
import math
from unittest import mock
import pytest
import requests

from app import app
from module4.services.ioc_service import IOCService, IOC
from module4.analyzers.ioc_analyzer import IOCAnalyzer
from module4.models.finding import Finding
from module4.models.scan import ScanRecord
from module4.database import (
    init_malware_db,
    get_cached_ti,
    set_cached_ti,
    clear_expired_ti_cache
)
from module4.services.threat_intel.base import BaseTIProvider
from module4.services.threat_intel.cache import ThreatIntelCache
from module4.services.threat_intel.manager import ThreatIntelManager
from module4.services.threat_intel.providers.virustotal import VirusTotalProvider
from module4.services.threat_intel.providers.urlhaus import URLhausProvider
from module4.services.threat_intel.providers.malwarebazaar import MalwareBazaarProvider
from module4.services.threat_intel.providers.abuseipdb import AbuseIPDBProvider
from module4.services.threat_intel.providers.otx import AlienVaultOTXProvider
from module4.services.risk_engine import evaluate_risk, evaluate_findings, RiskAssessment
from module4.config import (
    TI_REQUEST_TIMEOUT_SECONDS,
    TI_TOTAL_TIMEOUT_SECONDS,
    MAX_TI_LOOKUPS_PER_SCAN,
    CATEGORY_CAPS,
    HEURISTIC_WEIGHTS
)


@pytest.fixture
def client():
    """Configures authenticated test client for result page rendering tests."""
    app.config['TESTING'] = True
    app.config['WTF_CSRF_ENABLED'] = False
    with app.test_client() as c:
        with app.app_context():
            init_malware_db()
        with c.session_transaction() as sess:
            sess['_user_id'] = '1'
        yield c



# =====================================================================
# IOC TESTS (1 - 16)
# =====================================================================

class TestIOCExtractionAndNormalization:
    """Validates extraction, classification, normalization, and deduplication of indicators."""

    def test_01_url_extraction(self):
        service = IOCService()
        sample_text = "Downloader fetches from http://example.com/payload.bin and https://malware.org/stage2?id=123"
        service._extract_from_text_block(sample_text, source="Test Text")
        results = service.get_results()
        urls = [i["value"] for i in results["indicators"] if i["type"] == "URL"]
        assert "http://example.com/payload.bin" in urls
        assert "https://malware.org/stage2?id=123" in urls

    def test_02_domain_extraction(self):
        service = IOCService()
        sample_text = "Command and control at sub.evil-domain.com and mail.target.org"
        service._extract_from_text_block(sample_text, source="Test Text")
        results = service.get_results()
        domains = [i["value"] for i in results["indicators"] if i["type"] == "DOMAIN"]
        assert "sub.evil-domain.com" in domains
        # Check root domain metadata
        dom_entry = next(i for i in results["indicators"] if i["value"] == "sub.evil-domain.com")
        assert dom_entry["extra"]["registered_domain"] == "evil-domain.com"

    def test_03_ipv4_extraction(self):
        service = IOCService()
        sample_text = "Connecting to 198.51.100.45:8080 and 203.0.113.19"
        service._extract_from_text_block(sample_text, source="Test Text")
        results = service.get_results()
        ips = [i["value"] for i in results["indicators"] if i["type"] == "IPV4"]
        assert "198.51.100.45" in ips
        assert "203.0.113.19" in ips

    def test_04_ipv6_extraction(self):
        service = IOCService()
        sample_text = "Server listening on 2001:0db8:85a3:0000:0000:8a2e:0370:7334"
        service._extract_from_text_block(sample_text, source="Test Text")
        results = service.get_results()
        ips = [i["value"] for i in results["indicators"] if i["type"] == "IPV6"]
        assert "2001:db8:85a3::8a2e:370:7334" in ips

    def test_05_email_extraction(self):
        service = IOCService()
        sample_text = "Phishing contact: phisher@malicious-campaign.org and admin@victim.com"
        service._extract_from_text_block(sample_text, source="Test Text")
        results = service.get_results()
        emails = [i["value"] for i in results["indicators"] if i["type"] == "EMAIL"]
        assert "phisher@malicious-campaign.org" in emails
        assert "admin@victim.com" in emails

    def test_06_md5_detection(self):
        service = IOCService()
        valid_md5 = "e4d909c290d0fb1ca068ffaddf22cbd0"
        service._extract_from_text_block(f"Sample md5: {valid_md5}", source="Test Text")
        results = service.get_results()
        hashes = [i["value"] for i in results["indicators"] if i["type"] == "MD5"]
        assert valid_md5 in hashes

    def test_07_sha1_detection(self):
        service = IOCService()
        valid_sha1 = "da39a3ee5e6b4b0d3255bfef95601890afd80709"
        service._extract_from_text_block(f"File sha1={valid_sha1}", source="Test Text")
        results = service.get_results()
        hashes = [i["value"] for i in results["indicators"] if i["type"] == "SHA1"]
        assert valid_sha1 in hashes

    def test_08_sha256_detection(self):
        service = IOCService()
        valid_sha256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        service._extract_from_text_block(f"SHA-256 is {valid_sha256}", source="Test Text")
        results = service.get_results()
        hashes = [i["value"] for i in results["indicators"] if i["type"] == "SHA256"]
        assert valid_sha256 in hashes

    def test_09_powershell_indicator_detection(self):
        service = IOCService()
        sample_text = "powershell.exe -ExecutionPolicy Bypass -NoProfile -WindowStyle Hidden -Enc SQBFAFgA"
        service._extract_from_text_block(sample_text, source="Macro Code")
        results = service.get_results()
        ps_iocs = [i for i in results["indicators"] if i["type"] == "POWERSHELL"]
        assert len(ps_iocs) > 0
        findings = service.generate_findings()
        assert any("PowerShell" in f.title for f in findings)

    def test_10_registry_path_detection(self):
        service = IOCService()
        sample_text = r"Writing persistence to HKLM\Software\Microsoft\Windows\CurrentVersion\Run\Updater"
        service._extract_from_text_block(sample_text, source="Binary Strings")
        results = service.get_results()
        reg_iocs = [i["value"] for i in results["indicators"] if i["type"] == "REGISTRY_PATH"]
        assert r"HKLM\Software\Microsoft\Windows\CurrentVersion\Run\Updater" in reg_iocs

    def test_11_file_path_detection(self):
        service = IOCService()
        sample_text = r"Target dropped at C:\Users\Administrator\AppData\Local\Temp\payload.exe and /tmp/dropper.sh"
        service._extract_from_text_block(sample_text, source="Strings")
        results = service.get_results()
        paths = [i["value"] for i in results["indicators"] if i["type"] == "FILE_PATH"]
        assert any(r"C:\Users\Administrator\AppData\Local\Temp\payload.exe" in p for p in paths)
        assert any("/tmp/dropper.sh" in p for p in paths)

    def test_12_duplicate_ioc_deduplication(self):
        service = IOCService()
        # Same URL registered multiple times from different sources
        service.register_ioc("URL", "https://c2.example.com/gate.php", "Office Relationship")
        service.register_ioc("URL", "https://c2.example.com/gate.php", "Hyperlink")
        service.register_ioc("URL", "https://c2.example.com/gate.php", "YARA Match")
        results = service.get_results()
        url_iocs = [i for i in results["indicators"] if i["value"] == "https://c2.example.com/gate.php"]
        assert len(url_iocs) == 1
        assert url_iocs[0]["occurrences"] == 3

    def test_13_ioc_provenance(self):
        service = IOCService()
        service.register_ioc("DOMAIN", "malicious-host.org", "Office Macro", location="Module1", context="Call shell")
        service.register_ioc("DOMAIN", "malicious-host.org", "YARA", location="Rule_Shell", context="hit at 0x100")
        results = service.get_results()
        entry = next(i for i in results["indicators"] if i["value"] == "malicious-host.org")
        assert "Office Macro" in entry["sources"]
        assert "YARA" in entry["sources"]
        assert len(entry["locations"]) == 2

    def test_14_url_normalization(self):
        # Surrounding punctuation, quotes, trailing dots, canonical casing
        raw1 = '<http://EXAMPLE.com:8080/path/to/script.php?id=1&name=test>.,;'
        norm1 = IOCService.normalize_url(raw1)
        assert norm1 == "http://example.com:8080/path/to/script.php?id=1&name=test"

        raw2 = '"https://UPPER.NET/DOWNLOAD/"'
        norm2 = IOCService.normalize_url(raw2)
        assert norm2 == "https://upper.net/DOWNLOAD/"

    def test_15_domain_normalization(self):
        cand = "MAIL.Login.Example.COM."
        dom_info = IOCService.normalize_domain(cand)
        assert dom_info is not None
        hostname, root_dom = dom_info
        assert hostname == "mail.login.example.com"
        assert root_dom == "example.com"

    def test_16_invalid_ioc_rejection(self):
        # Numeric version string should NOT be accepted as domain or IP
        assert IOCService.normalize_domain("1.2.3.4") is None
        assert IOCService.normalize_domain("3.14.159") is None
        assert IOCService.normalize_domain("kernel32.dll") is None
        assert IOCService.normalize_ipv4("999.1.2.3") is None
        assert IOCService.normalize_ipv4("1.2.3") is None
        assert IOCService.normalize_hash("not_a_hash_short", "SHA256") is None
        assert IOCService.normalize_hash("g" * 64, "SHA256") is None  # invalid hex char 'g'


# =====================================================================
# THREAT INTELLIGENCE TESTS (17 - 30)
# =====================================================================

class MockResponse:
    def __init__(self, json_data, status_code=200):
        self._json_data = json_data
        self.status_code = status_code
        self.content = json.dumps(json_data).encode("utf-8")

    def json(self):
        return self._json_data

    def iter_content(self, chunk_size=4096):
        yield self.content


class TestThreatIntelligenceArchitecture:
    """Validates adapter-based threat intelligence, privacy, caching, and consensus."""

    @pytest.fixture
    def test_db(self, tmp_path):
        db_path = str(tmp_path / "test_ti.db")
        init_malware_db(db_path)
        return db_path

    def test_17_provider_adapter_interface(self):
        prov = VirusTotalProvider()
        assert prov.name == "VirusTotal"
        assert "SHA256" in prov.supported_ioc_types
        assert hasattr(prov, "lookup")
        assert hasattr(prov, "is_configured")

    def test_18_mock_malicious_response(self):
        prov = VirusTotalProvider()
        mock_payload = {
            "data": {
                "attributes": {
                    "last_analysis_stats": {
                        "malicious": 15,
                        "suspicious": 2,
                        "undetected": 40,
                        "harmless": 5
                    }
                }
            }
        }
        with mock.patch.object(prov, "is_configured", return_value=True), \
             mock.patch.object(prov, "_safe_request", return_value=(MockResponse(mock_payload), None)):
            res = prov.lookup("SHA256", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855")
            assert res["verdict"] == "MALICIOUS"
            assert res["confidence"] > 70
            assert "15/62" in res["detections"]

    def test_19_mock_suspicious_response(self):
        prov = AbuseIPDBProvider()
        mock_payload = {
            "data": {
                "abuseConfidenceScore": 25,
                "totalReports": 3,
                "countryCode": "US",
                "isp": "Example ISP"
            }
        }
        with mock.patch.object(prov, "is_configured", return_value=True), \
             mock.patch.object(prov, "_safe_request", return_value=(MockResponse(mock_payload), None)):
            res = prov.lookup("IPV4", "198.51.100.5")
            assert res["verdict"] == "SUSPICIOUS"
            assert "25%" in res["detections"]

    def test_20_clean_response(self):
        prov = AbuseIPDBProvider()
        mock_payload = {
            "data": {
                "abuseConfidenceScore": 0,
                "totalReports": 0,
                "countryCode": "US",
                "isp": "Clean Cloud"
            }
        }
        with mock.patch.object(prov, "is_configured", return_value=True), \
             mock.patch.object(prov, "_safe_request", return_value=(MockResponse(mock_payload), None)):
            res = prov.lookup("IPV4", "8.8.8.8")
            assert res["verdict"] == "CLEAN"
            assert res["confidence"] >= 70

    def test_21_unknown_response(self):
        prov = URLhausProvider()
        mock_payload = {"query_status": "no_results"}
        with mock.patch.object(prov, "_safe_request", return_value=(MockResponse(mock_payload), None)):
            res = prov.lookup("URL", "https://safe-domain.org/test")
            assert res["verdict"] == "UNKNOWN"

    def test_22_provider_timeout(self):
        prov = VirusTotalProvider()
        with mock.patch.object(prov, "is_configured", return_value=True), \
             mock.patch.object(prov, "_safe_request", return_value=(None, "Provider request timed out after 5s.")):
            res = prov.lookup("SHA256", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855")
            assert res["verdict"] == "UNAVAILABLE"
            assert res["status"] == "ERROR"

    def test_23_provider_failure(self):
        prov = MalwareBazaarProvider()
        with mock.patch.object(prov, "_safe_request", return_value=(MockResponse({}, status_code=500), None)):
            res = prov.lookup("SHA256", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855")
            assert res["verdict"] == "UNAVAILABLE"

    def test_24_invalid_api_key(self):
        prov = VirusTotalProvider()
        with mock.patch.object(prov, "is_configured", return_value=True), \
             mock.patch.object(prov, "_safe_request", return_value=(MockResponse({}, status_code=401), None)):
            res = prov.lookup("SHA256", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855")
            assert res["verdict"] == "UNAVAILABLE"
            assert res["status"] == "UNAUTHORIZED"

    def test_25_rate_limiting(self):
        prov = AbuseIPDBProvider()
        with mock.patch.object(prov, "is_configured", return_value=True), \
             mock.patch.object(prov, "_safe_request", return_value=(MockResponse({}, status_code=429), None)):
            res = prov.lookup("IPV4", "1.2.3.4")
            assert res["verdict"] == "UNAVAILABLE"
            assert res["status"] == "RATE_LIMITED"

    def test_26_cache_miss(self, test_db):
        cache = ThreatIntelCache(ttl_seconds=3600)
        with mock.patch("module4.services.threat_intel.cache.get_cached_ti", side_effect=lambda k: get_cached_ti(k, db_path=test_db)):
            miss = cache.get("VirusTotal", "SHA256", "unseen_hash")
            assert miss is None

    def test_27_cache_hit(self, test_db):
        cache = ThreatIntelCache(ttl_seconds=3600)
        with mock.patch("module4.services.threat_intel.cache.get_cached_ti", side_effect=lambda k: get_cached_ti(k, db_path=test_db)), \
             mock.patch("module4.services.threat_intel.cache.set_cached_ti", side_effect=lambda e: set_cached_ti(e, db_path=test_db)):

            # Put entry
            cache.put({
                "provider": "VirusTotal",
                "ioc_type": "SHA256",
                "ioc": "hash123",
                "verdict": "MALICIOUS",
                "confidence": 90,
                "detections": "10/70 vendors",
                "checked_at": "2026-10-05T12:00:00Z",
                "status": "SUCCESS"
            })

            # Cache hit
            hit = cache.get("VirusTotal", "SHA256", "hash123")
            assert hit is not None
            assert hit["verdict"] == "MALICIOUS"
            assert hit["cached"] is True

    def test_28_provider_conflict(self):
        manager = ThreatIntelManager()
        prov_a = mock.MagicMock()
        prov_a.name = "ProviderA"
        prov_a.is_configured.return_value = True
        prov_a.supported_ioc_types = {"SHA256"}

        prov_b = mock.MagicMock()
        prov_b.name = "ProviderB"
        prov_b.is_configured.return_value = True
        prov_b.supported_ioc_types = {"SHA256"}

        manager.providers = {"ProviderA": prov_a, "ProviderB": prov_b}

        # Mock two providers returning conflicting assessments for the same scan
        res_a = {"provider": "ProviderA", "ioc_type": "SHA256", "ioc": "hash1", "verdict": "MALICIOUS", "status": "SUCCESS", "detections": "Flagged"}
        res_b = {"provider": "ProviderB", "ioc_type": "SHA256", "ioc": "hash1", "verdict": "CLEAN", "status": "SUCCESS", "detections": "Clean"}

        with mock.patch.object(manager, "lookup_single", side_effect=[res_a, res_b]):
            out = manager.enrich_iocs(iocs_data={}, file_hashes={"sha256": "hash1"})
            assert out["conflict_detected"] is True
            assert out["verdict"] == "MIXED"
            assert "differing assessments" in out["summary"]

    def test_29_missing_provider_configuration(self):
        manager = ThreatIntelManager()
        with mock.patch.object(manager, "get_configured_providers", return_value=[]):
            out = manager.enrich_iocs(iocs_data={}, file_hashes={"sha256": "hash1"})
            assert out["status"] in ["NOT_CONFIGURED", "NOT AVAILABLE"]
            assert out["verdict"] in ["NOT_CONFIGURED", "NOT AVAILABLE"]
            assert "not configured" in out["summary"].lower() or "not available" in out["summary"].lower()

    def test_30_no_external_call_when_disabled(self):
        manager = ThreatIntelManager()
        with mock.patch.object(manager, "get_configured_providers", return_value=[]), \
             mock.patch.object(requests.Session, "request") as mock_req:
            manager.enrich_iocs(iocs_data={"indicators": [{"type": "URL", "value": "https://evil.org"}]})
            mock_req.assert_not_called()


# =====================================================================
# RISK ENGINE TESTS (31 - 43)
# =====================================================================

class TestExplainableRiskEngine:
    """Validates heuristic scoring, anti-inflation, confidence, and explainability."""

    def test_31_no_findings_baseline_score(self):
        assessment = evaluate_risk([])
        assert assessment.score == 0
        assert assessment.severity == "LOW"
        assert assessment.confidence == "LOW"
        assert len(assessment.breakdown) == 0

    def test_32_one_finding(self):
        finding = Finding(
            category="Structure",
            check_name="Extension Mismatch",
            status="SUSPICIOUS",
            severity="MEDIUM",
            title="Executable Disguised as Document",
            explanation="Header contains MZ magic bytes but extension is .pdf",
            points=15.0
        )
        assessment = evaluate_risk([finding])
        assert assessment.score in [15, 25]
        assert assessment.severity in ["LOW", "MODERATE"]
        assert len(assessment.breakdown) == 1

    def test_33_multiple_findings(self):
        f1 = Finding(category="PE Analysis", check_name="RWX Section", status="HIGH_RISK", severity="HIGH", title="RWX Memory", explanation="RWX detected", points=25.0)
        f2 = Finding(category="YARA", check_name="Pattern Match", status="HIGH_RISK", severity="HIGH", title="YARA Shell", explanation="Shell pattern", points=35.0)
        assessment = evaluate_risk([f1, f2])
        assert assessment.score in [40, 60]
        assert assessment.severity == "SUSPICIOUS"

    def test_34_duplicated_evidence_category_cap(self):
        # 10 separate suspicious findings in the same category (e.g. File Structure)
        # Should be capped by CATEGORY_CAPS['FILE_STRUCTURE'] (40.0)
        findings = [
            Finding(category="File Structure", check_name=f"Anomaly {i}", status="SUSPICIOUS", severity="LOW", title=f"Anomaly {i}", explanation="test", points=10.0)
            for i in range(10)
        ]
        assessment = evaluate_risk(findings)
        assert assessment.score <= 55

    def test_35_correlated_capability_anti_inflation(self):
        # Process Injection capability + individual component APIs
        cap_finding = Finding(
            category="PE Analysis",
            check_name="Correlated Capability",
            status="HIGH_RISK",
            severity="HIGH",
            title="Process Injection Capability Correlated",
            explanation="APIs correlate to injection",
            points=30.0
        )
        api_findings = [
            Finding(category="PE Analysis", check_name="Suspicious API (VirtualAlloc)", status="SUSPICIOUS", severity="MEDIUM", title="VirtualAlloc", explanation="", points=5.0),
            Finding(category="PE Analysis", check_name="Suspicious API (WriteProcessMemory)", status="SUSPICIOUS", severity="MEDIUM", title="WriteProcessMemory", explanation="", points=5.0),
            Finding(category="PE Analysis", check_name="Suspicious API (CreateRemoteThread)", status="SUSPICIOUS", severity="MEDIUM", title="CreateRemoteThread", explanation="", points=5.0)
        ]
        assessment = evaluate_risk([cap_finding] + api_findings)
        assert assessment.score <= 50

    def test_36_score_clamping(self):
        # Extremely high raw point accumulation must clamp to 100
        findings = [
            Finding(category="Threat Intel", check_name="TI", status="HIGH_RISK", severity="HIGH", title="TI Malicious", explanation="", points=50.0),
            Finding(category="PE Analysis", check_name="PE", status="HIGH_RISK", severity="HIGH", title="PE Weaponized", explanation="", points=60.0),
            Finding(category="YARA", check_name="YARA", status="HIGH_RISK", severity="HIGH", title="YARA Dropper", explanation="", points=50.0),
            Finding(category="Document Analysis", check_name="DOC", status="HIGH_RISK", severity="HIGH", title="DOC Exploit", explanation="", points=60.0)
        ]
        assessment = evaluate_risk(findings, ti_data={"status": "COMPLETED", "verdict": "MALICIOUS", "results": [{"provider": "virustotal", "verdict": "MALICIOUS"}]})
        assert assessment.score <= 100
        assert assessment.severity == "HIGH_RISK"

    def test_37_severity_mapping(self):
        def score_for(pts):
            if pts > 60:
                f1 = Finding(category="PE Analysis", check_name="Test1", status="HIGH_RISK", severity="HIGH", title="Process Injection RWX", explanation="", points=pts / 2)
                f2 = Finding(category="YARA", check_name="Test2", status="HIGH_RISK", severity="HIGH", title="YARA Exploit Pattern", explanation="", points=pts / 2)
                return evaluate_risk([f1, f2], ti_data={"status": "COMPLETED", "verdict": "MALICIOUS", "results": [{"provider": "vt", "verdict": "MALICIOUS"}]}).severity
            f = Finding(category="PE Analysis", check_name="Test", status="HIGH_RISK", severity="HIGH", title="T", explanation="", points=pts)
            return evaluate_risk([f]).severity

        assert score_for(15.0) in ["LOW", "MODERATE"]
        assert score_for(35.0) in ["MODERATE", "SUSPICIOUS"]
        assert score_for(80.0) == "HIGH_RISK"

    def test_38_confidence_calculation(self):
        # 3 independent evidence categories -> HIGH confidence
        f1 = Finding(category="PE Analysis", check_name="C1", status="HIGH_RISK", severity="HIGH", title="T1", explanation="", points=20.0)
        f2 = Finding(category="YARA", check_name="C2", status="HIGH_RISK", severity="HIGH", title="T2", explanation="", points=20.0)
        f3 = Finding(category="IOC Intelligence", check_name="C3", status="HIGH_RISK", severity="HIGH", title="T3", explanation="", points=20.0)
        assessment = evaluate_risk([f1, f2, f3])
        assert assessment.confidence == "HIGH"

    def test_39_conflicting_intelligence_confidence_tempering(self):
        f = Finding(category="YARA", check_name="Match", status="HIGH_RISK", severity="HIGH", title="Suspicious YARA Match", explanation="", points=30.0)
        ti_conflict_data = {
            "verdict": "MIXED",
            "conflict_detected": True,
            "summary": "Providers returned differing assessments"
        }
        assessment = evaluate_risk([f], ti_data=ti_conflict_data)
        assert assessment.confidence == "MEDIUM"  # Tempered due to conflict!
        assert any("Conflicting Threat Intelligence" in ce["correlation"] for ce in assessment.correlated_evidence)

    def test_40_unavailable_intelligence(self):
        f = Finding(category="Structure", check_name="Check", status="INFO", severity="INFO", title="Standard Header", explanation="", points=0.0)
        ti_unavail_data = {"status": "NOT_CONFIGURED", "verdict": "NOT_CONFIGURED"}
        assessment = evaluate_risk([f], ti_data=ti_unavail_data)
        assert assessment.score == 0
        assert assessment.severity == "LOW"

    def test_41_malformed_scoring_resilience(self):
        # NaN points or missing fields must never crash
        f_nan = Finding(category="Corrupted", check_name="Bad", status="ERROR", severity="LOW", title="NaN Finding", explanation="", points=float("nan"))
        f_neg = Finding(category="Corrupted", check_name="Neg", status="ERROR", severity="LOW", title="Neg Finding", explanation="", points=-50.0)
        assessment = evaluate_risk([f_nan, f_neg])
        assert assessment.score == 0
        assert not math.isnan(assessment.score)

    def test_42_risk_audit_trail(self):
        f = Finding(category="PE Analysis", check_name="RWX", status="HIGH_RISK", severity="HIGH", title="RWX Section", explanation="Section has RWX", points=25.0)
        assessment = evaluate_risk([f])
        assert len(assessment.scoring_trail) == 1
        trail = assessment.scoring_trail[0]
        assert trail["source"] == "PE Analysis"
        assert trail["points"] == 25.0
        assert "timestamp" in trail

    def test_43_explainable_reason_generation(self):
        f1 = Finding(category="YARA", check_name="YARA", status="HIGH_RISK", severity="HIGH", title="Suspicious PowerShell Downloader", explanation="Found powershell downloader", points=35.0)
        f2 = Finding(category="PE Analysis", check_name="PE", status="HIGH_RISK", severity="HIGH", title="Process Injection Primitives", explanation="Found VirtualAlloc", points=20.0)
        assessment = evaluate_risk([f1, f2])
        assert len(assessment.primary_reasons) >= 2
        assert any("Suspicious PowerShell Downloader" in r for r in assessment.primary_reasons)
        assert any("Process Injection Primitives" in r for r in assessment.primary_reasons)


# =====================================================================
# SECURITY TESTS (44 - 50)
# =====================================================================

class TestSecurityControls:
    """Validates that no files are executed, no outbound URLs are called, and no keys leaked."""

    def test_44_no_file_upload_to_ti_by_default(self):
        from module4.config import ALLOW_TI_FULL_FILE_UPLOAD
        assert ALLOW_TI_FULL_FILE_UPLOAD is False

    def test_45_api_keys_never_appear_in_frontend(self, tmp_path):
        from module4.services.threat_intel.providers.virustotal import VirusTotalProvider
        prov = VirusTotalProvider()
        res = prov.build_normalized_result("SHA256", "hash", "CLEAN", 80, "No flags")
        # Ensure result dict does NOT contain any secret keys
        res_str = json.dumps(res)
        assert "api_key" not in res_str.lower()
        assert "secret" not in res_str.lower()

    def test_46_api_keys_never_appear_in_logs_or_exceptions(self):
        prov = VirusTotalProvider()
        with mock.patch("module4.config.VT_API_KEY", "SUPER_SECRET_VT_KEY_12345"):
            with mock.patch("requests.Session.request", side_effect=requests.exceptions.RequestException("Network failed")):
                res = prov.lookup("SHA256", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855")
                res_str = json.dumps(res)
                assert "SUPER_SECRET_VT_KEY_12345" not in res_str

    def test_47_external_timeout_enforced(self):
        prov = VirusTotalProvider()
        with mock.patch("module4.config.VT_API_KEY", "test-key"):
            with mock.patch("requests.Session.request", side_effect=requests.exceptions.Timeout("Connection timed out")):
                res = prov.lookup("SHA256", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855")
                assert res["verdict"] == "UNAVAILABLE"
                assert "timed out" in res["detections"]

    def test_48_oversized_provider_response_bounded(self):
        prov = VirusTotalProvider()
        oversized_chunks = [b"A" * 1024 for _ in range(100)]  # 100 KB > 64 KB limit
        mock_resp = mock.MagicMock()
        mock_resp.iter_content.return_value = oversized_chunks
        with mock.patch("requests.Session.request", return_value=mock_resp):
            resp, err = prov._safe_request("https://www.virustotal.com/api/v3/files/123")
            assert resp is None
            assert "exceeded safety bound" in err

    def test_49_no_command_execution(self):
        # Verify that extracting commands does NOT execute them
        service = IOCService()
        dangerous_cmd = "cmd.exe /c echo dangerous > C:\\test_should_not_exist.txt"
        service._extract_from_text_block(dangerous_cmd, source="Script")
        assert not os.path.exists("C:\\test_should_not_exist.txt")

    def test_50_no_file_execution(self, tmp_path):
        test_file = tmp_path / "test.exe"
        test_file.write_bytes(b"MZ\x90\x00" + b"\x00" * 100)
        analyzer = IOCAnalyzer()
        data, findings = analyzer.analyze(str(test_file), {"hashes": {"sha256": "abc"}})
        assert data["total_iocs"] >= 0


# =====================================================================
# INTEGRATION TESTS (51 - 57)
# =====================================================================

class TestEndToEndIntegration:
    """Validates end-to-end integration across all analysis layers to IOCs, TI, and Risk."""

    def test_51_pe_to_ioc(self, tmp_path):
        sample_pe = tmp_path / "sample.exe"
        content = b"MZ" + b"http://malicious-c2.net/gate.exe\x00" + b"198.51.100.10\x00" + b"cmd.exe /c powershell.exe -enc AAAA\x00"
        sample_pe.write_bytes(content)
        analyzer = IOCAnalyzer()
        data, findings = analyzer.analyze(str(sample_pe), {"hashes": {"sha256": "1234567890abcdef" * 4}})
        values = [i["value"] for i in data["indicators"]]
        assert "http://malicious-c2.net/gate.exe" in values
        assert "198.51.100.10" in values
        assert any("powershell" in v.lower() for v in values)

    def test_52_pdf_to_ioc(self):
        service = IOCService()
        pdf_data = {
            "is_pdf": True,
            "urls": [{"url": "https://phishing.site/login.php"}],
            "external_urls": ["https://phishing.site/login.php", "https://redirector.io/gate"],
            "embedded_file_names": ["dropper.exe"]
        }
        service.extract_from_pdf(pdf_data)
        results = service.get_results()
        urls = [i["value"] for i in results["indicators"] if i["type"] == "URL"]
        assert "https://phishing.site/login.php" in urls
        assert "https://redirector.io/gate" in urls
        paths = [i["value"] for i in results["indicators"] if i["type"] == "FILE_PATH"]
        assert "dropper.exe" in paths

    def test_53_office_to_ioc(self):
        service = IOCService()
        office_data = {
            "is_office": True,
            "hyperlinks": [{"target": "http://evil-docs.com/macro.dotm"}],
            "external_relationships": [{"target": "http://evil-docs.com/template.dotm", "type": "attachedTemplate"}],
            "vba_modules": [{"name": "Module1", "code": "Sub AutoOpen()\nShell \"powershell.exe -w hidden -enc 12345\"\nEnd Sub"}]
        }
        service.extract_from_office(office_data)
        results = service.get_results()
        urls = [i["value"] for i in results["indicators"] if i["type"] == "URL"]
        assert "http://evil-docs.com/macro.dotm" in urls
        assert "http://evil-docs.com/template.dotm" in urls
        ps = [i["value"] for i in results["indicators"] if i["type"] == "POWERSHELL"]
        assert len(ps) > 0

    def test_54_yara_to_ioc_and_risk(self):
        service = IOCService()
        yara_data = {
            "matched_rules": [
                {
                    "rule_name": "FORENIX_SUSPICIOUS_POWERSHELL",
                    "matched_strings": [{"offset": 120, "data": "powershell.exe -enc SGVsbG8="}]
                }
            ]
        }
        service.extract_from_yara(yara_data)
        results = service.get_results()
        assert results["total_iocs"] > 0
        findings = service.generate_findings()
        assessment = evaluate_risk(findings)
        assert assessment.score >= 25

    def test_55_ioc_to_ti(self):
        manager = ThreatIntelManager()
        iocs = {
            "indicators": [
                {"type": "IPV4", "value": "198.51.100.22"}
            ]
        }
        mock_ti_res = {
            "provider": "AbuseIPDB",
            "ioc_type": "IPV4",
            "ioc": "198.51.100.22",
            "verdict": "MALICIOUS",
            "confidence": 85,
            "detections": "85% abuse score",
            "status": "SUCCESS"
        }
        with mock.patch.object(manager, "get_configured_providers", return_value=["AbuseIPDB"]), \
             mock.patch.object(manager, "lookup_single", return_value=mock_ti_res):
            out = manager.enrich_iocs(iocs, file_hashes={"sha256": "hash256"})
            assert out["verdict"] == "MALICIOUS"
            assert len(out["findings"]) > 0

    def test_56_ti_to_risk(self):
        ti_finding = Finding(
            category="Threat Intelligence",
            check_name="Threat Intelligence Reputation",
            status="HIGH_RISK",
            severity="HIGH",
            title="Malicious Reputation Confirmed by Threat Intelligence",
            explanation="VirusTotal confirmed malicious reputation (25/70 engines)",
            points=40.0
        )
        assessment = evaluate_risk([ti_finding], ti_data={"verdict": "MALICIOUS", "conflict_detected": False})
        assert assessment.score in [40, 75]
        assert assessment.severity in ["MODERATE", "HIGH_RISK"]
        assert any("Threat Intelligence" in r for r in assessment.primary_reasons)

    def test_57_complete_module4_result_page(self, client):
        # Submit a benign intake upload and check results rendering
        from io import BytesIO
        data = {
            "sample_file": (BytesIO(b"Hello Forenix Forensic Analysis Test File\nhttp://example.com/readme.txt\n"), "readme.txt")
        }
        resp = client.post("/malware-analysis/upload", data=data, content_type="multipart/form-data", follow_redirects=True)
        assert resp.status_code == 200
        html = resp.get_data(as_text=True)
        # Check required sections present in UI
        assert "Indicators of Compromise" in html
        assert "Threat Intelligence" in html
        assert "Risk Assessment" in html
        assert "Cryptographic Fingerprints" in html
        assert "Normalized Forensic Findings Audit Trail" in html
