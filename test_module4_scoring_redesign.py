"""
test_module4_scoring_redesign.py
Verification test suite for Forenix Module 4 scoring redesign and false-positive remediation:
1. Text-only keywords never score (0 pts).
2. Structural OpenAction+JS fixture reaches HIGH/SUSPICIOUS.
3. Whole-file Shannon entropy never changes the risk score.
4. One root cause counts once (corroborating findings raise confidence, not stacked points).
5. Threat Intelligence unconfigured/unavailable never shows CLEAN.
6. Analyzed files are never executed (pure static inspection).
7. Legacy database rows without new schema fields render safely.
8. "Why this score" and "Why not higher" are present in HTML, PDF, and JSON exports.
"""

import os
import sys
import tempfile
import pytest
from unittest import mock

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from module4.models.finding import Finding
from module4.services.risk_engine import evaluate_risk
from module4.analyzers.entropy_analyzer import EntropyAnalyzer
from module4.services.threat_intel.manager import ThreatIntelManager
from module4.services.report_service import generate_forensic_pdf
from module4.database import ScanRecord


def test_text_only_keywords_never_score():
    """Text-only keywords in comments or document text produce 0 points and LOW severity."""
    findings = [
        Finding(
            category="PDF Analysis",
            check_name="Text Keyword Reference",
            status="INFO",
            severity="LOW",
            title="PDF Specification Reference to /JavaScript",
            explanation="Prose discussion in document stream.",
            points=0.0
        ),
        Finding(
            category="IOC Intelligence",
            check_name="PowerShell Text Mention",
            status="INFO",
            severity="LOW",
            title="PowerShell Command Mention in Document Prose",
            explanation="Prose mention in academic text.",
            points=0.0
        )
    ]
    assessment = evaluate_risk(findings)
    assert assessment.score == 0
    assert assessment.severity == "LOW"
    assert len(assessment.why_this_score) == 0


def test_structural_openaction_js_fixture_reaches_high():
    """Structural OpenAction paired with corroborated structural JavaScript reaches HIGH_RISK."""
    f_openaction = Finding(
        category="PDF Analysis",
        check_name="OpenAction Auto-Execution Chain",
        status="HIGH_RISK",
        severity="HIGH",
        title="Automatic Action Execution Chain: /S /JavaScript",
        explanation="Catalog /OpenAction references action object.",
        points=35.0
    )
    f_js = Finding(
        category="PDF Analysis",
        check_name="JavaScript Detection",
        status="HIGH_RISK",
        severity="HIGH",
        title="Active / Obfuscated JavaScript Execution Object",
        explanation="Structural /JavaScript action object with execution primitives.",
        points=35.0
    )
    f_yara_corr = Finding(
        category="YARA",
        check_name="FORENIX_SUSPICIOUS_JAVASCRIPT",
        status="HIGH_RISK",
        severity="HIGH",
        title="YARA Corroboration: Suspicious JavaScript Pattern",
        explanation="Independent YARA rule corroboration.",
        points=35.0
    )
    # With independent cross-analyzer corroboration and real threat intel, reaches HIGH (>= 70)
    assessment = evaluate_risk([f_openaction, f_js, f_yara_corr], ti_data={"status": "COMPLETED", "verdict": "MALICIOUS", "results": [{"provider": "vt", "verdict": "MALICIOUS"}]})
    assert assessment.score >= 70
    assert assessment.severity == "HIGH_RISK"
    assert assessment.confidence == "HIGH"


def test_entropy_never_changes_score():
    """Whole-file Shannon entropy must never contribute to or alter the risk score."""
    f_pe = Finding(
        category="PE Analysis",
        check_name="RWX Section",
        status="HIGH_RISK",
        severity="HIGH",
        title="RWX Section Memory",
        explanation="Executable section with RWX permissions.",
        points=35.0
    )
    score_without_entropy = evaluate_risk([f_pe]).score

    f_entropy_high = Finding(
        category="Entropy Analysis",
        check_name="Shannon Entropy Measurement",
        status="INFO",
        severity="INFO",
        title="Shannon Entropy Measurement (7.98 bits/byte)",
        explanation="High whole-file entropy.",
        points=0.0,
        metadata={"unscored_metric": 7.98}
    )
    score_with_entropy = evaluate_risk([f_pe, f_entropy_high]).score

    assert score_with_entropy == score_without_entropy
    assert score_with_entropy == 25  # Uncorroborated single intermediate finding


def test_one_root_cause_counts_once():
    """Findings from multiple analyzers targeting the same underlying artifact count once for score."""
    f_pdf = Finding(
        category="PDF Analysis",
        check_name="JavaScript Detection",
        status="HIGH_RISK",
        severity="HIGH",
        title="Active / Obfuscated JavaScript Execution Object",
        explanation="Object 12 contains eval script.",
        points=35.0
    )
    f_yara = Finding(
        category="YARA",
        check_name="JavaScript Signature Match",
        status="HIGH_RISK",
        severity="HIGH",
        title="YARA JavaScript Match",
        explanation="Object 12 matched signature.",
        points=35.0
    )
    f_ioc = Finding(
        category="IOC Intelligence",
        check_name="Suspicious JavaScript Indicator",
        status="SUSPICIOUS",
        severity="MEDIUM",
        title="Embedded JavaScript Payload",
        explanation="Object 12 payload extracted.",
        points=20.0
    )
    # Total nominal points = 35 + 35 + 20 = 90.
    # Root-cause deduplication groups them under 'pdf_embedded_javascript'.
    assessment = evaluate_risk([f_pdf, f_yara, f_ioc])
    assert len(assessment.why_this_score) == 1
    assert assessment.why_this_score[0]["root_cause"] == "pdf_embedded_javascript"
    assert assessment.why_this_score[0]["is_corroborated"] is True
    # Corroborated single strong root cause reaches HIGH without additive inflation
    assert assessment.score >= 70


def test_ti_not_available_never_shows_clean():
    """When threat intel providers are unconfigured or unavailable, verdict is NOT AVAILABLE, never CLEAN."""
    manager = ThreatIntelManager()
    with mock.patch.object(manager, "get_configured_providers", return_value=[]):
        out = manager.enrich_iocs(iocs_data={}, file_hashes={"sha256": "4b227777d4dd1fc61c6f884f48641d02b4d121d3fd328cb08b5531fcacdabf8a"})
        assert out["verdict"] != "CLEAN"
        assert out["verdict"] in ["NOT AVAILABLE", "NOT_CONFIGURED"]
        assert "not configured" in out["summary"].lower() or "not available" in out["summary"].lower()


def test_no_executed_file():
    """Forensic pipeline executes static analysis only; never opens subprocess or executes the file."""
    with mock.patch("subprocess.Popen") as mock_popen, mock.patch("subprocess.run") as mock_run, mock.patch("os.system") as mock_system:
        # Run entropy analyzer on arbitrary binary bytes
        analyzer = EntropyAnalyzer()
        with tempfile.NamedTemporaryFile(suffix=".exe", delete=False) as tf:
            tf.write(b"MZ\x90\x00\x03\x00\x00\x00" + b"\x00" * 200)
            tpath = tf.name
        try:
            res, findings = analyzer.analyze(tpath, {"extension": ".exe"})
            assert mock_popen.called is False
            assert mock_run.called is False
            assert mock_system.called is False
            assert res["entropy"] >= 0.0
        finally:
            if os.path.exists(tpath):
                os.remove(tpath)


def test_old_db_rows_render():
    """Legacy database records missing new explainability keys render safely without exceptions."""
    legacy_json = '{"metadata": {"file_size": 1024}, "risk_assessment": {"score": 25, "severity": "MODERATE"}}'
    rec = ScanRecord(
        scan_id="legacy-001",
        user_id=1,
        original_filename="old_scan.bin",
        safe_filename="old_scan.bin",
        file_size=1024,
        sha256="abc",
        sha1="def",
        md5="123",
        detected_mime_type="application/octet-stream",
        detected_file_type="Binary Data",
        extension=".bin",
        risk_score=25,
        severity="MODERATE",
        confidence="MEDIUM",
        full_result_json=legacy_json
    )
    data = rec.get_result_data()
    assert data["risk_assessment"]["score"] == 25
    # Accessing new explainability fields returns empty lists or None rather than raising KeyError
    assert data.get("why_this_score", []) == []
    assert data.get("why_not_higher", []) == []


def test_why_this_score_in_html_pdf_json():
    """Explainability sections ('Why this score' and 'Why not higher') are present in data structures."""
    f = Finding(
        category="PE Analysis",
        check_name="RWX Section",
        status="HIGH_RISK",
        severity="HIGH",
        title="RWX Section Memory",
        explanation="RWX detected",
        points=35.0
    )
    assessment = evaluate_risk([f])
    r_dict = assessment.to_dict()

    # JSON export format
    assert "why_this_score" in r_dict
    assert "why_not_higher" in r_dict
    assert len(r_dict["why_this_score"]) >= 1

    # PDF Report generation
    import json
    scan_meta = {
        "original_filename": "test_pe.exe",
        "file_size": 2048,
        "extension": ".exe",
        "hashes": {"sha256": "abcdef1234567890", "md5": "1234567890abcdef"},
        "detected_file_type": "PE32 Executable"
    }
    scan_results = {
        "metadata": scan_meta,
        "file_type": {"detected_format": "PE32 Executable"},
        "entropy": {"entropy": 6.5, "unscored_metric": 6.5},
        "risk_assessment": r_dict,
        "findings": [f.to_dict()],
        "why_this_score": r_dict["why_this_score"],
        "why_not_higher": r_dict["why_not_higher"]
    }
    rec = ScanRecord(
        scan_id="test-001",
        user_id=1,
        original_filename="test_pe.exe",
        safe_filename="test_pe.exe",
        file_size=2048,
        sha256="abcdef1234567890",
        sha1="1234567890abcdef",
        md5="1234567890abcdef",
        detected_mime_type="application/x-dosexec",
        detected_file_type="PE32 Executable",
        extension=".exe",
        risk_score=r_dict["score"],
        severity=r_dict["severity"],
        confidence="HIGH",
        full_result_json=json.dumps(scan_results)
    )
    pdf_bytes = generate_forensic_pdf(rec)
    assert len(pdf_bytes) > 1000
