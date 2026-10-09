"""
Explainable Risk Engine & Evidence Correlator for Forenix Module 4.
Calculates transparent heuristic risk scores (0-100), severity levels, and confidence ratings
based solely on verifiable forensic evidence.
CRITICAL MANDATE:
- Risk scoring is HEURISTIC evidence correlation for triage.
- It is NOT a scientifically calibrated malware probability.
- Never display fake percentages or unsubstantiated certainty.
- Duplicate evidence is clustered and capped to prevent inflation.
"""

from typing import List, Dict, Any, Optional, Set
import math
from datetime import datetime, timezone
import logging

from ..models.finding import Finding
from ..config import (
    SEVERITY_THRESHOLDS,
    CATEGORY_CAPS,
    HEURISTIC_WEIGHTS,
    RISK_WEIGHTS_DISCLAIMER
)

logger = logging.getLogger(__name__)


class RiskAssessment:
    """Encapsulates the transparent evaluation of forensic findings and correlated intelligence."""

    def __init__(
        self,
        score: int,
        severity: str,
        confidence: str,
        breakdown: List[Dict[str, Any]],
        summary: str,
        primary_reasons: Optional[List[str]] = None,
        correlated_evidence: Optional[List[Dict[str, Any]]] = None,
        scoring_trail: Optional[List[Dict[str, Any]]] = None
    ):
        self.score: int = score
        self.severity: str = severity
        self.confidence: str = confidence
        self.breakdown: List[Dict[str, Any]] = breakdown
        self.summary: str = summary
        self.primary_reasons: List[str] = primary_reasons or []
        self.correlated_evidence: List[Dict[str, Any]] = correlated_evidence or []
        self.scoring_trail: List[Dict[str, Any]] = scoring_trail or []
        self.disclaimer: str = RISK_WEIGHTS_DISCLAIMER

    def to_dict(self) -> Dict[str, Any]:
        return {
            "score": self.score,
            "severity": self.severity,
            "confidence": self.confidence,
            "breakdown": self.breakdown,
            "summary": self.summary,
            "primary_reasons": self.primary_reasons,
            "correlated_evidence": self.correlated_evidence,
            "scoring_trail": self.scoring_trail,
            "disclaimer": self.disclaimer
        }


def _map_category_to_cap_key(category: str) -> str:
    """Normalizes finding category name to configuration cap key."""
    cat_upper = category.upper()
    if "PE" in cat_upper:
        return "PE"
    if "PDF" in cat_upper or "OFFICE" in cat_upper or "DOCUMENT" in cat_upper:
        return "DOCUMENT"
    if "ARCHIVE" in cat_upper:
        return "ARCHIVE"
    if "YARA" in cat_upper:
        return "YARA"
    if "IOC" in cat_upper or "INDICATOR" in cat_upper:
        return "IOC"
    if "THREAT" in cat_upper or "INTEL" in cat_upper:
        return "THREAT_INTEL"
    return "FILE_STRUCTURE"


def evaluate_risk(
    findings: List[Finding],
    iocs_data: Optional[Dict[str, Any]] = None,
    ti_data: Optional[Dict[str, Any]] = None
) -> RiskAssessment:
    """
    Evaluates static findings, extracted IOCs, and Threat Intelligence enrichment
    to derive an explainable, auditable risk assessment.
    Prevents duplicate evidence inflation and generates evidence-driven primary reasons.
    """
    timestamp = datetime.now(timezone.utc).isoformat()
    raw_breakdown: List[Dict[str, Any]] = []
    scoring_trail: List[Dict[str, Any]] = []

    # 1. Anti-Inflation: Cluster and Deduplicate Related PE API Findings
    # If a correlated capability (e.g. Process Injection) fired, cap individual API points
    has_pe_process_injection = any(
        f.category == "PE Analysis" and "Process Injection" in f.title
        for f in findings
    )
    api_points_accumulated = 0.0
    api_cluster_cap = HEURISTIC_WEIGHTS.get("pe_api_cluster_cap", 25.0)

    # Track points per category to enforce category caps
    category_totals: Dict[str, float] = {}

    for finding in findings:
        pts = finding.points
        if pts <= 0.0 or math.isnan(pts):
            continue

        cap_key = _map_category_to_cap_key(finding.category)
        rule_name = f"{finding.category}::{finding.check_name}"

        # Anti-inflation logic for PE Suspicious APIs vs Process Injection Capability
        if finding.category == "PE Analysis" and "Suspicious API" in finding.check_name:
            if has_pe_process_injection:
                # Diminish individual API weight when high-level capability is already counted
                pts = min(pts, 2.0)
            if api_points_accumulated + pts > api_cluster_cap:
                pts = max(0.0, api_cluster_cap - api_points_accumulated)
            api_points_accumulated += pts

        if pts <= 0.0:
            continue

        # Check category cap
        current_cat_total = category_totals.get(cap_key, 0.0)
        max_cat_cap = CATEGORY_CAPS.get(cap_key, 50.0)
        allowed_pts = min(pts, max(0.0, max_cat_cap - current_cat_total))
        category_totals[cap_key] = current_cat_total + allowed_pts

        if allowed_pts > 0:
            item = {
                "category": finding.category,
                "check": finding.check_name,
                "title": finding.title,
                "points": round(allowed_pts, 1),
                "severity": finding.severity,
                "reason": finding.explanation
            }
            raw_breakdown.append(item)
            scoring_trail.append({
                "source": finding.category,
                "finding": finding.title,
                "points": round(allowed_pts, 1),
                "rule": rule_name,
                "reason": finding.explanation,
                "timestamp": timestamp
            })

    # 2. Correlate Cross-Analyzer Signals
    correlated_evidence: List[Dict[str, Any]] = []
    finding_titles = {f.title.lower() for f in findings}

    # Macro + Script / PowerShell correlation
    has_macro = any("vba" in t or "macro" in t for t in finding_titles)
    has_ps = any("powershell" in t or "command" in t for t in finding_titles)
    if has_macro and has_ps:
        correlated_evidence.append({
            "correlation": "Office Macro & PowerShell Invocation",
            "explanation": "Document contains both macro routines and command/PowerShell invocation directives.",
            "confidence_boost": True
        })

    # PE RWX + High Entropy + Injection
    has_rwx = any("rwx" in t for t in finding_titles)
    has_entropy = any("high entropy" in t for t in finding_titles)
    if has_rwx and has_entropy:
        correlated_evidence.append({
            "correlation": "Executable Memory & High Entropy Packing",
            "explanation": "Binary combines high entropy sections with readable-writable-executable (RWX) permissions, indicating probable runtime unpacking.",
            "confidence_boost": True
        })

    # PDF Launch + JS
    has_pdf_js = any("javascript" in t for t in finding_titles)
    has_pdf_launch = any("launch" in t for t in finding_titles)
    has_pdf_open = any("openaction" in t for t in finding_titles)
    if has_pdf_js and has_pdf_launch:
        correlated_evidence.append({
            "correlation": "Active PDF Exploitation Sequence",
            "explanation": "PDF combines embedded JavaScript execution with a host launch action directive.",
            "confidence_boost": True
        })
    if has_pdf_open and (has_pdf_js or has_pdf_launch):
        correlated_evidence.append({
            "correlation": "PDF Auto-Execution Sequence",
            "explanation": "Document defines an automatic OpenAction directive paired with dynamic script execution or process launching.",
            "confidence_boost": True
        })

    # Document Dynamic Actions + YARA match correlation
    has_yara_threat = any(f.category == "YARA" and f.points > 0 for f in findings)
    if (has_pdf_js or has_pdf_launch or has_macro) and has_yara_threat:
        correlated_evidence.append({
            "correlation": "Document Exploit & Signature Match",
            "explanation": "Document dynamic actions correlate with configured YARA threat signatures.",
            "confidence_boost": True
        })

    # Multi-provider Threat Intelligence Corroboration
    ti_verdict = ti_data.get("verdict", "") if isinstance(ti_data, dict) else ""
    ti_conflict = ti_data.get("conflict_detected", False) if isinstance(ti_data, dict) else False
    if ti_verdict == "MALICIOUS" and not ti_conflict:
        correlated_evidence.append({
            "correlation": "External Threat Intelligence Consensus",
            "explanation": "Independent threat intelligence corroborates local static indicators.",
            "confidence_boost": True
        })
    elif ti_conflict:
        correlated_evidence.append({
            "correlation": "Conflicting Threat Intelligence",
            "explanation": "Threat intelligence providers returned differing assessments (mixed clean and malicious).",
            "confidence_boost": False
        })

    # 3. Sum and Clamp Total Score (0 - 100)
    total_raw_points = sum(item["points"] for item in raw_breakdown)
    # Ensure safe rounding and clamping
    if math.isnan(total_raw_points):
        total_raw_points = 0.0
    final_score = int(min(100, max(0, round(total_raw_points))))

    # 4. Map Severity Bands (Configurable)
    high_threshold = SEVERITY_THRESHOLDS.get("HIGH_RISK", 75)
    susp_threshold = SEVERITY_THRESHOLDS.get("SUSPICIOUS", 50)
    mod_threshold = SEVERITY_THRESHOLDS.get("MODERATE", 20)

    if final_score >= high_threshold:
        severity = "HIGH_RISK"
        summary = (
            f"High Risk ({final_score}/100): High-confidence malicious patterns, critical weaponization "
            "indicators, or corroborated threat intelligence were verified."
        )
    elif final_score >= susp_threshold:
        severity = "SUSPICIOUS"
        summary = (
            f"Suspicious ({final_score}/100): Elevated structural anomalies, embedded script execution, "
            "or active document action handlers were discovered requiring analyst triage."
        )
    elif final_score >= mod_threshold:
        severity = "MODERATE"
        summary = (
            f"Moderate Risk ({final_score}/100): Minor structural anomalies or non-standard configurations "
            "were observed without definitive indicators of malicious capability."
        )
    else:
        severity = "LOW"
        summary = (
            f"Low Risk ({final_score}/100): Standard static inspection completed without triggering "
            "defensive thresholds or anomalous structural flags."
        )

    # 5. Calculate Separate Confidence Metric (LOW, MEDIUM, HIGH)
    # Based on evidence diversity, corroboration, parser certainty, and conflicting intelligence
    distinct_categories = {f.category for f in findings if f.points > 0}
    evidence_count = len(raw_breakdown)
    has_boost = any(c.get("confidence_boost") for c in correlated_evidence)

    if ti_conflict:
        # Conflict directly tempers certainty
        confidence = "MEDIUM"
    elif (evidence_count >= 3 and len(distinct_categories) >= 2) or (has_boost and evidence_count >= 2):
        confidence = "HIGH"
    elif evidence_count >= 1:
        confidence = "MEDIUM"
    else:
        confidence = "LOW"

    # 6. Generate Dynamic, Evidence-Driven Primary Reasons (Never Hardcoded)
    primary_reasons: List[str] = []
    # Sort contributing evidence by points descending
    sorted_contributions = sorted(raw_breakdown, key=lambda x: x["points"], reverse=True)
    for c in sorted_contributions[:5]:
        primary_reasons.append(f"{c['title']} ({c['category']}) contributed +{c['points']} points.")

    if not primary_reasons:
        primary_reasons.append("No defensive rules or suspicious structural thresholds were triggered.")

    return RiskAssessment(
        score=final_score,
        severity=severity,
        confidence=confidence,
        breakdown=raw_breakdown,
        summary=summary,
        primary_reasons=primary_reasons,
        correlated_evidence=correlated_evidence,
        scoring_trail=scoring_trail
    )


def evaluate_findings(findings: List[Finding]) -> RiskAssessment:
    """Backwards-compatible interface for evaluate_risk."""
    return evaluate_risk(findings=findings)
