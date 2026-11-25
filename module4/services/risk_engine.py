"""
Explainable Evidence-Tiered Risk Engine & Forensic Correlator for Forenix Module 4.
Calculates transparent heuristic triage scores (0-100), severity levels, and confidence ratings
based strictly on verifiable structural evidence, format awareness, and cross-analyzer corroboration.

MANDATORY SPECIFICATION & FORMULA DOCUMENTATION:
- Risk scoring is a "heuristic triage score, not a probability" of maliciousness.
- Never display fake percentages, calibrated probabilities, or unsubstantiated certainty.
- Duplicate evidence referencing the same underlying artifact is deduplicated into a single root cause;
  secondary detections serve as corroborating signals that raise confidence rather than stacking additive points.
- Whole-file Shannon entropy is strictly an unscored informational metric (0 points).
- Keywords occurring exclusively in document page text, comments, or string tables are informational (0 points).

MONOTONE SCORING FORMULA:
Let:
  - N_strong = number of distinct root causes with tier STRONG (structural weaponization).
  - N_strong_corr = number of distinct STRONG root causes corroborated by >= 2 independent analyzers or threat intelligence.
  - N_medium = number of distinct root causes with tier MEDIUM.
  - N_weak = number of distinct root causes with tier WEAK.
  - TI_malicious = True if authoritative Threat Intelligence returned a verified MALICIOUS verdict.

Score and Severity Mapping:
1. HIGH_RISK (70 - 100):
   Strict Gate: Requires (N_strong_corr >= 1) OR (N_strong >= 1 AND TI_malicious).
   Formula: Score = min(100, 70 + min(25, 10 * (N_strong - 1) + (5 if TI_malicious else 0) + min(5, 2 * N_medium)))

2. SUSPICIOUS (40 - 69):
   Strict Gate: Requires (N_strong >= 1) OR (N_medium >= 2).
   Formula:
     - If N_strong >= 1: Score = min(65, 50 + min(15, 5 * N_medium))
       (Uncorroborated strong signal cannot exceed 65 without independent corroboration)
     - Else (N_medium >= 2): Score = min(55, 40 + min(15, 5 * (N_medium - 2)))
       (Medium signals cannot exceed 55)

3. MODERATE (20 - 39):
   Strict Gate: Requires N_medium == 1 (N_strong == 0).
   Formula: Score = 25 (cannot exceed 35)

4. LOW (0 - 19):
   Strict Gate: N_strong == 0 AND N_medium == 0.
   Formula: Score = min(10, 2 * N_weak)
   (Informational / weak signals can never exceed 10)
"""

from typing import List, Dict, Any, Optional, Set, Tuple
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
        scoring_trail: Optional[List[Dict[str, Any]]] = None,
        why_this_score: Optional[List[Dict[str, Any]]] = None,
        why_not_higher: Optional[List[Dict[str, Any]]] = None
    ):
        self.score: int = score
        self.severity: str = severity
        self.confidence: str = confidence
        self.breakdown: List[Dict[str, Any]] = breakdown
        self.summary: str = summary
        self.primary_reasons: List[str] = primary_reasons or []
        self.correlated_evidence: List[Dict[str, Any]] = correlated_evidence or []
        self.scoring_trail: List[Dict[str, Any]] = scoring_trail or []
        self.why_this_score: List[Dict[str, Any]] = why_this_score or []
        self.why_not_higher: List[Dict[str, Any]] = why_not_higher or []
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
            "why_this_score": self.why_this_score,
            "why_not_higher": self.why_not_higher,
            "disclaimer": self.disclaimer
        }


def _map_category_to_cap_key(category: str) -> str:
    """Normalizes finding category name to configuration cap key."""
    cat_upper = category.upper()
    if "PE" in cat_upper or "API" in cat_upper:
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


def classify_finding_tier(f: Finding) -> str:
    """
    Classifies a finding into STRONG, MEDIUM, WEAK, or INFORMATIONAL.
    - STRONG: Structural weaponization, auto-action chains, nested executables, download-and-execute.
    - MEDIUM: Standalone action objects, suspicious command directives, staging scripts, persistence.
    - WEAK: Low-confidence heuristics, non-standard attributes.
    - INFORMATIONAL: Unscored metrics (whole-file entropy), text mentions, standard API imports.
    """
    if f.points <= 0.0 or f.status in ("INFO", "CLEAN") or f.severity == "INFO":
        return "INFORMATIONAL"

    cat = f.category.upper()
    chk = f.check_name.upper()
    title = f.title.upper()

    # 1. STRONG (Structural Weaponization & High-Confidence Payloads)
    if "PDF" in cat:
        if "OPENACTION" in chk or "OPENACTION" in title:
            if "CHAIN" in title or "JAVASCRIPT" in title or "LAUNCH" in title:
                return "STRONG"
        if "LAUNCH" in chk or "LAUNCH" in title:
            if "HOST PROCESS" in title or "COMMAND" in title or "CALC" in title or f.points >= 30.0:
                return "STRONG"
        if "JAVASCRIPT" in chk or "JAVASCRIPT" in title:
            if "ACTIVE" in title or "OBFUSCATED" in title or "EXECUTION OBJECT" in title or "ACTION OBJECT" in title or f.points >= 25.0:
                return "STRONG"
        if "EMBEDDED EXECUTABLE" in chk or "EMBEDDED EXECUTABLE" in title or f.points >= 30.0:
            return "STRONG"

    if "OFFICE" in cat:
        if "AUTO-EXEC" in title or "AUTO-EXECUTION" in chk:
            if f.points >= 25.0:
                return "STRONG"

    if "ARCHIVE" in cat:
        if "PATH TRAVERSAL" in chk or "TRAVERSAL" in title or "ZIP-SLIP" in title:
            return "STRONG"
        if "EXECUTABLE DISCOVERY" in chk and f.points >= 30.0:
            return "STRONG"

    if "PE" in cat or "API CORRELATION" in cat:
        if "PROCESS INJECTION" in title and "RWX" in title:
            return "STRONG"
        if f.evidence and f.evidence.get("has_rwx") is True:
            return "STRONG"

    if "IOC" in cat:
        if "DOWNLOAD-AND-EXECUTE" in title:
            return "STRONG"
        if "ACTIVE MALWARE" in title:
            return "STRONG"

    if "YARA" in cat:
        if "SIMULATED TEST SIGNATURE" in title or "TEST_SIG" in title:
            return "STRONG"
        if "EMBEDDED PORTABLE EXECUTABLE" in title or "EMBEDDED_EXECUTABLE" in title:
            return "STRONG"
        if ("PROCESS_INJECTION" in title or "PROCESS INJECTION" in title or "PROCESS INJECTION" in chk) and f.points >= 25.0:
            return "STRONG"
        if "PDF LAUNCH" in title or "LAUNCH_ACTION" in title:
            return "STRONG"
        if "OFFICE AUTO" in title or "AUTO_RUN_MACRO" in title:
            return "STRONG"

    if "THREAT" in cat:
        if "MALICIOUS" in f.status or "MALICIOUS" in title:
            return "STRONG"

    # 2. MEDIUM (Uncorroborated / Single Heuristic Signals)
    if f.points >= 15.0 or f.status in ("HIGH_RISK", "SUSPICIOUS") or f.severity in ("HIGH", "MEDIUM"):
        return "MEDIUM"

    # 3. WEAK
    if f.points > 0.0:
        return "WEAK"

    return "INFORMATIONAL"


def map_root_cause(f: Finding) -> str:
    """
    Normalizes a finding into a single root-cause identifier to prevent double-counting
    across multiple analyzers inspecting the same underlying feature.
    """
    cat = f.category.upper()
    chk = f.check_name.upper()
    title = f.title.upper()

    # PDF Script / Action Execution
    if "JAVASCRIPT" in chk or "JAVASCRIPT" in title or "JS DETECTION" in title:
        return "pdf_embedded_javascript"

    if ("PDF" in cat and "OPENACTION" in chk) or ("OPENACTION" in title):
        return "pdf_auto_openaction"

    if ("PDF" in cat and "LAUNCH" in chk) or ("YARA" in cat and "LAUNCH" in title) or ("PDF" in title and "LAUNCH" in title):
        return "pdf_host_launch_action"

    if "EMBEDDED EXECUTABLE" in title or "EMBEDDED EXECUTABLE" in chk:
        return "embedded_executable_payload"

    # Office Macro Execution
    if ("OFFICE" in cat and ("MACRO" in chk or "OLE" in chk)) or ("YARA" in cat and "OFFICE" in chk):
        return "office_macro_execution"

    # Archive Traversal / Nested Payload
    if "ARCHIVE" in cat:
        if "TRAVERSAL" in chk or "TRAVERSAL" in title:
            return "archive_path_traversal"
        if "EXECUTABLE" in chk or "EXECUTABLE" in title or "SCRIPT" in chk or "SCRIPT" in title:
            return "archive_embedded_payload"
        return "archive_structure_anomaly"

    # Process Memory Injection
    if "PROCESS INJECTION" in title or "PROCESS INJECTION" in chk:
        return "pe_process_injection"

    # PowerShell / Command Execution
    if "YARA" in cat and "POWERSHELL" in title:
        return "yara_powershell_signature"
    if "POWERSHELL" in title or "POWERSHELL" in chk:
        return "powershell_execution"
    if "COMMAND" in title or "COMMAND" in chk:
        return "command_shell_execution"

    # Registry Persistence
    if "REGISTRY" in chk or "PERSISTENCE" in title:
        return "registry_persistence"

    # File Extension Spoofing
    if "EXTENSION" in chk or "MISMATCH" in title:
        return "file_extension_mismatch"

    # Threat Intelligence
    if "THREAT" in cat:
        return "threat_intelligence_reputation"

    return f"{f.category}::{f.check_name}"


def evaluate_risk(
    findings: List[Finding],
    iocs_data: Optional[Dict[str, Any]] = None,
    ti_data: Optional[Dict[str, Any]] = None
) -> RiskAssessment:
    """
    Evaluates forensic findings, IOCs, and Threat Intelligence enrichment
    using the evidence-tiered, monotone scoring formula.
    Deduplicates findings by root cause and enforces cross-analyzer corroboration.
    """
    timestamp = datetime.now(timezone.utc).isoformat()
    raw_breakdown: List[Dict[str, Any]] = []
    scoring_trail: List[Dict[str, Any]] = []

    # 1. Group Findings by Root Cause (One Root Cause, One Finding)
    root_cause_groups: Dict[str, List[Finding]] = {}
    ignored_findings: List[Finding] = []

    for f in findings:
        tier = classify_finding_tier(f)
        if tier == "INFORMATIONAL" or f.points <= 0.0:
            ignored_findings.append(f)
            continue
        rc_id = map_root_cause(f)
        root_cause_groups.setdefault(rc_id, []).append(f)

    # 2. Process Each Root Cause Group: Pick Primary Finding and Corroborators
    tier_priority = {"STRONG": 3, "MEDIUM": 2, "WEAK": 1, "INFORMATIONAL": 0}
    root_causes: Dict[str, Dict[str, Any]] = {}
    category_totals: Dict[str, float] = {}

    for rc_id, group in root_cause_groups.items():
        # Sort by tier priority descending, then by raw points descending
        sorted_group = sorted(
            group,
            key=lambda x: (tier_priority.get(classify_finding_tier(x), 0), x.points),
            reverse=True
        )
        primary = sorted_group[0]
        corroborating = sorted_group[1:]

        primary_tier = classify_finding_tier(primary)
        cap_key = _map_category_to_cap_key(primary.category)
        max_cat_cap = CATEGORY_CAPS.get(cap_key, 50.0)
        current_cat_total = category_totals.get(cap_key, 0.0)

        # Award points of the primary finding only (preventing additive inflation)
        allowed_pts = min(primary.points, max(0.0, max_cat_cap - current_cat_total))
        category_totals[cap_key] = current_cat_total + allowed_pts

        # Determine independent analyzer corroboration
        distinct_categories = {f.category for f in group}
        is_corroborated = (len(distinct_categories) >= 2)

        root_causes[rc_id] = {
            "tier": primary_tier,
            "primary_finding": primary,
            "corroborating_findings": corroborating,
            "points_allowed": allowed_pts,
            "is_corroborated": is_corroborated,
            "categories": distinct_categories
        }

        if allowed_pts > 0:
            item = {
                "category": primary.category,
                "check": primary.check_name,
                "title": primary.title,
                "points": round(allowed_pts, 1),
                "severity": primary.severity,
                "reason": primary.explanation,
                "root_cause": rc_id,
                "tier": primary_tier,
                "corroborated": is_corroborated,
                "corroborating_count": len(corroborating)
            }
            raw_breakdown.append(item)
            scoring_trail.append({
                "source": primary.category,
                "finding": primary.title,
                "points": round(allowed_pts, 1),
                "rule": f"{primary.category}::{primary.check_name}",
                "tier": primary_tier,
                "corroborated": is_corroborated,
                "timestamp": timestamp
            })

    # 3. Check Threat Intelligence Consensus & Corroboration
    ti_verdict = ""
    ti_conflict = False
    if isinstance(ti_data, dict):
        ti_verdict = ti_data.get("verdict", "")
        ti_conflict = ti_data.get("conflict_detected", False)

    ti_malicious = (ti_verdict == "MALICIOUS" and not ti_conflict)

    # 4. Count Root Causes by Tier
    strong_root_causes = [rc for rc, data in root_causes.items() if data["tier"] == "STRONG"]
    corroborated_strong = [rc for rc in strong_root_causes if root_causes[rc]["is_corroborated"]]
    medium_root_causes = [rc for rc, data in root_causes.items() if data["tier"] == "MEDIUM"]
    weak_root_causes = [rc for rc, data in root_causes.items() if data["tier"] == "WEAK"]

    n_strong = len(strong_root_causes)
    n_strong_corr = len(corroborated_strong)
    n_medium = len(medium_root_causes)
    n_weak = len(weak_root_causes)

    # 5. Apply the Pre-Registered Monotone Scoring Formula
    # HIGH_RISK (>= 70): strictly requires >= 1 STRONG finding corroborated by 2nd analyzer or TI
    if (n_strong_corr >= 1) or (n_strong >= 1 and ti_malicious):
        base_score = 70
        bonus = min(25, 10 * (n_strong - 1) + (5 if ti_malicious else 0) + min(5, 2 * n_medium))
        final_score = base_score + bonus
        severity = "HIGH_RISK"
        summary = (
            f"High Risk ({final_score}/100): High-confidence structural weaponization confirmed "
            "and corroborated by independent forensic analyzers or authoritative threat intelligence."
        )
    # SUSPICIOUS (40 - 69): requires 1 uncorroborated STRONG or >= 2 MEDIUM from different root causes
    elif n_strong >= 1:
        base_score = 50
        bonus = min(15, 5 * n_medium)
        final_score = min(65, base_score + bonus)  # Capped at 65: cannot reach HIGH without corroboration
        severity = "SUSPICIOUS"
        summary = (
            f"Suspicious ({final_score}/100): Structural weaponization indicator discovered "
            "without independent cross-analyzer corroboration; requires manual analyst triage."
        )
    elif n_medium >= 2:
        base_score = 40
        bonus = min(15, 5 * (n_medium - 2))
        final_score = min(55, base_score + bonus)  # Capped at 55: cannot reach HIGH
        severity = "SUSPICIOUS"
        summary = (
            f"Suspicious ({final_score}/100): Multiple independent intermediate heuristics "
            f"({n_medium} distinct root causes) observed across file structure or payload indicators."
        )
    # MODERATE (20 - 39): requires 1 MEDIUM root cause
    elif n_medium == 1:
        final_score = 25  # Capped strictly at 35
        severity = "MODERATE"
        summary = (
            f"Moderate Risk ({final_score}/100): Single intermediate heuristic observed "
            "without supporting weaponization patterns or execution chains."
        )
    # LOW (0 - 19): only weak signals or clean
    else:
        final_score = min(10, 2 * n_weak)  # Capped strictly at 10
        severity = "LOW"
        if final_score > 0:
            summary = (
                f"Low Risk ({final_score}/100): Standard static inspection completed with minor "
                "informational observations below actionable defensive thresholds."
            )
        else:
            summary = (
                f"Low Risk (0/100): Standard static inspection completed without triggering "
                "defensive thresholds, weaponization patterns, or anomalous structural flags."
            )

    # 6. Build Cross-Analyzer Correlated Evidence Summaries
    correlated_evidence: List[Dict[str, Any]] = []
    for rc_id, data in root_causes.items():
        if data["is_corroborated"]:
            cats = sorted(list(data["categories"]))
            correlated_evidence.append({
                "correlation": f"Corroborated Artifact: {data['primary_finding'].title}",
                "explanation": f"Structural indicator corroborated independently across: {', '.join(cats)}.",
                "confidence_boost": True
            })

    if ti_malicious:
        correlated_evidence.append({
            "correlation": "Threat Intelligence Corroboration",
            "explanation": "External threat intelligence independently verifies malicious reputation.",
            "confidence_boost": True
        })
    elif ti_conflict:
        correlated_evidence.append({
            "correlation": "Conflicting Threat Intelligence",
            "explanation": "Threat intelligence providers returned differing assessments.",
            "confidence_boost": False
        })

    # 7. Confidence Metric (LOW, MEDIUM, HIGH)
    if ti_conflict:
        confidence = "MEDIUM"
    elif severity == "HIGH_RISK":
        confidence = "HIGH"
    elif severity == "SUSPICIOUS":
        confidence = "HIGH" if (n_strong >= 1 or n_medium >= 3) else "MEDIUM"
    elif severity == "MODERATE":
        confidence = "MEDIUM"
    else:
        confidence = "HIGH" if len(findings) > 0 else "LOW"

    # 8. Dynamic Primary Reasons
    primary_reasons: List[str] = []
    for item in sorted(raw_breakdown, key=lambda x: x["points"], reverse=True)[:5]:
        corr_note = " [Corroborated]" if item.get("corroborated") else ""
        primary_reasons.append(
            f"[{item['tier']}]{corr_note} {item['title']} (+{item['points']} pts)"
        )
    if not primary_reasons:
        primary_reasons.append("No defensive rules or suspicious structural thresholds were triggered.")

    # 9. Build Explainability Sections: "Why this score" and "Why not higher"
    why_this_score: List[Dict[str, Any]] = []
    for rc_id, data in root_causes.items():
        if data["points_allowed"] > 0:
            primary_f = data["primary_finding"]
            loc = (
                primary_f.evidence.get("location")
                or primary_f.evidence.get("path")
                or primary_f.evidence.get("section")
                or primary_f.category
            )
            why_this_score.append({
                "root_cause": rc_id,
                "tier": data["tier"],
                "check_name": primary_f.check_name,
                "title": primary_f.title,
                "points": round(data["points_allowed"], 1),
                "evidence_location": str(loc),
                "is_corroborated": data["is_corroborated"],
                "corroborating_analyzers": sorted(list(data["categories"] - {primary_f.category}))
            })

    why_not_higher: List[Dict[str, Any]] = []
    # Add deduplicated signals that did not add extra points
    for rc_id, data in root_causes.items():
        if data["corroborating_findings"]:
            for corr_f in data["corroborating_findings"]:
                why_not_higher.append({
                    "signal": corr_f.title,
                    "category": corr_f.category,
                    "reason": f"Deduplicated under root cause '{rc_id}'; raised corroboration confidence instead of stacking additive points."
                })

    # Add ignored / informational signals
    for f in ignored_findings:
        if f.check_name == "Shannon Entropy Measurement":
            reason = "Whole-file Shannon entropy is strictly an unscored informational metric; never contributes risk points."
        elif "Page Text" in str(f.evidence.get("location", "")) or "Informational" in f.title:
            reason = "Keywords located solely in passive document text/prose without structural execution triggers are strictly informational."
        elif f.category == "PE Analysis" and ("Entropy" in f.title or "API Import" in f.title or "Standard System" in f.title):
            reason = "Neutral informational metric or standard runtime import; non-weaponized without anomalous RWX section permissions."
        else:
            reason = "Informational forensic observation below actionable defensive threshold."
        why_not_higher.append({
            "signal": f.title,
            "category": f.category,
            "reason": reason
        })

    return RiskAssessment(
        score=final_score,
        severity=severity,
        confidence=confidence,
        breakdown=raw_breakdown,
        summary=summary,
        primary_reasons=primary_reasons,
        correlated_evidence=correlated_evidence,
        scoring_trail=scoring_trail,
        why_this_score=why_this_score,
        why_not_higher=why_not_higher
    )


def evaluate_findings(findings: List[Finding]) -> RiskAssessment:
    """Backwards-compatible interface for evaluate_risk."""
    return evaluate_risk(findings=findings)
