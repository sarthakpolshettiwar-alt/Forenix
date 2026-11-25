"""
YARA Static Pattern Detection Service for Forenix Module 4.
Compiles local .yar rule sets and scans binary data streams safely.
Zero execution of target files or dynamic content.
"""

import os
import re
import time
import logging
from typing import Dict, Any, List, Optional, Tuple, Set

from ..config import (
    MAX_ANALYSIS_FILE_SIZE,
    YARA_TIMEOUT_SECONDS,
    YARA_MAX_RULE_FILES,
    YARA_MAX_RULE_SIZE
)
from ..models.finding import Finding

logger = logging.getLogger(__name__)

# Check if native yara-python is available
try:
    import yara
    HAS_YARA_NATIVE = True
except ImportError:
    HAS_YARA_NATIVE = False

# Fallback to plyara pure-python parser
try:
    import plyara
    HAS_PLYARA = True
except ImportError:
    HAS_PLYARA = False

DEFAULT_RULES_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "rules")

# In-memory rule compilation cache: rules_dir -> (timestamp, compiled_bundle)
_RULE_CACHE: Dict[str, Tuple[float, Any]] = {}


class PurePythonYaraRule:
    """Internal rule representation for pure-Python fallback execution."""

    def __init__(self, rule_dict: Dict[str, Any], filename: str):
        self.filename = filename
        self.name = rule_dict.get("rule_name", "UnnamedRule")
        
        # Parse metadata
        self.meta: Dict[str, Any] = {}
        for m in rule_dict.get("metadata", []):
            if isinstance(m, dict):
                self.meta.update(m)

        self.rule_id = str(self.meta.get("id", self.name))
        self.category = str(self.meta.get("category", "General Threat"))
        self.severity = str(self.meta.get("severity", "SUSPICIOUS")).upper()
        self.description = str(self.meta.get("description", "Pattern matched."))
        self.points = float(self.meta.get("points", 15.0))

        # Strings table
        self.strings: List[Dict[str, Any]] = rule_dict.get("strings", [])
        self.condition_terms: List[str] = rule_dict.get("condition_terms", [])

    def match(self, data: bytes) -> Optional[Dict[str, Any]]:
        """Evaluates rule against data bytes."""
        matched_strings_map: Dict[str, List[Dict[str, Any]]] = {}

        # 1. Search for each defined string
        for s in self.strings:
            s_name = s.get("name", "")
            s_val = s.get("value", "")
            mods = [m.lower() for m in s.get("modifiers", [])]
            is_nocase = "nocase" in mods
            is_wide = "wide" in mods
            is_ascii = "ascii" in mods or not is_wide

            matches = []

            # Clean quoted string
            raw_text = s_val.strip('"')

            # Search ASCII
            if is_ascii:
                pat = raw_text.encode("latin1", errors="ignore")
                if is_nocase:
                    found_offsets = [m.start() for m in re.finditer(re.escape(pat), data, re.IGNORECASE)]
                else:
                    found_offsets = [m.start() for m in re.finditer(re.escape(pat), data)]
                for off in found_offsets[:5]:
                    matches.append({"offset": off, "string": s_name, "data": raw_text})

            # Search Wide (UTF-16LE)
            if is_wide:
                pat_w = raw_text.encode("utf-16le", errors="ignore")
                if is_nocase:
                    found_offsets_w = [m.start() for m in re.finditer(re.escape(pat_w), data, re.IGNORECASE)]
                else:
                    found_offsets_w = [m.start() for m in re.finditer(re.escape(pat_w), data)]
                for off in found_offsets_w[:5]:
                    matches.append({"offset": off, "string": s_name, "data": f"[wide] {raw_text}"})

            if matches:
                matched_strings_map[s_name] = matches

        # 2. Evaluate condition
        if self._evaluate_condition(matched_strings_map, data):
            # Flatten matched strings
            all_str_hits = []
            for hits in matched_strings_map.values():
                all_str_hits.extend(hits)
            return {
                "rule_id": self.rule_id,
                "rule_name": self.name,
                "category": self.category,
                "severity": self.severity,
                "description": self.description,
                "points": self.points,
                "matched_strings": all_str_hits[:10]
            }

        return None

    def _evaluate_condition(self, matched_map: Dict[str, List[Dict[str, Any]]], data: bytes) -> bool:
        """Evaluates parsed condition terms without using eval()."""
        terms = list(self.condition_terms)
        if not terms:
            return bool(matched_map)

        # Handle 'any of them'
        terms_str = " ".join(terms)
        if "any of them" in terms_str:
            return len(matched_map) > 0

        # Handle 'all of them'
        if "all of them" in terms_str:
            return len(matched_map) == len(self.strings) and len(self.strings) > 0

        # Replace string references with True/False
        resolved_tokens = []
        i = 0
        while i < len(terms):
            t = terms[i]
            if t.startswith("$"):
                # Check for '$var at 0' syntax
                if i + 2 < len(terms) and terms[i + 1].lower() == "at":
                    target_off = int(terms[i + 2], 0) if terms[i + 2].isdigit() else 0
                    has_at_zero = any(h["offset"] == target_off for h in matched_map.get(t, []))
                    resolved_tokens.append(str(has_at_zero))
                    i += 3
                    continue
                else:
                    is_hit = t in matched_map and len(matched_map[t]) > 0
                    resolved_tokens.append(str(is_hit))
            elif t.lower() in ("and", "or", "not", "(", ")"):
                resolved_tokens.append(t)
            else:
                # Unknown condition operator, default to True if valid string identifier
                resolved_tokens.append("True")
            i += 1

        return _eval_boolean_tokens(resolved_tokens)


def _eval_boolean_tokens(tokens: List[str]) -> bool:
    """Zero-eval recursive descent boolean parser for condition evaluation."""
    pos = 0

    def parse_expr():
        return parse_or()

    def parse_or():
        nonlocal pos
        left = parse_and()
        while pos < len(tokens) and tokens[pos].lower() == 'or':
            pos += 1
            right = parse_and()
            left = left or right
        return left

    def parse_and():
        nonlocal pos
        left = parse_not()
        while pos < len(tokens) and tokens[pos].lower() == 'and':
            pos += 1
            right = parse_not()
            left = left and right
        return left

    def parse_not():
        nonlocal pos
        if pos < len(tokens) and tokens[pos].lower() == 'not':
            pos += 1
            return not parse_not()
        return parse_atom()

    def parse_atom():
        nonlocal pos
        if pos >= len(tokens):
            return False
        token = tokens[pos]
        if token == '(':
            pos += 1
            res = parse_expr()
            if pos < len(tokens) and tokens[pos] == ')':
                pos += 1
            return res
        pos += 1
        return token.lower() in ('true', '1')

    try:
        return parse_expr()
    except Exception:
        return False


def get_rule_files(rules_dir: str) -> List[str]:
    """Discovers all valid .yar and .yara files within the rules directory."""
    if not os.path.isdir(rules_dir):
        return []
    rule_files = []
    for entry in sorted(os.listdir(rules_dir)):
        if entry.endswith(('.yar', '.yara')):
            full_path = os.path.join(rules_dir, entry)
            if os.path.isfile(full_path):
                rule_files.append(full_path)
    return rule_files[:YARA_MAX_RULE_FILES]


def compile_yara_rules(rules_dir: str) -> Tuple[Optional[Any], List[str]]:
    """
    Compiles YARA rules with caching and graceful syntax-error handling.
    Returns:
        Tuple of (compiled_bundle_or_list, errors_list)
    """
    rule_files = get_rule_files(rules_dir)
    if not rule_files:
        return None, ["No YARA rule files found in directory."]

    # Check cache freshness
    latest_mtime = max(os.path.getmtime(f) for f in rule_files)
    if rules_dir in _RULE_CACHE:
        cached_mtime, cached_bundle = _RULE_CACHE[rules_dir]
        if cached_mtime >= latest_mtime:
            return cached_bundle, []

    errors = []

    # 1. Attempt Native YARA compilation if library is available
    if HAS_YARA_NATIVE:
        try:
            filepaths = {os.path.basename(f): f for f in rule_files}
            compiled = yara.compile(filepaths=filepaths)
            _RULE_CACHE[rules_dir] = (latest_mtime, ("native", compiled))
            logger.info("Compiled %d YARA rule files via native yara-python.", len(rule_files))
            return ("native", compiled), []
        except Exception as exc:
            logger.warning("Native YARA compilation failed: %s; falling back to pure-Python engine.", exc)
            errors.append(f"Native compilation notice: {str(exc)}")

    # 2. Pure-Python fallback engine via plyara
    if HAS_PLYARA:
        compiled_rules: List[PurePythonYaraRule] = []
        for fpath in rule_files:
            try:
                parser = plyara.Plyara()
                with open(fpath, "r", encoding="utf-8", errors="replace") as rf:
                    content = rf.read(YARA_MAX_RULE_SIZE)
                parsed = parser.parse_string(content)
                for r_dict in parsed:
                    compiled_rules.append(PurePythonYaraRule(r_dict, os.path.basename(fpath)))
            except Exception as exc:
                errors.append(f"Error parsing rule file {os.path.basename(fpath)}: {str(exc)}")

        bundle = ("pure", compiled_rules)
        _RULE_CACHE[rules_dir] = (latest_mtime, bundle)
        logger.info("Compiled %d YARA rules via pure-Python engine.", len(compiled_rules))
        return bundle, errors

    return None, ["Neither yara-python nor plyara is available in the current Python environment."]


def extract_pdf_decompressed_streams(file_path: str) -> Optional[bytes]:
    """
    Safely extracts decompressed stream data, object definitions, and text
    from a PDF file to allow static YARA pattern scanning across compressed streams.
    """
    if not os.path.isfile(file_path):
        return None
    try:
        with open(file_path, "rb") as f:
            header = f.read(1024)
            if b"%PDF-" not in header:
                return None
    except Exception:
        return None

    try:
        import pymupdf
        doc = pymupdf.open(file_path)
        parts: List[bytes] = []

        # Only inspect object definitions, action dictionaries, and decompressed streams.
        # Rendered page text is strictly excluded from YARA scoring to prevent false positives from prose.
        for x in range(1, min(doc.xref_length(), 2000)):
            try:
                obj_text = doc.xref_object(x)
                if obj_text:
                    parts.append(obj_text.encode("latin1", errors="ignore"))
            except Exception:
                pass
            try:
                if doc.xref_is_stream(x):
                    s_bytes = doc.xref_stream(x)
                    if s_bytes:
                        parts.append(s_bytes)
            except Exception:
                pass

        doc.close()
        if parts:
            return b"\n".join(parts)[:MAX_ANALYSIS_FILE_SIZE]
    except Exception as exc:
        logger.debug("Failed extracting decompressed PDF streams for YARA: %s", exc)
    return None


def scan_file_with_yara(
    file_path: str,
    rules_dir: Optional[str] = None,
    extra_buffers: Optional[List[Tuple[str, bytes]]] = None
) -> Tuple[Dict[str, Any], List[Finding]]:
    """
    Statically scans an uploaded file against configured YARA rules.
    Also inspects any provided decompressed buffers (e.g. uncompressed PDF streams).
    Returns:
        Tuple of (yara_data_dict, findings_list)
    """
    target_dir = rules_dir or DEFAULT_RULES_DIR
    findings: List[Finding] = []

    if not os.path.isfile(file_path):
        return {"rules_loaded": 0, "rules_matched": 0, "matches": []}, findings

    file_size = os.path.getsize(file_path)
    bundle, errors = compile_yara_rules(target_dir)

    if bundle is None:
        findings.append(Finding(
            category="YARA",
            check_name="Rule Compilation",
            status="INFO",
            severity="LOW",
            title="YARA Rules Not Compiled",
            explanation="YARA scanning could not initialize: " + "; ".join(errors),
            evidence={"errors": errors}
        ))
        return {
            "rules_loaded": 0,
            "rules_matched": 0,
            "matches": [],
            "status": "Rules not loaded",
            "errors": errors
        }, findings

    # If extra_buffers not explicitly passed, inspect if PDF has decompressed streams
    active_extra_buffers: List[Tuple[str, bytes]] = list(extra_buffers) if extra_buffers else []
    if not active_extra_buffers:
        pdf_buf = extract_pdf_decompressed_streams(file_path)
        if pdf_buf:
            active_extra_buffers.append(("PDF Decompressed Streams & Text", pdf_buf))

    engine_type, engine_obj = bundle
    matches: List[Dict[str, Any]] = []
    matched_rule_ids: Set[str] = set()

    def add_or_merge_match(m_info: Dict[str, Any]):
        r_id = m_info["rule_id"]
        if r_id not in matched_rule_ids:
            matched_rule_ids.add(r_id)
            matches.append(m_info)
        else:
            # Merge unique matched strings
            for existing in matches:
                if existing["rule_id"] == r_id:
                    existing_data = {s.get("data") for s in existing.get("matched_strings", [])}
                    for new_s in m_info.get("matched_strings", []):
                        if new_s.get("data") not in existing_data and len(existing.get("matched_strings", [])) < 15:
                            existing["matched_strings"].append(new_s)
                    break

    start_time = time.time()

    try:
        if engine_type == "native":
            # 1. Native yara-python scan on file
            raw_matches = engine_obj.match(file_path, timeout=YARA_TIMEOUT_SECONDS)
            for m in raw_matches:
                meta = m.meta or {}
                rule_id = str(meta.get("id", m.rule))
                rule_name = str(meta.get("name", m.rule))
                category = str(meta.get("category", "General Threat"))
                severity = str(meta.get("severity", "SUSPICIOUS")).upper()
                desc = str(meta.get("description", "Pattern matched."))
                points = float(meta.get("points", 20.0))

                # Extract matched string snippets
                str_hits = []
                for s in m.strings:
                    try:
                        str_hits.append({
                            "offset": s[0],
                            "string": s[1],
                            "data": s[2].decode("latin1", errors="replace")[:60]
                        })
                    except Exception:
                        pass

                add_or_merge_match({
                    "rule_id": rule_id,
                    "rule_name": rule_name,
                    "category": category,
                    "severity": severity,
                    "description": desc,
                    "points": points,
                    "matched_strings": str_hits[:10]
                })

            # 2. Native scan on extra buffers
            for buf_name, buf_bytes in active_extra_buffers:
                if not buf_bytes:
                    continue
                try:
                    buf_matches = engine_obj.match(data=buf_bytes, timeout=YARA_TIMEOUT_SECONDS)
                    for m in buf_matches:
                        meta = m.meta or {}
                        rule_id = str(meta.get("id", m.rule))
                        rule_name = str(meta.get("name", m.rule))
                        category = str(meta.get("category", "General Threat"))
                        severity = str(meta.get("severity", "SUSPICIOUS")).upper()
                        desc = str(meta.get("description", "Pattern matched."))
                        points = float(meta.get("points", 20.0))

                        str_hits = []
                        for s in m.strings:
                            try:
                                str_hits.append({
                                    "offset": s[0],
                                    "string": s[1],
                                    "data": f"[{buf_name}] {s[2].decode('latin1', errors='replace')[:60]}"
                                })
                            except Exception:
                                pass

                        add_or_merge_match({
                            "rule_id": rule_id,
                            "rule_name": rule_name,
                            "category": category,
                            "severity": severity,
                            "description": desc,
                            "points": points,
                            "matched_strings": str_hits[:10]
                        })
                except Exception as exc:
                    logger.debug("Native YARA scan on extra buffer '%s' failed: %s", buf_name, exc)

        elif engine_type == "pure":
            # 1. Pure-Python scan on raw file bytes
            with open(file_path, "rb") as f_in:
                data = f_in.read(MAX_ANALYSIS_FILE_SIZE)

            for rule in engine_obj:
                if time.time() - start_time > YARA_TIMEOUT_SECONDS:
                    logger.warning("YARA pure-Python scan timed out after %d seconds.", YARA_TIMEOUT_SECONDS)
                    break
                match_res = rule.match(data)
                if match_res:
                    add_or_merge_match(match_res)

            # 2. Pure-Python scan on extra buffers
            for buf_name, buf_bytes in active_extra_buffers:
                if not buf_bytes:
                    continue
                for rule in engine_obj:
                    if time.time() - start_time > YARA_TIMEOUT_SECONDS:
                        break
                    match_res = rule.match(buf_bytes)
                    if match_res:
                        # Tag matched strings with buffer provenance
                        for s_hit in match_res.get("matched_strings", []):
                            if not s_hit.get("data", "").startswith(f"[{buf_name}]"):
                                s_hit["data"] = f"[{buf_name}] {s_hit.get('data', '')}"
                        add_or_merge_match(match_res)

    except Exception as exc:
        logger.warning("YARA scan encountered an error on %s: %s", os.path.basename(file_path), exc)
        findings.append(Finding(
            category="YARA",
            check_name="Scan Safety",
            status="ERROR",
            severity="LOW",
            title="YARA Scan Exception",
            explanation=f"Static pattern scanner encountered an issue: {str(exc)}",
            evidence={"error": str(exc)}
        ))

    # Generate findings for matches
    if matches:
        for m in matches:
            r_id = m.get("rule_id", "")
            is_dll_export_match = (r_id == "FORENIX_PROCESS_INJECTION_STRINGS" and file_path.lower().endswith(".dll"))
            is_source_ps_match = (r_id == "FORENIX_SUSPICIOUS_POWERSHELL" and file_path.lower().endswith((".py", ".txt", ".md", ".json", ".log")))

            if is_dll_export_match:
                findings.append(Finding(
                    category="YARA",
                    check_name=m["category"],
                    status="INFO",
                    severity="INFO",
                    title=f"YARA Match: {m['rule_name']} (System DLL Export)",
                    explanation="Process management APIs identified in system library export table. Neutral telemetry.",
                    evidence={
                        "rule_id": m["rule_id"],
                        "category": m["category"],
                        "matched_strings": m["matched_strings"]
                    },
                    points=0.0
                ))
            elif is_source_ps_match:
                findings.append(Finding(
                    category="YARA",
                    check_name=m["category"],
                    status="INFO",
                    severity="INFO",
                    title=f"YARA Match: {m['rule_name']} (Source Code Reference)",
                    explanation="Script command keywords referenced inside source code string table or documentation. Excluded from scoring.",
                    evidence={
                        "rule_id": m["rule_id"],
                        "category": m["category"],
                        "matched_strings": m["matched_strings"]
                    },
                    points=0.0
                ))
            else:
                findings.append(Finding(
                    category="YARA",
                    check_name=m["category"],
                    status="HIGH_RISK" if m["severity"] == "HIGH" else "SUSPICIOUS",
                    severity="HIGH" if m["severity"] == "HIGH" else "MEDIUM",
                    title=f"YARA Match: {m['rule_name']}",
                    explanation=(
                        f"{m['description']} "
                        "(Configured pattern matched; does not establish runtime malice)."
                    ),
                    evidence={
                        "rule_id": m["rule_id"],
                        "category": m["category"],
                        "matched_strings": m["matched_strings"]
                    },
                    points=m["points"]
                ))
    else:
        findings.append(Finding(
            category="YARA",
            check_name="Pattern Scan",
            status="PASS",
            severity="INFO",
            title="No Configured YARA Patterns Matched",
            explanation=(
                "The sample was scanned against all active local YARA threat indicators without matching "
                "any configured signatures. Notice: Absence of pattern matches does not guarantee safety."
            ),
            evidence={"rules_scanned": len(engine_obj) if engine_type == "pure" else "Active Bundle"}
        ))

    total_rules = len(engine_obj) if engine_type == "pure" else len(get_rule_files(target_dir))

    yara_result = {
        "rules_loaded": total_rules,
        "rules_matched": len(matches),
        "matches": matches,
        "engine": "native" if engine_type == "native" else "pure_python",
        "scan_time_seconds": round(time.time() - start_time, 3)
    }

    return yara_result, findings
