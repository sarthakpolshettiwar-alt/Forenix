"""
Dedicated IOC Extraction, Classification, Normalization, and Deduplication Engine for Forenix Module 4.
Extracts forensic indicators across PE, PDF, Office, Archive, YARA, and raw sample streams.
CRITICAL SAFETY:
- NEVER executes commands or scripts.
- NEVER requests, browses, or connects to extracted URLs, IPs, or domains.
- NEVER contacts extracted email addresses.
"""

import os
import re
import ipaddress
import logging
from typing import Dict, Any, List, Set, Tuple, Optional
from urllib.parse import urlparse
import tldextract

from ..config import (
    MAX_IOCS_PER_TYPE,
    MAX_TOTAL_IOCS,
    MAX_STRING_SCAN_BYTES
)
from ..models.finding import Finding

logger = logging.getLogger(__name__)

# TLD Extract instance without remote cache downloading to stay offline & fast
_tld_extractor = tldextract.TLDExtract(cache_dir=None)

# =====================================================================
# Strict Validation & Extraction Regex Patterns
# =====================================================================

RE_URL = re.compile(
    r'(?:https?):\/\/[a-zA-Z0-9][-a-zA-Z0-9@:%._\+~#=]{1,256}'
    r'(?::\d{1,5})?'
    r'(?:\/[a-zA-Z0-9@:%_\+.~#?&/=!$\*,\(\)\{\}\[\]\-]*)?',
    re.IGNORECASE
)

RE_DOMAIN_CANDIDATE = re.compile(
    r'\b[a-zA-Z0-9](?:[a-zA-Z0-9\-]{0,61}[a-zA-Z0-9])?(?:\.[a-zA-Z0-9](?:[a-zA-Z0-9\-]{0,61}[a-zA-Z0-9])?)+\b',
    re.IGNORECASE
)

RE_IPV4 = re.compile(
    r'\b(?:(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\.){3}'
    r'(?:25[0-5]|2[0-4][0-9]|[01]?[0-9][0-9]?)\b'
)

RE_IPV6 = re.compile(
    r'\b(?:[0-9a-fA-F]{1,4}:){7}[0-9a-fA-F]{1,4}\b|'
    r'\b(?:[0-9a-fA-F]{1,4}:)*:[0-9a-fA-F]{1,4}\b',
    re.IGNORECASE
)

RE_EMAIL = re.compile(
    r'\b[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+(?:\.[a-zA-Z0-9-]+)+\b',
    re.IGNORECASE
)

RE_MD5 = re.compile(r'\b[a-fA-F0-9]{32}\b')
RE_SHA1 = re.compile(r'\b[a-fA-F0-9]{40}\b')
RE_SHA256 = re.compile(r'\b[a-fA-F0-9]{64}\b')

# Non-network forensic indicators
RE_FILE_PATH_WIN = re.compile(
    r'(?:[a-zA-Z]:\\|%[a-zA-Z_]+%\\|\\\\[a-zA-Z0-9._-]+\\)'
    r'(?:[^<>:"/\\|?*\r\n\t]+\\)*'
    r'[^<>:"/\\|?*\r\n\t]+',
    re.IGNORECASE
)

RE_FILE_PATH_NIX = re.compile(
    r'/(?:tmp|var|etc|usr|bin|sbin|opt|home|root)/[a-zA-Z0-9._/-]+'
)

RE_REGISTRY_PATH = re.compile(
    r'\b(?:HKLM|HKCU|HKCR|HKU|HKEY_LOCAL_MACHINE|HKEY_CURRENT_USER|HKEY_CLASSES_ROOT|HKEY_USERS)'
    r'\\[a-zA-Z0-9_\\\-]+\b',
    re.IGNORECASE
)

RE_COMMAND = re.compile(
    r'\b(?:cmd(?:\.exe)?\s+/[cCkK]|wscript(?:\.exe)?|cscript(?:\.exe)?|'
    r'rundll32(?:\.exe)?|regsvr32(?:\.exe)?|mshta(?:\.exe)?|'
    r'certutil(?:\.exe)?\s+-(?:urlcache|decode)|bitsadmin(?:\.exe)?|'
    r'vssadmin(?:\.exe)?\s+delete\s+shadows)\b.*',
    re.IGNORECASE
)

RE_POWERSHELL = re.compile(
    r'\b(?:powershell(?:\.exe)?|pwsh(?:\.exe)?)\b.*|'
    r'(?:-enc(?:odedcommand)?\s+[a-zA-Z0-9+/=]{10,}|'
    r'-(?:executionpolicy\s+bypass|nop(?:rofile)?|w(?:indowstyle)?\s+hidden)|'
    r'downloadstring|downloadfile|invoke-webrequest|invoke-expression|\biex\b|'
    r'new-object\s+net\.webclient|system\.net\.webclient)',
    re.IGNORECASE
)

# Common common non-domain filename extensions or file references to ignore as standalone domains
IGNORED_DOMAIN_EXTENSIONS = {
    "dll", "exe", "sys", "drv", "ocx", "cpl", "scr", "obj", "bin",
    "cpp", "h", "c", "py", "rs", "go", "java", "class", "txt", "log",
    "png", "jpg", "jpeg", "gif", "bmp", "ico", "wav", "mp3", "json", "xml"
}

# Standard benign DLL files that look like domain names (e.g. kernel32.dll)
SYSTEM_NAMES = {
    "kernel32.dll", "ntdll.dll", "user32.dll", "gdi32.dll", "advapi32.dll",
    "shell32.dll", "ole32.dll", "oleaut32.dll", "ws2_32.dll", "msvcrt.dll"
}


class IOC:
    """Represents a canonical, normalized Indicator of Compromise with provenance."""

    def __init__(
        self,
        ioc_type: str,
        value: str,
        source: str,
        location: Optional[str] = None,
        context: Optional[str] = None,
        extra: Optional[Dict[str, Any]] = None
    ):
        self.type: str = ioc_type
        self.value: str = value
        self.sources: Set[str] = {source}
        self.locations: List[Dict[str, str]] = []
        if location or context:
            self.locations.append({
                "source": source,
                "location": str(location or ""),
                "context": str(context or "")[:120]
            })
        self.occurrences: int = 1
        self.extra: Dict[str, Any] = extra or {}

    def add_source(self, source: str, location: Optional[str] = None, context: Optional[str] = None):
        self.occurrences += 1
        self.sources.add(source)
        if location or context:
            loc_entry = {
                "source": source,
                "location": str(location or ""),
                "context": str(context or "")[:120]
            }
            if loc_entry not in self.locations:
                self.locations.append(loc_entry)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": self.type,
            "value": self.value,
            "sources": sorted(list(self.sources)),
            "occurrences": self.occurrences,
            "locations": self.locations[:10],
            "extra": self.extra
        }


class IOCService:
    """Service providing extraction, normalization, deduplication, and provenance tracking for IOCs."""

    def __init__(self):
        self._indicators: Dict[Tuple[str, str], IOC] = {}

    def reset(self):
        self._indicators.clear()

    # -----------------------------------------------------------------
    # Normalizers
    # -----------------------------------------------------------------

    @staticmethod
    def normalize_url(raw_url: str) -> Optional[str]:
        """
        Cleans surrounding brackets/quotes/punctuation, lowercases scheme & host,
        preserves meaningful path and query.
        """
        if not raw_url:
            return None
        cleaned = raw_url.strip()
        for _ in range(3):
            cleaned = cleaned.strip("<>\"'[](){},;*$`").rstrip(".,;:)>\"'")
        if not (cleaned.startswith("http://") or cleaned.startswith("https://")):
            return None
        try:
            parsed = urlparse(cleaned)
            if not parsed.netloc:
                return None
            norm_scheme = parsed.scheme.lower()
            norm_netloc = parsed.netloc.lower()
            norm_path = parsed.path or "/"
            norm_query = f"?{parsed.query}" if parsed.query else ""
            norm_fragment = f"#{parsed.fragment}" if parsed.fragment else ""
            return f"{norm_scheme}://{norm_netloc}{norm_path}{norm_query}{norm_fragment}"
        except Exception:
            return None

    @staticmethod
    def normalize_domain(candidate: str) -> Optional[Tuple[str, str]]:
        """
        Extracts and normalizes (hostname, registered_domain).
        Validates against non-domain filenames or numeric strings.
        """
        if not candidate:
            return None
        cand = candidate.strip().lower().rstrip(".")
        if cand in SYSTEM_NAMES:
            return None
        # Reject if pure numbers or IP-like
        if re.match(r'^\d+(\.\d+)*$', cand):
            return None
        
        # Extract via tldextract
        try:
            ext = _tld_extractor(cand)
            suffix = ext.suffix
            if not suffix:
                return None
            if suffix.lower() in IGNORED_DOMAIN_EXTENSIONS:
                return None
            
            reg_dom = getattr(ext, 'top_domain_under_public_suffix', None) or ext.registered_domain
            hostname = ext.fqdn or cand
            if not reg_dom:
                return None
            return (hostname, reg_dom)
        except Exception:
            return None

    @staticmethod
    def normalize_ipv4(candidate: str) -> Optional[str]:
        """Validates IPv4 string and returns canonical textual representation."""
        if not candidate:
            return None
        candidate = candidate.strip()
        try:
            ip = ipaddress.IPv4Address(candidate)
            return str(ip)
        except ValueError:
            return None

    @staticmethod
    def normalize_ipv6(candidate: str) -> Optional[str]:
        """Validates IPv6 string and returns canonical compressed representation."""
        if not candidate:
            return None
        candidate = candidate.strip().strip("[]")
        try:
            ip = ipaddress.IPv6Address(candidate)
            return str(ip)
        except ValueError:
            return None

    @staticmethod
    def normalize_email(candidate: str) -> Optional[Tuple[str, str]]:
        """Validates email and returns (normalized_email, normalized_domain)."""
        if not candidate:
            return None
        cand = candidate.strip().strip("<>\"'(),;")
        if "@" not in cand:
            return None
        parts = cand.split("@", 1)
        if len(parts) != 2:
            return None
        local, domain = parts[0], parts[1].lower()
        if not domain or "." not in domain:
            return None
        return (f"{local}@{domain}", domain)

    @staticmethod
    def normalize_hash(candidate: str, expected_type: str) -> Optional[str]:
        """Validates hex format and expected length for cryptographic hashes."""
        if not candidate:
            return None
        clean = candidate.strip().lower()
        lengths = {"MD5": 32, "SHA1": 40, "SHA256": 64}
        if expected_type in lengths and len(clean) == lengths[expected_type]:
            if all(c in "0123456789abcdef" for c in clean):
                return clean
        return None

    # -----------------------------------------------------------------
    # Registration & Deduplication
    # -----------------------------------------------------------------

    def register_ioc(
        self,
        ioc_type: str,
        value: str,
        source: str,
        location: Optional[str] = None,
        context: Optional[str] = None,
        extra: Optional[Dict[str, Any]] = None
    ) -> bool:
        """
        Adds an IOC or updates existing canonical IOC with new source/provenance.
        Enforces per-type and global bounds.
        """
        if not value:
            return False

        key = (ioc_type, value)
        if key in self._indicators:
            self._indicators[key].add_source(source, location, context)
            if extra:
                self._indicators[key].extra.update(extra)
            return True

        # Check bounds
        current_type_count = sum(1 for (t, _) in self._indicators if t == ioc_type)
        if current_type_count >= MAX_IOCS_PER_TYPE:
            return False
        if len(self._indicators) >= MAX_TOTAL_IOCS:
            return False

        self._indicators[key] = IOC(
            ioc_type=ioc_type,
            value=value,
            source=source,
            location=location,
            context=context,
            extra=extra
        )
        return True

    # -----------------------------------------------------------------
    # Aggregated Extraction from Analyzers & File Stream
    # -----------------------------------------------------------------

    def extract_from_pe(self, pe_data: Dict[str, Any]) -> None:
        """Extracts indicators from PE analyzer structures."""
        if not pe_data or not pe_data.get("is_pe"):
            return

        source = "PE Analysis"

        # Suspicious APIs
        for api in pe_data.get("suspicious_apis", []):
            name = api.get("name") if isinstance(api, dict) else str(api)
            # Suspicious APIs are findings, not network IOCs, but command-like or injection strings can be noted
            pass

        # Correlated Capabilities
        for cap in pe_data.get("correlated_capabilities", []):
            pass

    def extract_from_pdf(self, pdf_data: Dict[str, Any]) -> None:
        """Extracts indicators from PDF analyzer results."""
        if not pdf_data or not pdf_data.get("is_pdf"):
            return

        source = "PDF Analysis"

        # URLs
        for url_item in pdf_data.get("urls", []):
            url_str = url_item.get("url") if isinstance(url_item, dict) else str(url_item)
            norm_url = self.normalize_url(url_str)
            if norm_url:
                self.register_ioc("URL", norm_url, source, location="URI Action", context=url_str)
                # Also extract domain from URL
                parsed = urlparse(norm_url)
                dom_info = self.normalize_domain(parsed.hostname or "")
                if dom_info:
                    hostname, root_dom = dom_info
                    self.register_ioc("DOMAIN", hostname, source, location="PDF URL", extra={"registered_domain": root_dom})

        for ext_url in pdf_data.get("external_urls", []):
            norm_url = self.normalize_url(ext_url)
            if norm_url:
                self.register_ioc("URL", norm_url, source, location="External URI", context=ext_url)
                parsed = urlparse(norm_url)
                dom_info = self.normalize_domain(parsed.hostname or "")
                if dom_info:
                    hostname, root_dom = dom_info
                    self.register_ioc("DOMAIN", hostname, source, location="PDF External URL", extra={"registered_domain": root_dom})

        # JavaScript snippets (e.g. app.launchURL, eval, scripts, urls)
        for snip in pdf_data.get("javascript_snippets", []):
            if isinstance(snip, str) and snip:
                self._extract_from_text_block(snip, source="PDF JavaScript")

        # Extracted page text (passive extraction, strictly informational provenance)
        for p_txt in pdf_data.get("extracted_text", []):
            if isinstance(p_txt, str) and p_txt:
                self._extract_from_text_block(p_txt, source="PDF Page Text", location="Page Text (Informational)")

        # Decompressed stream samples
        for s_sample in pdf_data.get("stream_samples", []):
            if isinstance(s_sample, str) and s_sample:
                self._extract_from_text_block(s_sample, source="PDF Content Stream")

        # Launch action targets (e.g. cmd.exe, powershell.exe, C:\payload.exe)
        for target in pdf_data.get("launch_targets", []):
            if isinstance(target, str) and target:
                self._extract_from_text_block(target, source="PDF Launch Action Target")

        # Embedded files
        for emb_name in pdf_data.get("embedded_file_names", []):
            if any(emb_name.lower().endswith(ext) for ext in [".exe", ".dll", ".ps1", ".vbs", ".bat", ".scr"]):
                self.register_ioc("FILE_PATH", emb_name, source, location="Embedded Attachment")

    def extract_from_office(self, office_data: Dict[str, Any]) -> None:
        """Extracts indicators from Office analyzer results."""
        if not office_data or not office_data.get("is_office"):
            return

        source = "Office Analysis"

        # Hyperlinks
        for link in office_data.get("hyperlinks", []):
            target = link.get("target") if isinstance(link, dict) else str(link)
            norm_url = self.normalize_url(target)
            if norm_url:
                self.register_ioc("URL", norm_url, source, location="Hyperlink", context=target)
                parsed = urlparse(norm_url)
                dom_info = self.normalize_domain(parsed.hostname or "")
                if dom_info:
                    hostname, root_dom = dom_info
                    self.register_ioc("DOMAIN", hostname, source, location="Hyperlink Target", extra={"registered_domain": root_dom})

        # External Relationships
        for rel in office_data.get("external_relationships", []):
            target = rel.get("target") if isinstance(rel, dict) else str(rel)
            rel_type = rel.get("type", "Relationship") if isinstance(rel, dict) else "Relationship"
            norm_url = self.normalize_url(target)
            if norm_url:
                self.register_ioc("URL", norm_url, source, location=f"External Rel ({rel_type})", context=target)
                parsed = urlparse(norm_url)
                dom_info = self.normalize_domain(parsed.hostname or "")
                if dom_info:
                    hostname, root_dom = dom_info
                    self.register_ioc("DOMAIN", hostname, source, location="External Rel Target", extra={"registered_domain": root_dom})

        # VBA code inspection for embedded commands / PowerShell
        for module in office_data.get("vba_modules", []):
            code = module.get("code", "") if isinstance(module, dict) else ""
            mod_name = module.get("name", "VBA") if isinstance(module, dict) else "VBA"
            if code:
                self._extract_from_text_block(code, source=f"Office VBA ({mod_name})")

    def extract_from_archive(self, archive_data: Dict[str, Any]) -> None:
        """Extracts indicators from archive listings."""
        if not archive_data or not archive_data.get("is_archive"):
            return

        source = "Archive Analysis"

        for entry in archive_data.get("tree", []):
            name = entry.get("name", "")
            if entry.get("is_executable") or entry.get("is_script"):
                self.register_ioc("FILE_PATH", name, source, location="Archive Member")
            entry_hash = entry.get("sha256")
            if entry_hash:
                norm_hash = self.normalize_hash(entry_hash, "SHA256")
                if norm_hash:
                    self.register_ioc("SHA256", norm_hash, source, location=f"Archive Entry ({name})")

    def extract_from_yara(self, yara_data: Dict[str, Any]) -> None:
        """Extracts indicators from matched YARA rules and string hits."""
        if not yara_data:
            return
        matches = yara_data.get("matches") or yara_data.get("matched_rules") or []
        if not matches:
            return

        source = "YARA Pattern Match"

        for match in matches:
            rule_name = match.get("rule_name") or match.get("rule_id", "YARA")
            for str_match in match.get("matched_strings", []):
                val = str_match.get("data", "")
                if isinstance(val, str):
                    clean_val = re.sub(r'^\[[^\]]+\]\s*', '', val)
                    self._extract_from_text_block(clean_val, source=f"YARA ({rule_name})", location=f"Offset {str_match.get('offset')}")

    def extract_from_raw_file(self, file_path: str) -> None:
        """
        Reads sample content up to MAX_STRING_SCAN_BYTES and extracts ASCII/UTF-16LE strings
        to extract URLs, IPs, emails, hashes, paths, registry, and commands.
        """
        source = "Embedded Strings"
        try:
            with open(file_path, "rb") as f:
                data = f.read(MAX_STRING_SCAN_BYTES)
        except Exception as exc:
            logger.warning("Could not read raw bytes for IOC scan: %s", exc)
            return

        ext = os.path.splitext(file_path)[1].lower()
        if ext in {'.jpg', '.jpeg', '.png', '.gif', '.bmp', '.webp', '.tiff', '.ico'}:
            return  # Media image files are binary assets, not executable command containers

        is_text_or_code = ext in {'.py', '.txt', '.md', '.log', '.csv', '.json', '.xml', '.yaml', '.yml', '.c', '.cpp', '.h', '.java'}
        loc = "Source Code / Text Document (Informational)" if is_text_or_code else None

        # 1. ASCII strings
        ascii_matches = re.findall(b'[\x20-\x7e]{6,}', data)
        for b_str in ascii_matches[:1000]:
            try:
                s = b_str.decode("ascii", errors="ignore")
                self._extract_from_text_block(s, source=source, location=loc)
            except Exception:
                pass

        # 2. UTF-16LE strings (common in Windows PE / Office)
        utf16_matches = re.findall(b'(?:[\x20-\x7e]\x00){6,}', data)
        for b_str in utf16_matches[:1000]:
            try:
                s = b_str.decode("utf-16le", errors="ignore")
                self._extract_from_text_block(s, source=f"{source} (UTF-16)", location=loc)
            except Exception:
                pass

    def _extract_from_text_block(self, text: str, source: str, location: Optional[str] = None) -> None:
        """Helper to scan an arbitrary string of text for all IOC categories."""
        if not text:
            return

        # URLs
        for m in RE_URL.finditer(text):
            raw = m.group(0)
            norm = self.normalize_url(raw)
            if norm:
                self.register_ioc("URL", norm, source, location=location, context=raw)
                parsed = urlparse(norm)
                dom_info = self.normalize_domain(parsed.hostname or "")
                if dom_info:
                    hostname, root_dom = dom_info
                    self.register_ioc("DOMAIN", hostname, source, location=location, extra={"registered_domain": root_dom})

        # Standalone Domain Candidates (not part of URL or email)
        for m in RE_DOMAIN_CANDIDATE.finditer(text):
            raw = m.group(0)
            dom_info = self.normalize_domain(raw)
            if dom_info:
                hostname, root_dom = dom_info
                self.register_ioc("DOMAIN", hostname, source, location=location, extra={"registered_domain": root_dom})


        # IPv4
        for m in RE_IPV4.finditer(text):
            raw = m.group(0)
            norm = self.normalize_ipv4(raw)
            if norm:
                # Discard 0.0.0.0, 255.255.255.255, 127.0.0.1 if trivial, but keep valid IPs
                self.register_ioc("IPV4", norm, source, location=location, extra={"version": 4})

        # IPv6
        for m in RE_IPV6.finditer(text):
            raw = m.group(0)
            norm = self.normalize_ipv6(raw)
            if norm:
                self.register_ioc("IPV6", norm, source, location=location, extra={"version": 6})

        # Emails
        for m in RE_EMAIL.finditer(text):
            raw = m.group(0)
            em_norm = self.normalize_email(raw)
            if em_norm:
                norm_email, dom = em_norm
                self.register_ioc("EMAIL", norm_email, source, location=location, extra={"domain": dom})

        # Hashes (only if explicitly matching lengths)
        for m in RE_SHA256.finditer(text):
            raw = m.group(0)
            norm = self.normalize_hash(raw, "SHA256")
            if norm:
                self.register_ioc("SHA256", norm, source, location=location)

        for m in RE_SHA1.finditer(text):
            raw = m.group(0)
            norm = self.normalize_hash(raw, "SHA1")
            if norm:
                self.register_ioc("SHA1", norm, source, location=location)

        for m in RE_MD5.finditer(text):
            raw = m.group(0)
            norm = self.normalize_hash(raw, "MD5")
            if norm:
                self.register_ioc("MD5", norm, source, location=location)

        # Non-network forensic indicators
        # Windows Paths
        for m in RE_FILE_PATH_WIN.finditer(text):
            val = m.group(0).strip()
            if len(val) >= 8 and "\\" in val:
                self.register_ioc("FILE_PATH", val, source, location=location)

        # Unix Paths
        for m in RE_FILE_PATH_NIX.finditer(text):
            val = m.group(0).strip()
            if len(val) >= 6:
                self.register_ioc("FILE_PATH", val, source, location=location)

        # Registry Keys
        for m in RE_REGISTRY_PATH.finditer(text):
            val = m.group(0).strip()
            self.register_ioc("REGISTRY_PATH", val, source, location=location)

        # PowerShell Indicators
        for m in RE_POWERSHELL.finditer(text):
            val = m.group(0).strip()[:100]
            self.register_ioc("POWERSHELL", val, source, location=location)

        # Command Indicators
        for m in RE_COMMAND.finditer(text):
            val = m.group(0).strip()[:100]
            self.register_ioc("COMMAND", val, source, location=location)

    # -----------------------------------------------------------------
    # Results & Findings Assembly
    # -----------------------------------------------------------------

    def get_results(self) -> Dict[str, Any]:
        """Returns structured IOC results grouped and summary counts."""
        ioc_list = [ioc.to_dict() for ioc in self._indicators.values()]
        
        # Sort IOCs by occurrences desc then value
        ioc_list.sort(key=lambda x: (len(x["sources"]), x["occurrences"]), reverse=True)

        counts_by_type: Dict[str, int] = {}
        for ioc in ioc_list:
            t = ioc["type"]
            counts_by_type[t] = counts_by_type.get(t, 0) + 1

        return {
            "total_iocs": len(ioc_list),
            "counts_by_type": counts_by_type,
            "indicators": ioc_list
        }

    def generate_findings(self) -> List[Finding]:
        """
        Emits normalized Finding objects for actionable indicators.
        Text-only keyword matches (in page text, documentation, or string tables)
        are categorized as strictly INFORMATIONAL with 0.0 points.
        """
        findings: List[Finding] = []
        results = self.get_results()
        indicators = results["indicators"]

        ps_iocs = [i for i in indicators if i["type"] == "POWERSHELL"]
        cmd_iocs = [i for i in indicators if i["type"] == "COMMAND"]
        reg_iocs = [i for i in indicators if i["type"] == "REGISTRY_PATH"]
        url_iocs = [i for i in indicators if i["type"] == "URL"]

        # Helper to check if an indicator originates ONLY from page text / document prose / source code
        def is_prose_only(ioc_item: Dict[str, Any]) -> bool:
            locations = ioc_item.get("locations", [])
            if not locations:
                return False
            loc_strings = []
            for l in locations:
                if isinstance(l, dict):
                    loc_strings.append(str(l.get("location", "")))
                else:
                    loc_strings.append(str(l))
            return any("Page Text" in s or "Informational" in s or "Prose" in s or "Source Code" in s for s in loc_strings)

        # Helper to check for download-and-execute primitives in decoded command
        def is_download_and_execute(cmd_str: str) -> bool:
            m = re.search(r'(?:-enc|-encodedcommand|-e)\s+([A-Za-z0-9+/=]{10,})', cmd_str, re.IGNORECASE)
            if m:
                b64_str = m.group(1)
                try:
                    import base64
                    decoded = base64.b64decode(b64_str)
                    try:
                        decoded_text = decoded.decode('utf-16le')
                    except Exception:
                        decoded_text = decoded.decode('utf-8', errors='ignore')
                    danger_tokens = [
                        'downloadstring', 'downloadfile', 'invoke-webrequest', 'iwr', 'iex',
                        'invoke-expression', 'webclient', 'start-process', 'curl', 'wget', 'bitsadmin', 'net.webclient'
                    ]
                    if any(tok in decoded_text.lower() for tok in danger_tokens):
                        return True
                except Exception:
                    pass
            # Raw string check: must contain BOTH execution directive and download/webclient directive
            cmd_lower = cmd_str.lower()
            has_dl = any(tok in cmd_lower for tok in ['downloadstring', 'downloadfile', 'invoke-webrequest', 'webclient', 'net.webclient', 'bitstransfer', 'curl', 'wget'])
            has_exec = any(tok in cmd_lower for tok in ['iex', 'invoke-expression', 'powershell', '-enc', 'start-process'])
            return has_dl and has_exec

        # 1. PowerShell Indicators
        actionable_ps = [i for i in ps_iocs if not is_prose_only(i)]
        prose_ps = [i for i in ps_iocs if is_prose_only(i)]

        if actionable_ps:
            # Check if any actionable invocation contains download-and-execute
            has_dl_exec = any(is_download_and_execute(i["value"]) for i in actionable_ps)
            has_encoded = any(re.search(r'(?:-enc|-encodedcommand|-e)\s', i["value"], re.IGNORECASE) for i in actionable_ps)

            if has_dl_exec:
                findings.append(Finding(
                    category="IOC Intelligence",
                    check_name="Suspicious PowerShell Indicator",
                    status="HIGH_RISK",
                    severity="HIGH",
                    title=f"Encoded Download-and-Execute PowerShell Command Detected ({len(actionable_ps)})",
                    explanation="PowerShell invocation decodes to active network retrieval or dynamic execution primitives.",
                    evidence={"indicators": [i["value"] for i in actionable_ps[:5]]},
                    points=35.0
                ))
            elif has_encoded:
                findings.append(Finding(
                    category="IOC Intelligence",
                    check_name="Suspicious PowerShell Indicator",
                    status="SUSPICIOUS",
                    severity="MEDIUM",
                    title=f"Encoded PowerShell Execution Directive ({len(actionable_ps)})",
                    explanation="Script contains encoded command flags (-enc / -encodedcommand) requiring static inspection.",
                    evidence={"indicators": [i["value"] for i in actionable_ps[:5]]},
                    points=15.0
                ))
            else:
                findings.append(Finding(
                    category="IOC Intelligence",
                    check_name="Suspicious PowerShell Indicator",
                    status="INFO",
                    severity="LOW",
                    title=f"PowerShell Execution Reference ({len(actionable_ps)})",
                    explanation="Standard PowerShell command reference identified in executable or script.",
                    evidence={"indicators": [i["value"] for i in actionable_ps[:5]]},
                    points=0.0
                ))
        elif prose_ps:
            findings.append(Finding(
                category="IOC Intelligence",
                check_name="Suspicious PowerShell Indicator",
                status="INFO",
                severity="INFO",
                title=f"PowerShell Command Mention in Document Prose ({len(prose_ps)})",
                explanation="Text string 'powershell' was noted in passive document text/prose. Excluded from scoring.",
                evidence={"indicators": [i["value"] for i in prose_ps[:5]]},
                points=0.0
            ))

        # 2. Command Shell Indicators
        actionable_cmd = [i for i in cmd_iocs if not is_prose_only(i)]
        prose_cmd = [i for i in cmd_iocs if is_prose_only(i)]

        if actionable_cmd:
            findings.append(Finding(
                category="IOC Intelligence",
                check_name="Suspicious Command Execution",
                status="SUSPICIOUS",
                severity="MEDIUM",
                title=f"Command Shell Directive Detected ({len(actionable_cmd)})",
                explanation="System command invocation directive (e.g. cmd.exe /c, wscript.shell) located in script or macro.",
                evidence={"indicators": [i["value"] for i in actionable_cmd[:5]]},
                points=15.0
            ))
        elif prose_cmd:
            findings.append(Finding(
                category="IOC Intelligence",
                check_name="Suspicious Command Execution",
                status="INFO",
                severity="INFO",
                title=f"Command Shell Reference in Document Prose ({len(prose_cmd)})",
                explanation="Command shell keyword extracted from passive document prose. Excluded from scoring.",
                evidence={"indicators": [i["value"] for i in prose_cmd[:5]]},
                points=0.0
            ))

        # 3. Registry Persistence Indicators
        actionable_reg = [i for i in reg_iocs if not is_prose_only(i)]
        prose_reg = [i for i in reg_iocs if is_prose_only(i)]

        if actionable_reg:
            findings.append(Finding(
                category="IOC Intelligence",
                check_name="Registry Persistence Target",
                status="SUSPICIOUS",
                severity="LOW",
                title=f"Registry Persistence Paths Detected ({len(actionable_reg)})",
                explanation="Windows Registry persistence keys extracted from script or binary.",
                evidence={"indicators": [i["value"] for i in actionable_reg[:5]]},
                points=10.0
            ))
        elif prose_reg:
            findings.append(Finding(
                category="IOC Intelligence",
                check_name="Registry Persistence Target",
                status="INFO",
                severity="INFO",
                title=f"Registry Key Mentions in Prose ({len(prose_reg)})",
                explanation="Registry key names mentioned in passive document prose. Excluded from scoring.",
                evidence={"indicators": [i["value"] for i in prose_reg[:5]]},
                points=0.0
            ))

        # 4. Network URLs (Informational)
        if url_iocs:
            findings.append(Finding(
                category="IOC Intelligence",
                check_name="Network Indicators",
                status="INFO",
                severity="INFO",
                title=f"Network URLs Discovered ({len(url_iocs)})",
                explanation="Extracted network URLs are cataloged for threat intelligence enrichment.",
                evidence={"sample_urls": [i["value"] for i in url_iocs[:5]]},
                points=0.0
            ))

        return findings
