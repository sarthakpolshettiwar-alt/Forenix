"""
Configuration and safety limits for Forenix Module 4 (Malware Analysis & File Threat Intelligence).
All limits are strictly enforced to prevent DoS, Zip-Bombs, and excessive resource consumption.
"""

import os

# Maximum file size permitted for static analysis upload (default: 50MB, minimum: 1KB)
MAX_ANALYSIS_FILE_SIZE = max(1024, int(os.environ.get('MODULE4_MAX_FILE_SIZE', 50 * 1024 * 1024)))

# Maximum archive recursion depth (e.g. zip -> zip -> zip = depth 3, minimum: 1)
MAX_ARCHIVE_DEPTH = max(1, int(os.environ.get('MODULE4_MAX_ARCHIVE_DEPTH', 3)))

# Maximum number of total archive entries inspected across all levels (minimum: 1)
MAX_ARCHIVE_FILES = max(1, int(os.environ.get('MODULE4_MAX_ARCHIVE_FILES', 500)))

# Maximum allowed total uncompressed size across an archive extraction/inspection (default: 100MB, minimum: 1KB)
MAX_TOTAL_UNCOMPRESSED_SIZE = max(1024, int(os.environ.get('MODULE4_MAX_TOTAL_UNCOMPRESSED_SIZE', 100 * 1024 * 1024)))

# Maximum allowed size for a single uncompressed member file (default: 25MB, minimum: 1KB)
MAX_SINGLE_ENTRY_SIZE = max(1024, int(os.environ.get('MODULE4_MAX_SINGLE_ENTRY_SIZE', 25 * 1024 * 1024)))

# Maximum allowed compression ratio before flagging as a potential Zip-Bomb / Decompression Bomb (minimum: 1.0)
# e.g., ratio of 100 means 1MB compressed cannot expand to more than 100MB
MAX_COMPRESSION_RATIO = max(1.0, float(os.environ.get('MODULE4_MAX_COMPRESSION_RATIO', 100.0)))

# Chunk size for streaming file hashing and entropy calculation (64KB)
CHUNK_SIZE = 64 * 1024

# Directory for staging uploaded files before analysis (outside public static tree)
MODULE4_UPLOAD_DIR = os.environ.get('MODULE4_UPLOAD_DIR', '')

# Supported initial archive extensions
SUPPORTED_ARCHIVE_EXTENSIONS = {'.zip'}

# Known executable and script extensions for classification
EXECUTABLE_EXTENSIONS = {
    '.exe', '.dll', '.scr', '.sys', '.drv', '.com', '.msi', '.ocx', '.cpl',
    '.jar', '.bin', '.elf', '.so', '.dylib', '.msc'
}

SCRIPT_EXTENSIONS = {
    '.ps1', '.bat', '.cmd', '.vbs', '.vbe', '.js', '.jse', '.wsf', '.wsh',
    '.sh', '.bash', '.py', '.hta', '.reg', '.inf'
}

DOCUMENT_EXTENSIONS = {
    '.pdf', '.doc', '.docx', '.docm', '.xls', '.xlsx', '.xlsm', '.ppt', '.pptx', '.pptm', '.rtf', '.odt'
}

IMAGE_EXTENSIONS = {
    '.jpg', '.jpeg', '.png', '.gif', '.bmp', '.webp', '.tiff', '.svg', '.ico'
}

# PDF Analysis limits
PDF_MAX_PAGES = int(os.environ.get('MODULE4_PDF_MAX_PAGES', 500))
PDF_MAX_EXTRACTED_URLS = int(os.environ.get('MODULE4_PDF_MAX_EXTRACTED_URLS', 100))
PDF_MAX_JS_SNIPPET_LENGTH = int(os.environ.get('MODULE4_PDF_MAX_JS_SNIPPET_LENGTH', 2048))

# Office Analysis limits
OFFICE_MAX_VBA_MODULES = int(os.environ.get('MODULE4_OFFICE_MAX_VBA_MODULES', 50))
OFFICE_MAX_RELATIONSHIPS = int(os.environ.get('MODULE4_OFFICE_MAX_RELATIONSHIPS', 200))
OFFICE_MAX_HYPERLINKS = int(os.environ.get('MODULE4_OFFICE_MAX_HYPERLINKS', 100))

# YARA configuration & resource limits
YARA_TIMEOUT_SECONDS = int(os.environ.get('MODULE4_YARA_TIMEOUT_SECONDS', 10))
YARA_MAX_RULE_FILES = int(os.environ.get('MODULE4_YARA_MAX_RULE_FILES', 50))
YARA_MAX_RULE_SIZE = int(os.environ.get('MODULE4_YARA_MAX_RULE_SIZE', 1024 * 1024))

# =====================================================================
# Threat Intelligence Configuration & Limits (Prompt 5)
# =====================================================================
TI_REQUEST_TIMEOUT_SECONDS = int(os.environ.get('MODULE4_TI_REQUEST_TIMEOUT', 5))
TI_TOTAL_TIMEOUT_SECONDS = int(os.environ.get('MODULE4_TI_TOTAL_TIMEOUT', 15))
MAX_TI_LOOKUPS_PER_SCAN = int(os.environ.get('MODULE4_MAX_TI_LOOKUPS', 10))
TI_CACHE_TTL_SECONDS = int(os.environ.get('MODULE4_TI_CACHE_TTL', 86400))  # 24 hours
MAX_IOCS_PER_TYPE = int(os.environ.get('MODULE4_MAX_IOCS_PER_TYPE', 50))
MAX_TOTAL_IOCS = int(os.environ.get('MODULE4_MAX_TOTAL_IOCS', 250))
MAX_STRING_SCAN_BYTES = int(os.environ.get('MODULE4_MAX_STRING_SCAN_BYTES', 5 * 1024 * 1024))

# Privacy & Security: NEVER upload full file binaries to external providers by default
ALLOW_TI_FULL_FILE_UPLOAD = os.environ.get('MODULE4_ALLOW_TI_FILE_UPLOAD', 'false').lower() == 'true'

# Providers enabled list
TI_PROVIDERS_ENABLED = [
    p.strip().lower() for p in os.environ.get(
        'MODULE4_TI_PROVIDERS_ENABLED',
        'virustotal,urlhaus,malwarebazaar,abuseipdb,otx'
    ).split(',') if p.strip()
]

# API Keys (strictly server-side, never exposed to clients/frontend/logs)
VT_API_KEY = os.environ.get('VT_API_KEY') or os.environ.get('VIRUSTOTAL_API_KEY', '')
URLHAUS_API_KEY = os.environ.get('URLHAUS_API_KEY', '')
MALWAREBAZAAR_API_KEY = os.environ.get('MALWAREBAZAAR_API_KEY', '')
ABUSEIPDB_API_KEY = os.environ.get('ABUSEIPDB_API_KEY', '')
OTX_API_KEY = os.environ.get('OTX_API_KEY', '')

# =====================================================================
# Explainable Risk Engine Heuristic Weights & Anti-Inflation Caps
# "Risk weights are heuristic and intended for explainable triage,
# not a calibrated probability of maliciousness."
# =====================================================================

RISK_WEIGHTS_DISCLAIMER = (
    "Risk weights are heuristic and intended for explainable triage, "
    "not a calibrated probability of maliciousness."
)

# Severity score thresholds (0 - 100 clamped)
SEVERITY_THRESHOLDS = {
    "HIGH_RISK": 70,
    "SUSPICIOUS": 40,
    "MODERATE": 20,
    "LOW": 0
}

# Category contribution caps to prevent one noisy artifact from saturating the entire score
CATEGORY_CAPS = {
    "FILE_STRUCTURE": 40.0,
    "ARCHIVE": 50.0,
    "PE": 60.0,
    "DOCUMENT": 60.0,
    "YARA": 50.0,
    "IOC": 40.0,
    "THREAT_INTEL": 50.0
}

# Heuristic weights for specific forensic signals
HEURISTIC_WEIGHTS = {
    # Threat Intelligence
    "ti_malicious": 40.0,
    "ti_suspicious": 20.0,
    "ti_corroboration_bonus": 10.0,
    
    # YARA
    "yara_high_confidence": 35.0,
    "yara_suspicious": 20.0,
    
    # PE & Correlated Capabilities
    "pe_process_injection": 30.0,
    "pe_rwx_section": 25.0,
    "pe_high_entropy": 15.0,
    "pe_suspicious_api": 5.0,
    "pe_api_cluster_cap": 25.0,  # Max total individual API points
    "pe_unsigned": 5.0,
    "pe_structural_anomaly": 10.0,
    
    # Documents
    "doc_pdf_launch": 35.0,
    "doc_pdf_javascript": 25.0,
    "doc_pdf_embedded_exe": 45.0,
    "doc_office_dde": 35.0,
    "doc_office_autorun": 25.0,
    "doc_office_vba": 15.0,
    "doc_external_relationship": 10.0,
    
    # Archive
    "archive_traversal": 40.0,
    "archive_bomb": 35.0,
    "archive_nested_executable": 20.0,
    "archive_script": 15.0,
    
    # IOCs
    "ioc_malicious_command": 25.0,
    "ioc_powershell_encoded": 25.0,
    "ioc_registry_persistence": 20.0,
    "ioc_suspicious_url": 15.0,
    "ioc_suspicious_ip": 10.0
}

