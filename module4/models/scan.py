"""
Scan record data model for Forenix Module 4.
Represents an individual static malware/file threat investigation.
"""

from dataclasses import dataclass, field, asdict
from typing import Optional, Dict, Any, List
import json
from datetime import datetime, timezone


@dataclass
class ScanRecord:
    scan_id: str
    user_id: int
    original_filename: str
    safe_filename: str
    file_size: int
    sha256: str
    sha1: str
    md5: str
    detected_mime_type: str = "application/octet-stream"
    detected_file_type: str = "Unknown Binary"
    extension: str = ""
    scan_status: str = "PENDING"
    started_at_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    completed_at_utc: Optional[str] = None
    risk_score: int = 0
    severity: str = "CLEAN"
    confidence: str = "PROVISIONAL"
    error_message: Optional[str] = None
    full_result_json: str = "{}"
    created_at_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    id: Optional[int] = None

    def get_result_data(self) -> Dict[str, Any]:
        """Parses full_result_json into Python dictionary."""
        try:
            return json.loads(self.full_result_json) if self.full_result_json else {}
        except Exception:
            return {}

    def set_result_data(self, data: Dict[str, Any]) -> None:
        """Serializes dictionary into full_result_json."""
        def _json_default(o):
            if hasattr(o, "to_dict") and callable(o.to_dict):
                return o.to_dict()
            if hasattr(o, "isoformat") and callable(o.isoformat):
                return o.isoformat()
            return str(o)
        self.full_result_json = json.dumps(data, ensure_ascii=False, default=_json_default)

    def to_dict(self) -> Dict[str, Any]:
        """Converts ScanRecord to dictionary for serialization or UI passing."""
        res = asdict(self)
        res["result_data"] = self.get_result_data()
        return res

    @classmethod
    def from_row(cls, row: Any) -> "ScanRecord":
        """Builds a ScanRecord from a sqlite3.Row or dict."""
        row_dict = dict(row)
        return cls(
            id=row_dict.get("id"),
            scan_id=row_dict.get("scan_id", ""),
            user_id=row_dict.get("user_id", 0),
            original_filename=row_dict.get("original_filename", ""),
            safe_filename=row_dict.get("safe_filename", ""),
            file_size=int(row_dict.get("file_size", 0)),
            detected_mime_type=row_dict.get("detected_mime_type", "application/octet-stream"),
            detected_file_type=row_dict.get("detected_file_type", "Unknown Binary"),
            extension=row_dict.get("extension", ""),
            sha256=row_dict.get("sha256", ""),
            sha1=row_dict.get("sha1", ""),
            md5=row_dict.get("md5", ""),
            scan_status=row_dict.get("scan_status", "PENDING"),
            started_at_utc=row_dict.get("started_at_utc", ""),
            completed_at_utc=row_dict.get("completed_at_utc"),
            risk_score=int(row_dict.get("risk_score", 0)),
            severity=row_dict.get("severity", "CLEAN"),
            confidence=row_dict.get("confidence", "PROVISIONAL"),
            error_message=row_dict.get("error_message"),
            full_result_json=row_dict.get("full_result_json", "{}"),
            created_at_utc=row_dict.get("created_at_utc", "")
        )
