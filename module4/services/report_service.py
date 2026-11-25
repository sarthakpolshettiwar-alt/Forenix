"""
Forensic PDF Report Generator for Forenix Module 4:
Malware Analysis & File Threat Intelligence.
Generates court-ready, audit-compliant forensic reports using ReportLab.
"""

import io
import html
import math
from typing import Dict, Any, List, Optional
from datetime import datetime, timezone

from reportlab.lib.pagesizes import letter
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    KeepTogether,
    HRFlowable
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.units import inch
from reportlab.pdfgen import canvas

from ..models.scan import ScanRecord
from ..config import RISK_WEIGHTS_DISCLAIMER


def esc(val: Any) -> str:
    """Safely escapes text for ReportLab XML/HTML Paragraph parsing."""
    if val is None:
        return ""
    return html.escape(str(val))


class NumberedCanvas(canvas.Canvas):
    """
    Two-pass canvas that accumulates total page count and prints running
    headers and dynamic 'Page X of Y' footers on every page.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_decorations(num_pages)
            super().showPage()
        super().save()

    def draw_page_decorations(self, page_count: int):
        self.saveState()
        self.setFont("Helvetica", 8)
        self.setFillColor(colors.HexColor("#6b7280"))

        # Running Header (pages > 1)
        if self._pageNumber > 1:
            self.drawString(
                40, letter[1] - 28,
                "FORENIX DFIR PLATFORM — MODULE 4: MALWARE ANALYSIS & FILE THREAT INTELLIGENCE"
            )
            self.setStrokeColor(colors.HexColor("#e5e7eb"))
            self.setLineWidth(0.5)
            self.line(40, letter[1] - 32, letter[0] - 40, letter[1] - 32)

        # Running Footer (all pages)
        footer_y = 25
        self.setStrokeColor(colors.HexColor("#e5e7eb"))
        self.setLineWidth(0.5)
        self.line(40, footer_y + 10, letter[0] - 40, footer_y + 10)

        self.drawString(40, footer_y, "CONFIDENTIAL FORENSIC REPORT — DFIR INVESTIGATION USE ONLY")
        now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        self.drawCentredString(letter[0] / 2.0, footer_y, f"Generated: {now_str}")
        self.drawRightString(letter[0] - 40, footer_y, f"Page {self._pageNumber} of {page_count}")

        self.restoreState()


class Module4ReportGenerator:
    """Constructs the forensic ReportLab PDF document for a Module 4 scan."""

    def __init__(self, scan: ScanRecord):
        self.scan = scan
        self.result = scan.get_result_data()
        self.styles = getSampleStyleSheet()
        self._init_custom_styles()

    def _init_custom_styles(self):
        # Color definitions
        self.c_primary = colors.HexColor("#1a7a4c")   # Forenix brand green
        self.c_danger = colors.HexColor("#dc2626")    # Red
        self.c_warning = colors.HexColor("#d97706")   # Amber
        self.c_slate = colors.HexColor("#374151")     # Gray-700
        self.c_light_bg = colors.HexColor("#f9fafb")  # Gray-50
        self.c_border = colors.HexColor("#e5e7eb")    # Gray-200

        self.title_style = ParagraphStyle(
            'DocTitle',
            parent=self.styles['Title'],
            fontName='Helvetica-Bold',
            fontSize=18,
            leading=22,
            textColor=self.c_primary,
            alignment=0,
            spaceAfter=4
        )

        self.subtitle_style = ParagraphStyle(
            'DocSubtitle',
            parent=self.styles['Normal'],
            fontName='Helvetica',
            fontSize=9,
            leading=12,
            textColor=colors.HexColor("#6b7280"),
            spaceAfter=12
        )

        self.h1_style = ParagraphStyle(
            'SectionH1',
            parent=self.styles['Heading1'],
            fontName='Helvetica-Bold',
            fontSize=12,
            leading=16,
            textColor=self.c_primary,
            spaceBefore=14,
            spaceAfter=6,
            keepWithNext=True
        )

        self.h2_style = ParagraphStyle(
            'SectionH2',
            parent=self.styles['Heading2'],
            fontName='Helvetica-Bold',
            fontSize=10,
            leading=13,
            textColor=self.c_slate,
            spaceBefore=8,
            spaceAfter=4,
            keepWithNext=True
        )

        self.body_style = ParagraphStyle(
            'BodyTextCustom',
            parent=self.styles['Normal'],
            fontName='Helvetica',
            fontSize=8,
            leading=11,
            textColor=colors.HexColor("#1f2937")
        )

        self.mono_style = ParagraphStyle(
            'MonoTextCustom',
            parent=self.styles['Normal'],
            fontName='Courier',
            fontSize=7.5,
            leading=10,
            textColor=colors.HexColor("#111827")
        )

        self.disclaimer_style = ParagraphStyle(
            'DisclaimerCustom',
            parent=self.styles['Normal'],
            fontName='Helvetica-Oblique',
            fontSize=7.5,
            leading=10,
            textColor=colors.HexColor("#6b7280"),
            spaceBefore=4
        )

    def generate(self, output_stream: io.BytesIO) -> None:
        """Assembles and builds the complete ReportLab PDF into output_stream."""
        doc = SimpleDocTemplate(
            output_stream,
            pagesize=letter,
            rightMargin=40,
            leftMargin=40,
            topMargin=42,
            bottomMargin=42
        )

        elements: List[Any] = []

        # 1. Document Title & Header Banner
        elements.append(Paragraph("FORENIX DIGITAL FORENSICS INVESTIGATION PLATFORM", self.title_style))
        elements.append(Paragraph("Module 4 — Malware Analysis & File Threat Intelligence Forensic Report", self.subtitle_style))
        elements.append(HRFlowable(width="100%", thickness=1.5, color=self.c_primary, spaceAfter=10))

        # 2. Case & File Identification
        elements.extend(self._build_file_identification_section())

        # 3. Risk Assessment & Triage
        elements.extend(self._build_risk_assessment_section())

        # 4. Executive Key Findings
        elements.extend(self._build_key_findings_section())

        # 5. File Structure & Shannon Entropy
        elements.extend(self._build_structure_entropy_section())

        # 6. Archive Analysis (Conditional)
        if self.result.get("archive", {}).get("is_archive"):
            elements.extend(self._build_archive_section())

        # 7. PE Analysis (Conditional)
        if self.result.get("pe", {}).get("is_pe"):
            elements.extend(self._build_pe_section())

        # 8. PDF Analysis (Conditional)
        if self.result.get("pdf", {}).get("is_pdf"):
            elements.extend(self._build_pdf_section())

        # 9. Office Analysis (Conditional)
        if self.result.get("office", {}).get("is_office"):
            elements.extend(self._build_office_section())

        # 10. YARA Detection Results
        elements.extend(self._build_yara_section())

        # 11. Indicators of Compromise (IOCs)
        elements.extend(self._build_ioc_section())

        # 12. Threat Intelligence Enrichment
        elements.extend(self._build_threat_intel_section())

        # 13. Audit Trail & Legal Disclaimers
        elements.extend(self._build_audit_disclaimer_section())

        # Build document with NumberedCanvas
        doc.build(elements, canvasmaker=NumberedCanvas)

    def _build_file_identification_section(self) -> List[Any]:
        elements: List[Any] = []
        elements.append(Paragraph("1. File Identification & Cryptographic Fingerprints", self.h1_style))

        hashes = self.result.get("file", {}).get("hashes", {})
        sha256 = hashes.get("sha256") or self.scan.sha256
        sha1 = hashes.get("sha1") or self.scan.sha1
        md5 = hashes.get("md5") or self.scan.md5

        size_kb = f"{(self.scan.file_size / 1024.0):.2f} KB ({self.scan.file_size:,} bytes)"

        data = [
            [
                Paragraph("<b>Sample Filename:</b>", self.body_style),
                Paragraph(esc(self.scan.original_filename), self.body_style),
                Paragraph("<b>Scan ID:</b>", self.body_style),
                Paragraph(esc(self.scan.scan_id), self.mono_style)
            ],
            [
                Paragraph("<b>File Size:</b>", self.body_style),
                Paragraph(esc(size_kb), self.body_style),
                Paragraph("<b>Investigation Date:</b>", self.body_style),
                Paragraph(esc(self.scan.started_at_utc.replace("T", " ")[:19] + " UTC"), self.body_style)
            ],
            [
                Paragraph("<b>Detected Format:</b>", self.body_style),
                Paragraph(esc(self.scan.detected_file_type), self.body_style),
                Paragraph("<b>MIME Type:</b>", self.body_style),
                Paragraph(esc(self.scan.detected_mime_type), self.mono_style)
            ],
            [
                Paragraph("<b>SHA-256:</b>", self.body_style),
                Paragraph(esc(sha256), self.mono_style),
                "", ""
            ],
            [
                Paragraph("<b>SHA-1:</b>", self.body_style),
                Paragraph(esc(sha1), self.mono_style),
                Paragraph("<b>MD5:</b>", self.body_style),
                Paragraph(esc(md5), self.mono_style)
            ]
        ]

        t = Table(data, colWidths=[1.1 * inch, 2.7 * inch, 1.2 * inch, 2.2 * inch])
        t.setStyle(TableStyle([
            ('SPAN', (1, 3), (3, 3)),
            ('BACKGROUND', (0, 0), (-1, -1), self.c_light_bg),
            ('BOX', (0, 0), (-1, -1), 0.5, self.c_border),
            ('INNERGRID', (0, 0), (-1, -1), 0.5, self.c_border),
            ('TOPPADDING', (0, 0), (-1, -1), 4),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
            ('LEFTPADDING', (0, 0), (-1, -1), 6),
            ('RIGHTPADDING', (0, 0), (-1, -1), 6),
        ]))
        elements.append(t)
        elements.append(Spacer(1, 8))
        return elements

    def _build_risk_assessment_section(self) -> List[Any]:
        elements: List[Any] = []
        elements.append(Paragraph("2. Forensic Risk Assessment & Triage", self.h1_style))

        risk = self.result.get("risk_assessment", {})
        score = risk.get("score", self.scan.risk_score)
        severity = risk.get("severity", self.scan.severity)
        confidence = risk.get("confidence", self.scan.confidence)

        sev_color = self.c_primary
        if severity == "HIGH_RISK":
            sev_color = self.c_danger
        elif severity == "SUSPICIOUS":
            sev_color = self.c_warning
        elif severity == "MODERATE":
            sev_color = colors.HexColor("#b45309")

        # Metric summary banner
        data = [[
            Paragraph("<b>Heuristic Risk Score:</b>", self.body_style),
            Paragraph(f"<font color='{sev_color.hexval()}'><b>{score} / 100</b></font>", self.h1_style),
            Paragraph("<b>Severity Rating:</b>", self.body_style),
            Paragraph(f"<font color='{sev_color.hexval()}'><b>{esc(severity)}</b></font>", self.body_style),
            Paragraph("<b>Confidence Level:</b>", self.body_style),
            Paragraph(f"<b>{esc(confidence)}</b>", self.body_style)
        ]]
        t = Table(data, colWidths=[1.4 * inch, 1.1 * inch, 1.2 * inch, 1.2 * inch, 1.2 * inch, 1.1 * inch])
        t.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, -1), self.c_light_bg),
            ('BOX', (0, 0), (-1, -1), 1, sev_color),
            ('INNERGRID', (0, 0), (-1, -1), 0.5, self.c_border),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ('TOPPADDING', (0, 0), (-1, -1), 5),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
            ('LEFTPADDING', (0, 0), (-1, -1), 6),
            ('RIGHTPADDING', (0, 0), (-1, -1), 6),
        ]))
        elements.append(t)
        elements.append(Spacer(1, 6))

        # Primary Reasons
        reasons = risk.get("primary_reasons", [])
        if reasons:
            elements.append(Paragraph("<b>Primary Contributing Reasons:</b>", self.h2_style))
            for r in reasons[:5]:
                elements.append(Paragraph(f"&bull; {esc(r)}", self.body_style))
            elements.append(Spacer(1, 6))

        # Contributing breakdown table
        breakdown = risk.get("breakdown", [])
        if breakdown:
            b_data = [[
                Paragraph("<b>Category</b>", self.body_style),
                Paragraph("<b>Finding Title</b>", self.body_style),
                Paragraph("<b>Points</b>", self.body_style),
                Paragraph("<b>Context / Explanation</b>", self.body_style)
            ]]
            for item in breakdown:
                b_data.append([
                    Paragraph(esc(item.get("category", "")), self.body_style),
                    Paragraph(esc(item.get("title", "")), self.body_style),
                    Paragraph(f"+{item.get('points', 0):.0f}", self.body_style),
                    Paragraph(esc(item.get("reason", "")), self.body_style)
                ])

            bt = Table(b_data, colWidths=[1.3 * inch, 2.0 * inch, 0.7 * inch, 3.2 * inch])
            bt.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#e5e7eb")),
                ('BOX', (0, 0), (-1, -1), 0.5, self.c_border),
                ('INNERGRID', (0, 0), (-1, -1), 0.5, self.c_border),
                ('TOPPADDING', (0, 0), (-1, -1), 3),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
                ('LEFTPADDING', (0, 0), (-1, -1), 4),
                ('RIGHTPADDING', (0, 0), (-1, -1), 4),
            ]))
            elements.append(bt)
            elements.append(Spacer(1, 6))

        # Why this score (Root-Cause Tier & Location)
        why_this_score = risk.get("why_this_score", [])
        if why_this_score:
            elements.append(Paragraph("<b>Why This Score (Contributing Root Causes):</b>", self.h2_style))
            w_data = [[
                Paragraph("<b>Tier</b>", self.body_style),
                Paragraph("<b>Root Cause / Check</b>", self.body_style),
                Paragraph("<b>Points</b>", self.body_style),
                Paragraph("<b>Evidence Location & Corroboration</b>", self.body_style)
            ]]
            for w in why_this_score:
                corr_txt = " [Corroborated]" if w.get("is_corroborated") else " [Uncorroborated]"
                w_data.append([
                    Paragraph(f"<b>{esc(w.get('tier', ''))}</b>", self.body_style),
                    Paragraph(esc(w.get("title", "")), self.body_style),
                    Paragraph(f"+{w.get('points', 0):.0f}", self.body_style),
                    Paragraph(f"{esc(str(w.get('evidence_location', '')))}{corr_txt}", self.body_style)
                ])
            wt = Table(w_data, colWidths=[1.0 * inch, 2.5 * inch, 0.7 * inch, 3.0 * inch])
            wt.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#e0e7ff")),
                ('BOX', (0, 0), (-1, -1), 0.5, self.c_border),
                ('INNERGRID', (0, 0), (-1, -1), 0.5, self.c_border),
                ('TOPPADDING', (0, 0), (-1, -1), 3),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
                ('LEFTPADDING', (0, 0), (-1, -1), 4),
                ('RIGHTPADDING', (0, 0), (-1, -1), 4),
            ]))
            elements.append(wt)
            elements.append(Spacer(1, 6))

        # Why not higher (Ignored / Informational Signals)
        why_not_higher = risk.get("why_not_higher", [])
        if why_not_higher:
            elements.append(Paragraph("<b>Why Not Higher (Ignored & Unscored Signals):</b>", self.h2_style))
            for item in why_not_higher[:6]:
                elements.append(Paragraph(f"&bull; <b>{esc(item.get('signal', ''))}:</b> {esc(item.get('reason', ''))}", self.disclaimer_style))
            elements.append(Spacer(1, 4))

        elements.append(Paragraph(f"<i>* {RISK_WEIGHTS_DISCLAIMER}</i>", self.disclaimer_style))
        elements.append(Spacer(1, 8))
        return elements

    def _build_key_findings_section(self) -> List[Any]:
        elements: List[Any] = []
        elements.append(Paragraph("3. Executive Forensic Findings Summary", self.h1_style))

        findings = self.result.get("findings", [])
        notable = [f for f in findings if (f.get("status") in {"HIGH_RISK", "SUSPICIOUS"} or f.get("points", 0) > 0) and f.get("category") != "Entropy Analysis"]

        if not notable:
            elements.append(Paragraph("No critical high-risk or suspicious flags triggered during static inspection.", self.body_style))
            elements.append(Spacer(1, 6))
            return elements

        f_data = [[
            Paragraph("<b>Severity</b>", self.body_style),
            Paragraph("<b>Finding Title</b>", self.body_style),
            Paragraph("<b>Scope / Analyzer</b>", self.body_style),
            Paragraph("<b>Forensic Explanation</b>", self.body_style)
        ]]

        for f in notable[:12]:
            status = f.get("status", "INFO")
            s_col = self.c_primary
            if status == "HIGH_RISK":
                s_col = self.c_danger
            elif status == "SUSPICIOUS":
                s_col = self.c_warning

            f_data.append([
                Paragraph(f"<font color='{s_col.hexval()}'><b>{esc(status)}</b></font>", self.body_style),
                Paragraph(esc(f.get("title", "")), self.body_style),
                Paragraph(esc(f"{f.get('category', '')} &bull; {f.get('check_name', '')}"), self.body_style),
                Paragraph(esc(f.get("explanation", "")), self.body_style)
            ])

        ft = Table(f_data, colWidths=[1.1 * inch, 2.0 * inch, 1.8 * inch, 2.3 * inch])
        ft.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#e5e7eb")),
            ('BOX', (0, 0), (-1, -1), 0.5, self.c_border),
            ('INNERGRID', (0, 0), (-1, -1), 0.5, self.c_border),
            ('TOPPADDING', (0, 0), (-1, -1), 3),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
            ('LEFTPADDING', (0, 0), (-1, -1), 4),
            ('RIGHTPADDING', (0, 0), (-1, -1), 4),
        ]))
        elements.append(ft)
        elements.append(Spacer(1, 8))
        return elements

    def _build_structure_entropy_section(self) -> List[Any]:
        elements: List[Any] = []
        elements.append(Paragraph("4. File Structure & Shannon Entropy Analysis", self.h1_style))

        ft = self.result.get("file_type", {})
        ent = self.result.get("entropy", {})

        entropy_val = ent.get("entropy", 0.0)
        entropy_interp = ent.get("interpretation", "Expected variance.")

        mismatch_str = "DETECTED MISMATCH" if ft.get("is_mismatch") else "Verified Consistent"

        data = [
            [
                Paragraph("<b>Declared Extension:</b>", self.body_style),
                Paragraph(esc(ft.get("declared_extension", "None")), self.body_style),
                Paragraph("<b>Detected Structure:</b>", self.body_style),
                Paragraph(esc(ft.get("detected_format", self.scan.detected_file_type)), self.body_style)
            ],
            [
                Paragraph("<b>Signature Match:</b>", self.body_style),
                Paragraph(esc(mismatch_str), self.body_style),
                Paragraph("<b>Archive Container:</b>", self.body_style),
                Paragraph(esc("Yes" if ft.get("is_archive") else "No"), self.body_style)
            ],
            [
                Paragraph("<b>Shannon Entropy:</b>", self.body_style),
                Paragraph(f"<b>{entropy_val:.3f} bits/byte</b> (Unscored Informational Metric)", self.body_style),
                Paragraph("<b>Interpretation:</b>", self.body_style),
                Paragraph(esc(entropy_interp), self.body_style)
            ]
        ]

        t = Table(data, colWidths=[1.3 * inch, 2.3 * inch, 1.3 * inch, 2.3 * inch])
        t.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, -1), self.c_light_bg),
            ('BOX', (0, 0), (-1, -1), 0.5, self.c_border),
            ('INNERGRID', (0, 0), (-1, -1), 0.5, self.c_border),
            ('TOPPADDING', (0, 0), (-1, -1), 3),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
            ('LEFTPADDING', (0, 0), (-1, -1), 5),
            ('RIGHTPADDING', (0, 0), (-1, -1), 5),
        ]))
        elements.append(t)
        elements.append(Spacer(1, 8))
        return elements

    def _build_archive_section(self) -> List[Any]:
        elements: List[Any] = []
        arch = self.result.get("archive", {})
        elements.append(Paragraph("5. Archive Container Inspection & File Tree", self.h1_style))

        data = [[
            Paragraph("<b>Total Members:</b>", self.body_style),
            Paragraph(str(arch.get("entry_count", 0)), self.body_style),
            Paragraph("<b>Nested Archives:</b>", self.body_style),
            Paragraph(str(arch.get("nested_archive_count", 0)), self.body_style),
            Paragraph("<b>Executables:</b>", self.body_style),
            Paragraph(str(arch.get("executable_count", 0)), self.body_style),
            Paragraph("<b>Scripts:</b>", self.body_style),
            Paragraph(str(arch.get("script_count", 0)), self.body_style)
        ]]
        t = Table(data, colWidths=[1.1 * inch, 0.7 * inch, 1.2 * inch, 0.7 * inch, 1.1 * inch, 0.7 * inch, 0.9 * inch, 0.8 * inch])
        t.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, -1), self.c_light_bg),
            ('BOX', (0, 0), (-1, -1), 0.5, self.c_border),
            ('INNERGRID', (0, 0), (-1, -1), 0.5, self.c_border),
            ('TOPPADDING', (0, 0), (-1, -1), 3),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
            ('LEFTPADDING', (0, 0), (-1, -1), 4),
            ('RIGHTPADDING', (0, 0), (-1, -1), 4),
        ]))
        elements.append(t)
        elements.append(Spacer(1, 4))

        # Member list (top 15)
        file_tree = arch.get("file_tree", [])
        if file_tree:
            tree_data = [[
                Paragraph("<b>Archive Path</b>", self.body_style),
                Paragraph("<b>Type</b>", self.body_style),
                Paragraph("<b>Size</b>", self.body_style),
                Paragraph("<b>Depth</b>", self.body_style),
                Paragraph("<b>CRC32</b>", self.body_style)
            ]]
            for node in file_tree[:15]:
                t_label = "Directory" if node.get("is_dir") else (node.get("extension") or "binary")
                if node.get("is_executable"):
                    t_label = "EXECUTABLE"
                elif node.get("is_script"):
                    t_label = "SCRIPT"

                tree_data.append([
                    Paragraph(esc(node.get("path", "")), self.mono_style),
                    Paragraph(esc(t_label), self.body_style),
                    Paragraph(f"{node.get('uncompressed_size', 0):,} B", self.mono_style),
                    Paragraph(f"L{node.get('depth', 0)}", self.body_style),
                    Paragraph(esc(node.get("crc", "")), self.mono_style)
                ])

            tt = Table(tree_data, colWidths=[3.2 * inch, 1.2 * inch, 1.1 * inch, 0.7 * inch, 1.0 * inch])
            tt.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#e5e7eb")),
                ('BOX', (0, 0), (-1, -1), 0.5, self.c_border),
                ('INNERGRID', (0, 0), (-1, -1), 0.5, self.c_border),
                ('TOPPADDING', (0, 0), (-1, -1), 2),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 2),
                ('LEFTPADDING', (0, 0), (-1, -1), 4),
                ('RIGHTPADDING', (0, 0), (-1, -1), 4),
            ]))
            elements.append(tt)

        elements.append(Spacer(1, 8))
        return elements

    def _build_pe_section(self) -> List[Any]:
        elements: List[Any] = []
        pe = self.result.get("pe", {})
        elements.append(Paragraph("6. Portable Executable (PE) Static Telemetry", self.h1_style))

        signed_str = "Authenticode Signed" if pe.get("is_signed") else "Unsigned Binary"
        data = [
            [
                Paragraph("<b>Architecture:</b>", self.body_style),
                Paragraph(esc(pe.get("architecture", "Unknown")), self.body_style),
                Paragraph("<b>Format:</b>", self.body_style),
                Paragraph(esc(pe.get("format", "Unknown")), self.body_style)
            ],
            [
                Paragraph("<b>Entry Point:</b>", self.body_style),
                Paragraph(esc(pe.get("entry_point_hex", "0x0")), self.mono_style),
                Paragraph("<b>Signature:</b>", self.body_style),
                Paragraph(esc(signed_str), self.body_style)
            ],
            [
                Paragraph("<b>Sections:</b>", self.body_style),
                Paragraph(str(pe.get("sections_count", 0)), self.body_style),
                Paragraph("<b>Suspicious APIs:</b>", self.body_style),
                Paragraph(str(len(pe.get("suspicious_apis", []))), self.body_style)
            ]
        ]
        t = Table(data, colWidths=[1.3 * inch, 2.3 * inch, 1.3 * inch, 2.3 * inch])
        t.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, -1), self.c_light_bg),
            ('BOX', (0, 0), (-1, -1), 0.5, self.c_border),
            ('INNERGRID', (0, 0), (-1, -1), 0.5, self.c_border),
            ('TOPPADDING', (0, 0), (-1, -1), 3),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
            ('LEFTPADDING', (0, 0), (-1, -1), 5),
            ('RIGHTPADDING', (0, 0), (-1, -1), 5),
        ]))
        elements.append(t)

        # Suspicious APIs
        apis = pe.get("suspicious_apis", [])
        if apis:
            elements.append(Spacer(1, 4))
            elements.append(Paragraph("<b>Observed Suspicious API Calls:</b>", self.h2_style))
            api_data = [[
                Paragraph("<b>API Name</b>", self.body_style),
                Paragraph("<b>DLL Source</b>", self.body_style),
                Paragraph("<b>Category</b>", self.body_style),
                Paragraph("<b>Functional Explanation</b>", self.body_style)
            ]]
            for api in apis[:10]:
                api_data.append([
                    Paragraph(esc(api.get("api", "")), self.mono_style),
                    Paragraph(esc(api.get("dll", "")), self.body_style),
                    Paragraph(esc(api.get("category", "")), self.body_style),
                    Paragraph(esc(api.get("description", "")), self.body_style)
                ])
            at = Table(api_data, colWidths=[1.6 * inch, 1.2 * inch, 1.4 * inch, 3.0 * inch])
            at.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#e5e7eb")),
                ('BOX', (0, 0), (-1, -1), 0.5, self.c_border),
                ('INNERGRID', (0, 0), (-1, -1), 0.5, self.c_border),
                ('TOPPADDING', (0, 0), (-1, -1), 2),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 2),
                ('LEFTPADDING', (0, 0), (-1, -1), 4),
                ('RIGHTPADDING', (0, 0), (-1, -1), 4),
            ]))
            elements.append(at)

        elements.append(Spacer(1, 8))
        return elements

    def _build_pdf_section(self) -> List[Any]:
        elements: List[Any] = []
        pdf = self.result.get("pdf", {})
        elements.append(Paragraph("7. PDF Document Forensics", self.h1_style))

        data = [
            [
                Paragraph("<b>PDF Version:</b>", self.body_style),
                Paragraph(esc(pdf.get("pdf_version", "1.4")), self.body_style),
                Paragraph("<b>Page Count:</b>", self.body_style),
                Paragraph(str(pdf.get("page_count", 1)), self.body_style)
            ],
            [
                Paragraph("<b>JavaScript Execution:</b>", self.body_style),
                Paragraph("DETECTED" if (pdf.get("javascript_detected") or pdf.get("has_javascript")) else "None", self.body_style),
                Paragraph("<b>Launch Actions:</b>", self.body_style),
                Paragraph("DETECTED" if (pdf.get("launch_actions_detected") or pdf.get("launch_action_detected") or pdf.get("has_launch_action")) else "None", self.body_style)
            ],
            [
                Paragraph("<b>Embedded Files:</b>", self.body_style),
                Paragraph(str(len(pdf.get("embedded_files", []))), self.body_style),
                Paragraph("<b>Extracted URIs:</b>", self.body_style),
                Paragraph(str(len(pdf.get("urls", []))), self.body_style)
            ]
        ]
        t = Table(data, colWidths=[1.4 * inch, 2.2 * inch, 1.4 * inch, 2.2 * inch])
        t.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, -1), self.c_light_bg),
            ('BOX', (0, 0), (-1, -1), 0.5, self.c_border),
            ('INNERGRID', (0, 0), (-1, -1), 0.5, self.c_border),
            ('TOPPADDING', (0, 0), (-1, -1), 3),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
            ('LEFTPADDING', (0, 0), (-1, -1), 5),
            ('RIGHTPADDING', (0, 0), (-1, -1), 5),
        ]))
        elements.append(t)
        elements.append(Spacer(1, 8))
        return elements

    def _build_office_section(self) -> List[Any]:
        elements: List[Any] = []
        office = self.result.get("office", {})
        elements.append(Paragraph("8. Microsoft Office Document Forensics", self.h1_style))

        data = [
            [
                Paragraph("<b>Document Format:</b>", self.body_style),
                Paragraph(esc(office.get("format", "OOXML")), self.body_style),
                Paragraph("<b>VBA Macros:</b>", self.body_style),
                Paragraph("DETECTED" if office.get("vba_detected") else "None", self.body_style)
            ],
            [
                Paragraph("<b>Auto-run Triggers:</b>", self.body_style),
                Paragraph(", ".join(office.get("auto_run_indicators", [])) or "None", self.body_style),
                Paragraph("<b>OLE / Embedded Objects:</b>", self.body_style),
                Paragraph(str(office.get("embedded_objects_count", 0)), self.body_style)
            ],
            [
                Paragraph("<b>External Relationships:</b>", self.body_style),
                Paragraph(str(office.get("external_relationships_count", 0)), self.body_style),
                Paragraph("<b>Hyperlinks:</b>", self.body_style),
                Paragraph(str(office.get("hyperlinks_count", 0)), self.body_style)
            ]
        ]
        t = Table(data, colWidths=[1.4 * inch, 2.2 * inch, 1.4 * inch, 2.2 * inch])
        t.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, -1), self.c_light_bg),
            ('BOX', (0, 0), (-1, -1), 0.5, self.c_border),
            ('INNERGRID', (0, 0), (-1, -1), 0.5, self.c_border),
            ('TOPPADDING', (0, 0), (-1, -1), 3),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
            ('LEFTPADDING', (0, 0), (-1, -1), 5),
            ('RIGHTPADDING', (0, 0), (-1, -1), 5),
        ]))
        elements.append(t)
        elements.append(Spacer(1, 8))
        return elements

    def _build_yara_section(self) -> List[Any]:
        elements: List[Any] = []
        yara = self.result.get("yara", {})
        elements.append(Paragraph("9. YARA Static Pattern Detection", self.h1_style))

        loaded = yara.get("rules_loaded", 0)
        matched = yara.get("rules_matched", 0)
        matches = yara.get("matches", [])

        elements.append(Paragraph(f"Active Compiled Rules: <b>{loaded}</b> &bull; Rules Matched: <b>{matched}</b>", self.body_style))
        elements.append(Spacer(1, 4))

        if not matches:
            elements.append(Paragraph("No configured YARA pattern matched the analyzed content.", self.body_style))
        else:
            y_data = [[
                Paragraph("<b>Rule ID</b>", self.body_style),
                Paragraph("<b>Category</b>", self.body_style),
                Paragraph("<b>Severity</b>", self.body_style),
                Paragraph("<b>Rule Description & Evidence</b>", self.body_style)
            ]]
            for m in matches:
                y_data.append([
                    Paragraph(esc(m.get("rule_id", "")), self.mono_style),
                    Paragraph(esc(m.get("category", "")), self.body_style),
                    Paragraph(esc(m.get("severity", "")), self.body_style),
                    Paragraph(esc(m.get("description", "")), self.body_style)
                ])
            yt = Table(y_data, colWidths=[2.2 * inch, 1.2 * inch, 1.0 * inch, 2.8 * inch])
            yt.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#e5e7eb")),
                ('BOX', (0, 0), (-1, -1), 0.5, self.c_border),
                ('INNERGRID', (0, 0), (-1, -1), 0.5, self.c_border),
                ('TOPPADDING', (0, 0), (-1, -1), 2),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 2),
                ('LEFTPADDING', (0, 0), (-1, -1), 4),
                ('RIGHTPADDING', (0, 0), (-1, -1), 4),
            ]))
            elements.append(yt)

        elements.append(Spacer(1, 8))
        return elements

    def _build_ioc_section(self) -> List[Any]:
        elements: List[Any] = []
        iocs_data = self.result.get("iocs", {})
        total_iocs = iocs_data.get("total_iocs", 0)
        indicators = iocs_data.get("indicators", [])

        elements.append(Paragraph(f"10. Indicators of Compromise (Total Extracted: {total_iocs})", self.h1_style))

        if not indicators:
            elements.append(Paragraph("No indicators of compromise were identified across analyzed file components.", self.body_style))
            elements.append(Spacer(1, 8))
            return elements

        ioc_table_data = [[
            Paragraph("<b>Type</b>", self.body_style),
            Paragraph("<b>Canonical Indicator Value</b>", self.body_style),
            Paragraph("<b>Occurrences</b>", self.body_style),
            Paragraph("<b>Originating Provenance / Layers</b>", self.body_style)
        ]]

        for ind in indicators[:25]:
            srcs = ", ".join(ind.get("sources", []))
            ioc_table_data.append([
                Paragraph(esc(ind.get("type", "")), self.body_style),
                Paragraph(esc(ind.get("value", "")), self.mono_style),
                Paragraph(str(ind.get("occurrences", 1)), self.body_style),
                Paragraph(esc(srcs), self.body_style)
            ])

        it = Table(ioc_table_data, colWidths=[1.1 * inch, 3.2 * inch, 0.8 * inch, 2.1 * inch])
        it.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#e5e7eb")),
            ('BOX', (0, 0), (-1, -1), 0.5, self.c_border),
            ('INNERGRID', (0, 0), (-1, -1), 0.5, self.c_border),
            ('TOPPADDING', (0, 0), (-1, -1), 2),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 2),
            ('LEFTPADDING', (0, 0), (-1, -1), 4),
            ('RIGHTPADDING', (0, 0), (-1, -1), 4),
        ]))
        elements.append(it)
        if len(indicators) > 25:
            elements.append(Paragraph(f"<i>Displaying top 25 of {total_iocs} total indicators. Complete indicators available in JSON export.</i>", self.disclaimer_style))

        elements.append(Spacer(1, 8))
        return elements

    def _build_threat_intel_section(self) -> List[Any]:
        elements: List[Any] = []
        ti = self.result.get("threat_intelligence", {})
        status = ti.get("status", "NOT_CONFIGURED")
        verdict = ti.get("verdict", "NOT_CONFIGURED")

        elements.append(Paragraph("11. External Threat Intelligence Enrichment", self.h1_style))

        if status in ("NOT_CONFIGURED", "NOT AVAILABLE", "UNAVAILABLE"):
            elements.append(Paragraph(
                f"Consensus Verdict: <b>NOT AVAILABLE</b> &bull; Status: <b>{esc(status)}</b> &bull; Summary: {esc(ti.get('summary', 'Threat intelligence enrichment was NOT AVAILABLE. Local static forensic analysis remains authoritative.'))}",
                self.body_style
            ))
            elements.append(Spacer(1, 8))
            return elements

        elements.append(Paragraph(
            f"Consensus Verdict: <b>{esc(verdict)}</b> &bull; Status: <b>{esc(status)}</b> &bull; Summary: {esc(ti.get('summary', ''))}",
            self.body_style
        ))
        elements.append(Spacer(1, 4))

        results = ti.get("results", [])
        if results:
            ti_data = [[
                Paragraph("<b>Provider</b>", self.body_style),
                Paragraph("<b>Target IOC</b>", self.body_style),
                Paragraph("<b>Verdict</b>", self.body_style),
                Paragraph("<b>Detections Telemetry</b>", self.body_style),
                Paragraph("<b>State</b>", self.body_style)
            ]]
            for r in results[:10]:
                c_tag = "Cached" if r.get("cached") else "Live"
                ti_data.append([
                    Paragraph(esc(r.get("provider", "")), self.body_style),
                    Paragraph(esc(r.get("ioc", "")), self.mono_style),
                    Paragraph(esc(r.get("verdict", "")), self.body_style),
                    Paragraph(esc(r.get("detections", "")), self.body_style),
                    Paragraph(c_tag, self.body_style)
                ])
            tit = Table(ti_data, colWidths=[1.2 * inch, 2.2 * inch, 1.0 * inch, 2.0 * inch, 0.8 * inch])
            tit.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#e5e7eb")),
                ('BOX', (0, 0), (-1, -1), 0.5, self.c_border),
                ('INNERGRID', (0, 0), (-1, -1), 0.5, self.c_border),
                ('TOPPADDING', (0, 0), (-1, -1), 2),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 2),
                ('LEFTPADDING', (0, 0), (-1, -1), 4),
                ('RIGHTPADDING', (0, 0), (-1, -1), 4),
            ]))
            elements.append(tit)

        elements.append(Spacer(1, 8))
        return elements

    def _build_audit_disclaimer_section(self) -> List[Any]:
        elements: List[Any] = []
        elements.append(Paragraph("12. Limitations & Forensic Methodology", self.h1_style))

        legal_notice = (
            "This report presents digital evidence collected exclusively through non-destructive, isolated static file inspection "
            "and optional threat-intelligence reputation enrichment. The calculated heuristic risk score is an explainable triage "
            "ranking and does NOT represent an empirically calibrated probability of malicious execution. Static indicators, "
            "embedded scripts, and capability primitives do not establish runtime detonation behavior in the absence of dynamic execution. "
            "Extracted indicators must be corroborated with host-based event logs and network telemetry."
        )
        elements.append(Paragraph(esc(legal_notice), self.disclaimer_style))
        elements.append(Spacer(1, 6))

        # Scoring audit trail summary
        trail = self.result.get("risk_assessment", {}).get("scoring_trail", [])
        if trail:
            elements.append(Paragraph(f"Audit Trail Record Count: <b>{len(trail)}</b> telemetry events logged in forensic dossier.", self.disclaimer_style))

        return elements


def generate_forensic_pdf(scan: ScanRecord) -> bytes:
    """Convenience entry point returning PDF report bytes for a ScanRecord."""
    buf = io.BytesIO()
    generator = Module4ReportGenerator(scan)
    generator.generate(buf)
    pdf_bytes = buf.getvalue()
    buf.close()
    return pdf_bytes


def _sanitize_for_export(obj: Any) -> Any:
    """Recursively redacts secrets and internal absolute paths from exported JSON."""
    if isinstance(obj, dict):
        cleaned = {}
        for k, v in obj.items():
            k_lower = k.lower()
            if any(s in k_lower for s in ("api_key", "secret", "password", "token", "auth")):
                cleaned[k] = "[REDACTED_API_SECRET]"
            else:
                cleaned[k] = _sanitize_for_export(v)
        return cleaned
    elif isinstance(obj, list):
        return [_sanitize_for_export(item) for item in obj]
    elif isinstance(obj, str):
        # Redact local filesystem paths
        if (":\\" in obj or obj.startswith("/home/") or obj.startswith("/tmp/") or "forenix_module4_staging" in obj):
            import os
            return os.path.basename(obj)
        return obj
    return obj


def generate_forensic_json(scan: ScanRecord) -> Dict[str, Any]:
    """
    Constructs a deterministically-ordered, sanitized forensic JSON dossier
    for court and incident response evidence records.
    """
    res = scan.get_result_data()
    now_utc = datetime.now(timezone.utc).isoformat()

    doc = {
        "metadata": {
            "scan_id": scan.scan_id,
            "generated_at_utc": now_utc,
            "platform": "Forenix DFIR Platform",
            "module": "Module 4: Malware Analysis & File Threat Intelligence",
            "format_version": "1.0",
            "disclaimer": RISK_WEIGHTS_DISCLAIMER
        },
        "scan": {
            "scan_id": scan.scan_id,
            "status": scan.scan_status,
            "started_at_utc": scan.started_at_utc,
            "completed_at_utc": scan.completed_at_utc,
            "risk_score": scan.risk_score,
            "severity": scan.severity,
            "confidence": scan.confidence,
            "error_message": scan.error_message
        },
        "file": {
            "filename": scan.original_filename,
            "original_filename": scan.original_filename,
            "safe_filename": scan.safe_filename,
            "size_bytes": scan.file_size,
            "file_size": scan.file_size,
            "detected_mime_type": scan.detected_mime_type,
            "detected_file_type": scan.detected_file_type,
            "extension": scan.extension
        },
        "fingerprint": {
            "sha256": scan.sha256,
            "sha1": scan.sha1,
            "md5": scan.md5
        },
        "archive": res.get("archive", {}),
        "entropy": res.get("entropy", {}),
        "pe": res.get("pe", {}),
        "pdf": res.get("pdf", {}),
        "office": res.get("office", {}),
        "yara": res.get("yara", {}),
        "iocs": res.get("iocs", {}),
        "threat_intelligence": res.get("threat_intelligence", {}),
        "risk": res.get("risk_assessment", {}),
        "findings": res.get("findings", [])
    }

    # Include any custom/enrichment fields from res (e.g. extra attributes or metadata)
    for k, v in res.items():
        if k not in doc and k not in ("file", "scan"):
            doc[k] = v

    return _sanitize_for_export(doc)


def generate_forensic_json_str(scan: ScanRecord) -> str:
    """Returns serialized indented JSON string of the sanitized forensic dossier."""
    import json
    data = generate_forensic_json(scan)
    return json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False)
