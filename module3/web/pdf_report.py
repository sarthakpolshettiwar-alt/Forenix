"""
module3/web/pdf_report.py

Forensic PDF Dossier Generator for Module 3 (Deepfake & Synthetic Media Detection).
Produces court-admissible, auditor-friendly forensic reports using ReportLab.
Adheres strictly to the Forenix visual language and negative result declarations.
"""

import os
import io
import json
import html
from typing import Dict, Any, Optional, Union

from reportlab.lib.pagesizes import letter
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    PageBreak,
    Image as RLImage,
    KeepTogether,
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.units import inch


def esc(val: Any) -> str:
    """Safely escapes text for ReportLab XML/HTML Paragraph parsing."""
    if val is None:
        return ""
    return html.escape(str(val))


def generate_deepfake_pdf_report(
    record: Dict[str, Any],
    output_target: Union[str, io.BytesIO],
    case_name: str = "Deepfake & Synthetic Media Forensic Dossier"
) -> None:
    """
    Generates a formal forensic PDF report for a deepfake analysis record.
    output_target can be a file path string or an in-memory io.BytesIO stream.
    """
    doc = SimpleDocTemplate(
        output_target,
        pagesize=letter,
        rightMargin=36,
        leftMargin=36,
        topMargin=36,
        bottomMargin=30
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Title'],
        fontName='Helvetica-Bold',
        fontSize=18,
        leading=22,
        textColor=colors.HexColor('#1a7a4c'),
        alignment=0,
    )
    h1_style = ParagraphStyle(
        'Heading1_Custom',
        parent=styles['Heading1'],
        fontName='Helvetica-Bold',
        fontSize=12,
        leading=16,
        textColor=colors.HexColor('#0f172a'),
        spaceAfter=6,
    )
    h2_style = ParagraphStyle(
        'Heading2_Custom',
        parent=styles['Heading2'],
        fontName='Helvetica-Bold',
        fontSize=10,
        leading=14,
        textColor=colors.HexColor('#334155'),
        spaceAfter=4,
    )
    body_style = ParagraphStyle(
        'Body_Custom',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=8.5,
        leading=11.5,
        textColor=colors.HexColor('#1e293b'),
    )
    body_bold = ParagraphStyle(
        'Body_Bold',
        parent=body_style,
        fontName='Helvetica-Bold',
    )
    caption_style = ParagraphStyle(
        'Caption_Custom',
        parent=body_style,
        fontName='Helvetica-Oblique',
        fontSize=7.5,
        leading=10,
        textColor=colors.HexColor('#64748b'),
        alignment=1,
    )

    elements = []

    # 1. Header & Title
    elements.append(Paragraph(f"<b>Forenix</b> &mdash; {esc(case_name)}", title_style))
    elements.append(Paragraph("Automated Forensic Assessment of Synthetic Facial Media", h2_style))
    elements.append(Spacer(1, 0.12 * inch))

    # 2. Scope Declaration Banner (Prominent, High Priority)
    scope_banner_data = [
        [Paragraph(
            "<b>MANDATORY FORENSIC SCOPE &amp; BOUNDARY NOTICE</b>",
            ParagraphStyle('ScopeTitle', parent=body_style, fontName='Helvetica-Bold', fontSize=8.5, leading=11, textColor=colors.HexColor('#991b1b'))
        )],
        [Paragraph(
            esc(record.get('scope_text', (
                "Validated only for StyleGAN-family synthetic faces. Modern generators "
                "(diffusion/closed APIs) are not validated; a NOT FLAGGED result is not proof of authenticity."
            ))),
            ParagraphStyle('ScopeText', parent=body_style, fontSize=8, leading=11, textColor=colors.HexColor('#7f1d1d'))
        )]
    ]
    scope_table = Table(scope_banner_data, colWidths=[7.2 * inch])
    scope_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#fef2f2')),
        ('BOX', (0, 0), (-1, -1), 1, colors.HexColor('#f87171')),
        ('PADDING', (0, 0), (-1, -1), 7),
    ]))
    elements.append(scope_table)
    elements.append(Spacer(1, 0.15 * inch))

    # Parse JSON blobs safely
    thresholds = {}
    if record.get('thresholds_json'):
        try:
            thresholds = json.loads(record['thresholds_json'])
        except Exception:
            thresholds = {}

    quality_info = {}
    if record.get('quality_json'):
        try:
            quality_info = json.loads(record['quality_json'])
        except Exception:
            quality_info = {}

    per_face_list = []
    if record.get('per_face_json'):
        try:
            per_face_list = json.loads(record['per_face_json'])
        except Exception:
            per_face_list = []

    base_table_style = [
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#f1f5f9')),
        ('TEXTCOLOR', (0, 0), (-1, -1), colors.HexColor('#0f172a')),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#cbd5e1')),
        ('FONTSIZE', (0, 0), (-1, -1), 8),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('TOPPADDING', (0, 0), (-1, -1), 5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
        ('LEFTPADDING', (0, 0), (-1, -1), 6),
        ('RIGHTPADDING', (0, 0), (-1, -1), 6),
    ]

    # 3. Audit Metadata & Custody
    elements.append(Paragraph("1. Digital Chain of Custody &amp; Audit Metadata", h1_style))
    meta_table_data = [
        [Paragraph("Target Filename", body_bold), Paragraph(esc(record.get('filename', 'Unknown')), body_style),
         Paragraph("Analysis ID", body_bold), Paragraph(str(record.get('id', 'N/A')), body_style)],
        [Paragraph("SHA-256 Hash", body_bold), Paragraph(f"<font name='Courier'>{esc(record.get('sha256', 'N/A'))}</font>", body_style),
         Paragraph("Timestamp (UTC)", body_bold), Paragraph(esc(record.get('created_at', 'N/A')), body_style)],
        [Paragraph("Model Architecture", body_bold), Paragraph(esc(record.get('model_version', 'harm128 aug_adopted + Platt')), body_style),
         Paragraph("Protocol Hash", body_bold), Paragraph(f"<font name='Courier'>{esc(record.get('protocol_hash', 'N/A')[:16])}...</font>", body_style)],
    ]
    meta_table = Table(meta_table_data, colWidths=[1.5 * inch, 2.7 * inch, 1.3 * inch, 1.7 * inch])
    meta_table.setStyle(TableStyle(base_table_style))
    elements.append(meta_table)
    elements.append(Spacer(1, 0.15 * inch))

    # 4. Executive Forensic Verdict
    elements.append(Paragraph("2. Executive Forensic Verdict &amp; Calibration", h1_style))

    verdict_raw = str(record.get('verdict', 'UNKNOWN'))
    reject_reason = record.get('reject_reason')
    cal_prob = record.get('calibrated_probability')
    raw_score = record.get('raw_score')
    quality_notice = quality_info.get('quality_notice')

    # Color code verdict badge
    if "SYNTHETIC" in verdict_raw:
        verdict_color = colors.HexColor('#991b1b')
        verdict_bg = colors.HexColor('#fee2e2')
    elif "UNCERTAIN" in verdict_raw:
        verdict_color = colors.HexColor('#b45309')
        verdict_bg = colors.HexColor('#fef3c7')
    elif "REJECT" in verdict_raw:
        verdict_color = colors.HexColor('#475569')
        verdict_bg = colors.HexColor('#f1f5f9')
    else:  # NOT FLAGGED
        verdict_color = colors.HexColor('#047857')
        verdict_bg = colors.HexColor('#d1fae5')

    verdict_para = Paragraph(
        f"<b>{esc(verdict_raw)}</b>",
        ParagraphStyle('VerdictStyle', parent=body_style, fontName='Helvetica-Bold', fontSize=10, leading=13, textColor=verdict_color)
    )

    t_low_val = thresholds.get('t_low', 0.8682)
    t_high_val = thresholds.get('t_high', 0.9156)
    threshold_str = f"t_low={t_low_val:.4f}, t_high={t_high_val:.4f} ({thresholds.get('mode', 'standard')})"

    prob_str = f"{cal_prob:.4f} ({cal_prob*100:.1f}%)" if cal_prob is not None else "N/A (Rejected)"
    raw_str = f"{raw_score:.4f}" if raw_score is not None else "N/A"

    verdict_data = [
        [Paragraph("Executive Verdict", body_bold), verdict_para,
         Paragraph("Calibrated Probability", body_bold), Paragraph(prob_str, body_bold)],
        [Paragraph("Decision Thresholds", body_bold), Paragraph(esc(threshold_str), body_style),
         Paragraph("Raw Classifier Score", body_bold), Paragraph(raw_str, body_style)],
        [Paragraph("Input Quality Status", body_bold), Paragraph(esc(quality_notice or "Standard (No degradation detected)"), body_style),
         Paragraph("Rejection Reason", body_bold), Paragraph(esc(reject_reason or "None (Valid Face Processed)"), body_style)],
    ]
    verdict_table = Table(verdict_data, colWidths=[1.5 * inch, 2.7 * inch, 1.4 * inch, 1.6 * inch])
    v_style = list(base_table_style)
    v_style.append(('BACKGROUND', (1, 0), (1, 0), verdict_bg))
    verdict_table.setStyle(TableStyle(v_style))
    elements.append(verdict_table)
    elements.append(Spacer(1, 0.15 * inch))

    # 5. Visual Evidence: Face Thumbnail & Occlusion Sensitivity Map
    thumb_bytes = record.get('thumbnail_png')
    heatmap_bytes = record.get('heatmap_png')

    if thumb_bytes or heatmap_bytes:
        elements.append(Paragraph("3. Visual Evidence &amp; Sensitivity Analysis", h1_style))
        visual_cells = []

        if thumb_bytes:
            try:
                t_buf = io.BytesIO(thumb_bytes)
                t_img = RLImage(t_buf, width=2.4 * inch, height=2.4 * inch)
                t_caption = Paragraph("<b>Extracted Face Crop (256px)</b>", caption_style)
                visual_cells.append([t_img, t_caption])
            except Exception:
                visual_cells.append([Paragraph("Thumbnail unavailable", body_style), Paragraph("", caption_style)])
        else:
            visual_cells.append([Paragraph("No face extracted", body_style), Paragraph("", caption_style)])

        if heatmap_bytes:
            try:
                h_buf = io.BytesIO(heatmap_bytes)
                h_img = RLImage(h_buf, width=2.4 * inch, height=2.4 * inch)
                h_caption = Paragraph("<b>Occlusion Sensitivity Map</b><br/>(influential regions, not proof)", caption_style)
                visual_cells.append([h_img, h_caption])
            except Exception:
                visual_cells.append([Paragraph("Heatmap unavailable", body_style), Paragraph("", caption_style)])
        else:
            visual_cells.append([Paragraph("No sensitivity map generated", body_style), Paragraph("", caption_style)])

        # Arrange side-by-side
        img_table_data = [
            [visual_cells[0][0], visual_cells[1][0]],
            [visual_cells[0][1], visual_cells[1][1]],
        ]
        img_table = Table(img_table_data, colWidths=[3.5 * inch, 3.5 * inch])
        img_table.setStyle(TableStyle([
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ('PADDING', (0, 0), (-1, -1), 4),
        ]))
        elements.append(KeepTogether([img_table, Spacer(1, 0.12 * inch)]))

    # 6. Per-Face Forensic Breakdown (if multiple faces)
    if len(per_face_list) > 1:
        elements.append(Paragraph("4. Multi-Face Granular Breakdown", h1_style))
        face_table_data = [
            [Paragraph("Face #", body_bold),
             Paragraph("Bounding Box (x, y, w, h)", body_bold),
             Paragraph("Detection Score", body_bold),
             Paragraph("Calibrated Probability", body_bold),
             Paragraph("Face Verdict", body_bold)]
        ]
        for f in per_face_list:
            f_idx = f.get('face_index', 0)
            box_str = str(f.get('box', 'N/A'))
            d_score = f"{f.get('detection_score', 0.0):.3f}"
            c_p = f.get('calibrated_probability')
            cp_str = f"{c_p:.4f}" if c_p is not None else "N/A"
            fv = str(f.get('verdict', 'N/A'))
            face_table_data.append([
                Paragraph(str(f_idx + 1), body_style),
                Paragraph(esc(box_str), body_style),
                Paragraph(d_score, body_style),
                Paragraph(cp_str, body_bold),
                Paragraph(esc(fv), body_style),
            ])
        face_table = Table(face_table_data, colWidths=[0.8 * inch, 2.2 * inch, 1.2 * inch, 1.4 * inch, 1.6 * inch])
        face_table.setStyle(TableStyle(base_table_style))
        elements.append(face_table)
        elements.append(Spacer(1, 0.15 * inch))

    # 7. Forensic Interpretation Guidelines & Methodology
    elements.append(Paragraph("5. Forensic Reading Rules &amp; Operational Limitations", h1_style))
    notes_html = """
    <b>Interpretation Standards (ISO/IEC 27037 &amp; Forenix Protocol):</b><br/>
    &bull; <b>NOT FLAGGED:</b> Calibrated probability falls below t_low. Indicates the face does not exhibit characteristic StyleGAN-family forensic artifacts. <b>This does NOT confirm authenticity or human origin.</b><br/>
    &bull; <b>LIKELY SYNTHETIC (StyleGAN-family):</b> Calibrated probability meets or exceeds t_high. Indicates high-confidence presence of StyleGAN-specific latent space architectural artifacts.<br/>
    &bull; <b>UNCERTAIN:</b> Score falls within the adaptive decision margin [t_low, t_high]. Neither synthetic attribution nor clearance is statistically supported.<br/>
    &bull; <b>REJECTED:</b> Image failed ingestion requirements (no face detected, face resolution &lt; 40px, or corrupt payload).<br/>
    &bull; <b>Generator Generalization:</b> Validated solely on StyleGAN architectures (~70% recall, ~1% FPR). Modern diffusion models (Midjourney, DALL-E 3, SDXL, Flux) exhibit ~2% recall and are explicitly out of validation scope.
    """
    notes_table = Table([[Paragraph(notes_html, body_style)]], colWidths=[7.2 * inch])
    notes_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#f8fafc')),
        ('BOX', (0, 0), (-1, -1), 0.5, colors.HexColor('#cbd5e1')),
        ('PADDING', (0, 0), (-1, -1), 8),
    ]))
    elements.append(notes_table)

    doc.build(elements)

