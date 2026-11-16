"""
module3/web/pdf_report.py

Forensic PDF Dossier Generator for Module 3 (Deepfake & Synthetic Media Detection).
Produces structured, auditor-friendly forensic reports using ReportLab.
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

    # Check for experimental notice
    channels_check = {}
    if record.get('channel_results_json'):
        try:
            channels_check = json.loads(record['channel_results_json'])
        except Exception:
            channels_check = {}

    has_exp_notice = (
        record.get("experimental_notice") or
        channels_check.get("stylegan_detector", {}).get("experimental_notice") or
        channels_check.get("face_detector", {}).get("experimental_notice") or
        "Generalized" in str(channels_check.get("face_detector", {}).get("name", ""))
    )
    if has_exp_notice:
        exp_banner_data = [
            [Paragraph(
                "<b>EXPERIMENTAL - NOT VALIDATED FOR FORENSIC EVIDENCE</b>",
                ParagraphStyle('ExpTitle', parent=body_style, fontName='Helvetica-Bold', fontSize=8.5, leading=11, textColor=colors.HexColor('#991b1b'))
            )],
            [Paragraph(
                "This report was generated using the candidate generalized model which failed non-visual shortcut audits (metadata AUC 0.93 - 1.00). It is NOT validated for legal or forensic casework. The standard production default is the frozen baseline detector.",
                ParagraphStyle('ExpText', parent=body_style, fontSize=8, leading=11, textColor=colors.HexColor('#7f1d1d'))
            )]
        ]
        exp_table = Table(exp_banner_data, colWidths=[7.2 * inch])
        exp_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#fef2f2')),
            ('BOX', (0, 0), (-1, -1), 1.5, colors.HexColor('#dc2626')),
            ('PADDING', (0, 0), (-1, -1), 7),
        ]))
        elements.append(exp_table)
        elements.append(Spacer(1, 0.12 * inch))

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

    overall_verdict = str(record.get('overall_verdict') or record.get('verdict') or 'UNKNOWN')
    reject_reason = record.get('reject_reason')
    cal_prob = record.get('calibrated_probability')
    raw_score = record.get('raw_score')
    quality_notice = quality_info.get('quality_notice')

    # Color code overall verdict badge
    if "PROVENANCE" in overall_verdict:
        verdict_color = colors.HexColor('#6b21a8')
        verdict_bg = colors.HexColor('#f3e8ff')
    elif "SYNTHETIC" in overall_verdict:
        verdict_color = colors.HexColor('#991b1b')
        verdict_bg = colors.HexColor('#fee2e2')
    elif "UNCERTAIN" in overall_verdict:
        verdict_color = colors.HexColor('#b45309')
        verdict_bg = colors.HexColor('#fef3c7')
    elif "REJECT" in overall_verdict:
        verdict_color = colors.HexColor('#475569')
        verdict_bg = colors.HexColor('#f1f5f9')
    else:  # NOT FLAGGED
        verdict_color = colors.HexColor('#047857')
        verdict_bg = colors.HexColor('#d1fae5')

    verdict_para = Paragraph(
        f"<b>{esc(overall_verdict)}</b>",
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

    if "NOT FLAGGED" in overall_verdict:
        nf_note = Paragraph(
            "<font color='#047857'><b>Negative Result Notice:</b> No channel flagged this image. This is not proof that it is authentic: modern generators, stripped metadata, screenshots and compressed copies can pass.<br/>"
            "The face detector is validated only for StyleGAN-family images; a low score on an image from a modern generator is weak evidence.</font>",
            body_style
        )
        elements.append(nf_note)
        elements.append(Spacer(1, 0.1 * inch))

    # Parse multi-channel results
    channels_data = {}
    if record.get('channel_results_json'):
        try:
            channels_data = json.loads(record['channel_results_json'])
        except Exception:
            channels_data = {}

    prov_info = channels_data.get('provenance', {})
    face_info = channels_data.get('stylegan_detector', {})

    elements.append(Paragraph("3. Multi-Channel Forensic Analysis Breakdown", h1_style))
    
    prov_findings_str = "<br/>&bull; ".join([esc(x) for x in prov_info.get('findings', [])])
    if not prov_findings_str:
        prov_findings_str = "No synthetic provenance indicators identified in container or metadata."
    else:
        prov_findings_str = "&bull; " + prov_findings_str

    face_findings_str = f"Result: {esc(face_info.get('result', record.get('verdict', 'N/A')))}"
    if cal_prob is not None:
        face_findings_str += f"<br/>Calibrated Probability: {cal_prob:.4f} (Thresholds: t_low={t_low_val:.4f}, t_high={t_high_val:.4f})"
    elif reject_reason:
        face_findings_str += f"<br/>Face Processing: Rejected ({esc(reject_reason)})"

    raw_prov_status = prov_info.get('status')
    if not raw_prov_status or raw_prov_status in ('NOT FLAGGED', 'NO PROVENANCE FOUND', 'N/A'):
        prov_status_display = "NO PROVENANCE FOUND"
    else:
        prov_status_display = esc(raw_prov_status)

    channels_table_data = [
        [Paragraph("Forensic Channel", body_bold),
         Paragraph("Status &amp; Findings", body_bold),
         Paragraph("Checks Performed &amp; Blind Spot Disclosure", body_bold)],
        [
            Paragraph("<b>Channel 1: Provenance &amp; Metadata</b><br/><font color='#64748b' size='7'>Binary Container Analysis</font>", body_style),
            Paragraph(f"<b>Status: {prov_status_display}</b><br/>{prov_findings_str}", body_style),
            Paragraph(f"<b>Checks:</b> {esc(prov_info.get('checked', 'C2PA, IPTC/XMP, PNG chunks, corner watermark'))}<br/><br/><b>Blind Spot:</b> {esc(prov_info.get('blind_spot', 'Stripped metadata, screenshots, or social media uploads remove provenance markers without altering visual content.'))}", body_style)
        ],
        [
            Paragraph("<b>Channel 2: StyleGAN Facial Detector</b><br/><font color='#64748b' size='7'>Harmonized 128px Face Probe</font>", body_style),
            Paragraph(f"<b>Status: {esc(face_info.get('status', record.get('verdict', 'N/A')))}</b><br/>{face_findings_str}", body_style),
            Paragraph(f"<b>Checks:</b> {esc(face_info.get('checked', 'BlazeFace detection + CLIP ViT-B/16 concat_last4 + linear probe'))}<br/><br/><b>Blind Spot:</b> {esc(face_info.get('blind_spot', 'Validated solely on StyleGAN-family synthetic faces. Modern generators (diffusion/closed APIs) pass as NOT FLAGGED.'))}", body_style)
        ]
    ]

    channels_table = Table(channels_table_data, colWidths=[2.0 * inch, 2.5 * inch, 2.7 * inch])
    ch_style = list(base_table_style)
    ch_style.extend([
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('BACKGROUND', (0, 1), (0, 1), colors.HexColor('#faf5ff')),
        ('BACKGROUND', (0, 2), (0, 2), colors.HexColor('#f8fafc')),
    ])
    channels_table.setStyle(TableStyle(ch_style))
    elements.append(channels_table)
    elements.append(Spacer(1, 0.15 * inch))

    # 5. Visual Evidence: Face Thumbnail & Occlusion Sensitivity Map
    thumb_bytes = record.get('thumbnail_png')
    heatmap_bytes = record.get('heatmap_png')

    if thumb_bytes or heatmap_bytes:
        elements.append(Paragraph("4. Visual Evidence &amp; Sensitivity Analysis", h1_style))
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
        elements.append(Paragraph("5. Multi-Face Granular Breakdown", h1_style))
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
    elements.append(Paragraph("6. Forensic Reading Rules &amp; Operational Limitations", h1_style))
    notes_html = """
    <b>Forensic Interpretation Guidelines &amp; Scope Limits:</b><br/>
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

    # 7. What to Do Next Guidance
    elements.append(Spacer(1, 0.1 * inch))
    elements.append(Paragraph("7. Investigative Guidance: What to Do Next", h1_style))
    next_steps_html = """
    <b>Recommended Next Investigative Steps:</b><br/>
    &bull; <b>Request the Original Source File:</b> Social media platforms and messaging apps re-encode images and strip metadata. Always request the direct uncompressed file from the capturing camera or authoring source.<br/>
    &bull; <b>Inspect File Metadata:</b> Use ExifTool to check for private chunks, ICC profile history, creation software, and operating system timestamps.<br/>
    &bull; <b>Conduct Reverse-Image Searching:</b> Search Google Lens, TinEye, and Yandex to locate the earliest web publication and check whether the media was cropped from a broader scene.<br/>
    &bull; <b>Verify Chain of Custody:</b> Cross-reference file hashes with forensic acquisition logs and request signed cryptographic provenance credentials from the distributing party.
    """
    next_table = Table([[Paragraph(next_steps_html, body_style)]], colWidths=[7.2 * inch])
    next_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#f0fdf4')),
        ('BOX', (0, 0), (-1, -1), 0.5, colors.HexColor('#86efac')),
        ('PADDING', (0, 0), (-1, -1), 8),
    ]))
    elements.append(next_table)
    elements.append(Spacer(1, 0.15 * inch))
    doc.build(elements)

