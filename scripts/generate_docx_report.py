"""
scripts/generate_docx_report.py

Generates a publication-grade, professionally styled Microsoft Word (.docx) document
from docs/FORENIX_SEMINAR_GUIDE.md with:
- Minimalist executive cover page
- Navy and Teal custom palette
- Styled markdown tables with zebra striping and colored header rows
- Stylized callout boxes for quotes and analogies
- Formatted code blocks with Consolas monospace font
- Clean list and paragraph typography
"""

import os
import re
import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn, nsdecls

NAVY = RGBColor(27, 54, 93)      # #1B365D
TEAL = RGBColor(43, 108, 176)    # #2B6CB0
CHARCOAL = RGBColor(45, 55, 72)  # #2D3748
MUTED = RGBColor(113, 128, 150)  # #718096
WHITE = RGBColor(255, 255, 255)

HEX_NAVY = "1B365D"
HEX_TEAL = "2B6CB0"
HEX_LIGHT_GRAY = "F7FAFC"
HEX_BORDER = "CBD5E0"
HEX_CALLOUT_BG = "EDF2F7"


def set_cell_background(cell, hex_color):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    tcPr.append(shd)


def set_cell_margins(cell, top=140, bottom=140, left=200, right=200):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = parse_xml(
        f'<w:tcMar {nsdecls("w")}>'
        f'<w:top w:w="{top}" w:type="dxa"/>'
        f'<w:bottom w:w="{bottom}" w:type="dxa"/>'
        f'<w:left w:w="{left}" w:type="dxa"/>'
        f'<w:right w:w="{right}" w:type="dxa"/>'
        f'</w:tcMar>'
    )
    tcPr.append(tcMar)


def set_callout_border(cell, color_hex="1B365D"):
    tcPr = cell._tc.get_or_add_tcPr()
    borders = parse_xml(
        f'<w:tcBorders {nsdecls("w")}>'
        f'<w:left w:val="single" w:sz="36" w:space="0" w:color="{color_hex}"/>'
        f'<w:top w:val="none"/>'
        f'<w:bottom w:val="none"/>'
        f'<w:right w:val="none"/>'
        f'</w:tcBorders>'
    )
    tcPr.append(borders)


def set_table_borders(table, border_color="CBD5E0"):
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="4" w:space="0" w:color="{border_color}"/>'
        f'<w:bottom w:val="single" w:sz="6" w:space="0" w:color="{border_color}"/>'
        f'<w:left w:val="none"/>'
        f'<w:right w:val="none"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{border_color}"/>'
        f'<w:insideV w:val="none"/>'
        f'</w:tblBorders>'
    )
    tblPr.append(borders)


def add_formatted_runs(paragraph, text, default_color=CHARCOAL, base_size=Pt(10.5)):
    """Parse inline **bold** and *italic* markdown tokens into docx runs."""
    pattern = re.compile(r'(\*\*[^*]+?\*\*|\*[^*]+?\*|`[^`]+?`|[^*`]+)')
    tokens = pattern.findall(text)

    for token in tokens:
        if token.startswith('**') and token.endswith('**'):
            run = paragraph.add_run(token[2:-2])
            run.font.bold = True
            run.font.name = 'Calibri'
            run.font.size = base_size
            run.font.color.rgb = default_color
        elif token.startswith('*') and token.endswith('*'):
            run = paragraph.add_run(token[1:-1])
            run.font.italic = True
            run.font.name = 'Calibri'
            run.font.size = base_size
            run.font.color.rgb = default_color
        elif token.startswith('`') and token.endswith('`'):
            run = paragraph.add_run(token[1:-1])
            run.font.name = 'Consolas'
            run.font.size = Pt(9.5)
            run.font.color.rgb = NAVY
        else:
            run = paragraph.add_run(token)
            run.font.name = 'Calibri'
            run.font.size = base_size
            run.font.color.rgb = default_color


def build_docx(markdown_path, output_docx_path):
    print(f"Reading markdown from: {markdown_path}")
    with open(markdown_path, 'r', encoding='utf-8') as f:
        content = f.read()

    doc = docx.Document()

    # Configure 1-inch margins
    for section in doc.sections:
        section.top_margin = Inches(1)
        section.bottom_margin = Inches(1)
        section.left_margin = Inches(1)
        section.right_margin = Inches(1)

    # Base style
    normal_style = doc.styles['Normal']
    normal_style.font.name = 'Calibri'
    normal_style.font.size = Pt(10.5)
    normal_style.font.color.rgb = CHARCOAL
    normal_style.paragraph_format.line_spacing = 1.15
    normal_style.paragraph_format.space_after = Pt(4)

    # ==========================================
    # COVER PAGE
    # ==========================================
    p_spacer = doc.add_paragraph()
    p_spacer.paragraph_format.space_before = Pt(72)

    p_super = doc.add_paragraph()
    p_super.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_super = p_super.add_run("DIGITAL FORENSICS & INCIDENT RESPONSE (DFIR)")
    r_super.font.size = Pt(11)
    r_super.font.bold = True
    r_super.font.color.rgb = TEAL

    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_title = p_title.add_run("FORENIX")
    r_title.font.size = Pt(38)
    r_title.font.bold = True
    r_title.font.color.rgb = NAVY
    p_title.paragraph_format.space_after = Pt(6)

    p_sub = doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_sub = p_sub.add_run("All-in-One Digital Forensics & AI Threat Intelligence Platform")
    r_sub.font.size = Pt(15)
    r_sub.font.bold = True
    r_sub.font.color.rgb = CHARCOAL

    p_desc = doc.add_paragraph()
    p_desc.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_desc = p_desc.add_run("Comprehensive Technical Documentation, Architecture Blueprint & Seminar Guide")
    r_desc.font.size = Pt(11.5)
    r_desc.font.italic = True
    r_desc.font.color.rgb = MUTED
    p_desc.paragraph_format.space_after = Pt(140)

    # Metadata card table on cover
    meta_table = doc.add_table(rows=4, cols=2)
    meta_table.alignment = WD_TABLE_ALIGNMENT.CENTER
    meta_data = [
        ("Platform Version:", "Forenix v1.0.0 (Production Stable)"),
        ("Architecture:", "Python 3.14 / Flask / PyTorch / CLIP / SQLite"),
        ("Forensic Scope:", "USB Forensics, Phishing/Email, AI Deepfakes, Static Malware"),
        ("Date Published:", "November 2026"),
    ]
    for i, (k, v) in enumerate(meta_data):
        row = meta_table.rows[i]
        r0 = row.cells[0].paragraphs[0].add_run(k)
        r0.font.bold = True
        r0.font.size = Pt(10)
        r0.font.color.rgb = NAVY
        row.cells[0].width = Inches(2.2)

        r1 = row.cells[1].paragraphs[0].add_run(v)
        r1.font.size = Pt(10)
        r1.font.color.rgb = CHARCOAL
        row.cells[1].width = Inches(4.0)

        set_cell_margins(row.cells[0], top=60, bottom=60, left=100, right=100)
        set_cell_margins(row.cells[1], top=60, bottom=60, left=100, right=100)

    doc.add_page_break()

    # ==========================================
    # PARSE MARKDOWN
    # ==========================================
    lines = content.splitlines()
    i = 0
    total_lines = len(lines)

    while i < total_lines:
        line = lines[i].rstrip()

        # Blank line
        if not line:
            i += 1
            continue

        # Skip document title in markdown since cover page covers it
        if line.startswith('# FORENIX:'):
            i += 1
            continue

        # Horizontal Rule
        if line == '---':
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.space_after = Pt(6)
            p_border = parse_xml(f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="6" w:space="1" w:color="{HEX_BORDER}"/></w:pBdr>')
            p._p.get_or_add_pPr().append(p_border)
            i += 1
            continue

        # Headings
        if line.startswith('# '):
            text = line[2:].strip()
            p = doc.add_heading(text, level=1)
            p.paragraph_format.space_before = Pt(18)
            p.paragraph_format.space_after = Pt(6)
            p.runs[0].font.color.rgb = NAVY
            p.runs[0].font.name = 'Calibri'
            p.runs[0].font.bold = True
            i += 1
            continue

        if line.startswith('## '):
            text = line[3:].strip()
            p = doc.add_heading(text, level=2)
            p.paragraph_format.space_before = Pt(14)
            p.paragraph_format.space_after = Pt(4)
            p.runs[0].font.color.rgb = TEAL
            p.runs[0].font.name = 'Calibri'
            p.runs[0].font.bold = True
            i += 1
            continue

        if line.startswith('### '):
            text = line[4:].strip()
            p = doc.add_heading(text, level=3)
            p.paragraph_format.space_before = Pt(10)
            p.paragraph_format.space_after = Pt(2)
            p.runs[0].font.color.rgb = NAVY
            p.runs[0].font.name = 'Calibri'
            p.runs[0].font.bold = True
            i += 1
            continue

        if line.startswith('#### '):
            text = line[5:].strip()
            p = doc.add_heading(text, level=4)
            p.paragraph_format.space_before = Pt(8)
            p.paragraph_format.space_after = Pt(2)
            p.runs[0].font.color.rgb = CHARCOAL
            p.runs[0].font.name = 'Calibri'
            p.runs[0].font.bold = True
            i += 1
            continue

        # Code block / Architecture diagram (``` ... ```)
        if line.startswith('```'):
            code_lines = []
            i += 1
            while i < total_lines and not lines[i].startswith('```'):
                code_lines.append(lines[i])
                i += 1
            i += 1  # Skip closing ```

            # Render code in shaded single-cell table
            tbl = doc.add_table(rows=1, cols=1)
            tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
            cell = tbl.rows[0].cells[0]
            cell.width = Inches(6.5)
            set_cell_background(cell, HEX_LIGHT_GRAY)
            set_cell_margins(cell, top=100, bottom=100, left=150, right=150)

            # Border
            tcPr = cell._tc.get_or_add_tcPr()
            tcBorders = parse_xml(
                f'<w:tcBorders {nsdecls("w")}>'
                f'<w:left w:val="single" w:sz="18" w:space="0" w:color="{HEX_TEAL}"/>'
                f'<w:top w:val="single" w:sz="4" w:space="0" w:color="{HEX_BORDER}"/>'
                f'<w:bottom w:val="single" w:sz="4" w:space="0" w:color="{HEX_BORDER}"/>'
                f'<w:right w:val="single" w:sz="4" w:space="0" w:color="{HEX_BORDER}"/>'
                f'</w:tcBorders>'
            )
            tcPr.append(tcBorders)

            p_cell = cell.paragraphs[0]
            p_cell.paragraph_format.line_spacing = 1.05
            p_cell.paragraph_format.space_after = Pt(0)
            code_text = "\n".join(code_lines)
            r = p_cell.add_run(code_text)
            r.font.name = 'Consolas'
            r.font.size = Pt(8.5)
            r.font.color.rgb = CHARCOAL
            continue

        # Blockquote (> ...)
        if line.startswith('> '):
            quote_lines = []
            while i < total_lines and lines[i].startswith('> '):
                quote_lines.append(lines[i][2:].strip())
                i += 1

            tbl = doc.add_table(rows=1, cols=1)
            tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
            cell = tbl.rows[0].cells[0]
            cell.width = Inches(6.5)
            set_cell_background(cell, HEX_CALLOUT_BG)
            set_callout_border(cell, HEX_NAVY)
            set_cell_margins(cell, top=120, bottom=120, left=160, right=160)

            p_cell = cell.paragraphs[0]
            p_cell.paragraph_format.space_after = Pt(0)
            quote_text = " ".join(quote_lines)
            add_formatted_runs(p_cell, quote_text, default_color=CHARCOAL, base_size=Pt(10.5))
            for run in p_cell.runs:
                run.font.italic = True
            continue

        # Markdown Table (| col1 | col2 | ...)
        if line.startswith('|') and '|' in line[1:]:
            table_lines = []
            while i < total_lines and lines[i].strip().startswith('|'):
                table_lines.append(lines[i].strip())
                i += 1

            # Parse markdown rows (skipping delimiter row |---|---|)
            parsed_rows = []
            for tl in table_lines:
                raw_cells = [c.strip() for c in tl.split('|')[1:-1]]
                # Check if it's separator row like |---|---|
                if all(re.match(r'^-+$', c) for c in raw_cells):
                    continue
                parsed_rows.append(raw_cells)

            if parsed_rows:
                num_cols = len(parsed_rows[0])
                num_rows = len(parsed_rows)
                tbl = doc.add_table(rows=num_rows, cols=num_cols)
                tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
                set_table_borders(tbl, border_color=HEX_BORDER)

                for r_idx, row_cells in enumerate(parsed_rows):
                    row = tbl.rows[r_idx]
                    is_header = (r_idx == 0)

                    for c_idx, cell_value in enumerate(row_cells):
                        if c_idx >= num_cols:
                            continue
                        cell = row.cells[c_idx]
                        set_cell_margins(cell, top=100, bottom=100, left=140, right=140)

                        if is_header:
                            set_cell_background(cell, HEX_NAVY)
                            p = cell.paragraphs[0]
                            p.paragraph_format.space_after = Pt(2)
                            r = p.add_run(cell_value)
                            r.font.bold = True
                            r.font.name = 'Calibri'
                            r.font.size = Pt(10)
                            r.font.color.rgb = WHITE
                        else:
                            # Zebra row shading
                            if r_idx % 2 == 0:
                                set_cell_background(cell, HEX_LIGHT_GRAY)
                            p = cell.paragraphs[0]
                            p.paragraph_format.space_after = Pt(2)
                            add_formatted_runs(p, cell_value, default_color=CHARCOAL, base_size=Pt(9.5))

                doc.add_paragraph()  # Spacing after table
            continue

        # Bullet List
        if line.startswith('- ') or line.startswith('* '):
            text = line[2:].strip()
            p = doc.add_paragraph(style='List Bullet')
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.space_before = Pt(0)
            add_formatted_runs(p, text)
            i += 1
            continue

        # Numbered List (1. 2. 3.)
        num_match = re.match(r'^(\d+)\.\s+(.*)$', line)
        if num_match:
            text = num_match.group(2).strip()
            p = doc.add_paragraph(style='List Number')
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.space_before = Pt(0)
            add_formatted_runs(p, text)
            i += 1
            continue

        # Regular Body Paragraph
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(5)
        p.paragraph_format.space_before = Pt(0)
        add_formatted_runs(p, line)
        i += 1

    print(f"Saving compiled document to: {output_docx_path}")
    doc.save(output_docx_path)
    file_size_kb = os.path.getsize(output_docx_path) / 1024
    print(f"Success! Generated: {output_docx_path} ({file_size_kb:.1f} KB)")


if __name__ == '__main__':
    md_file = os.path.join('docs', 'FORENIX_SEMINAR_GUIDE.md')
    docx_file = os.path.join('docs', 'Forenix_Technical_Report.docx')
    build_docx(md_file, docx_file)
