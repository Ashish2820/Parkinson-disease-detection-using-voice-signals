# -*- coding: utf-8 -*-
"""Builds the NEUROVOICE Review-2 report as a .docx strictly following the
VIT MTech-SE project report template (MTECH_SE Final Project Report.pdf):
margins, fonts, chapter/sub-heading style, figure/table caption format,
roman-then-arabic page numbering, and >=70 pages from Chapter 1 to
References. Content is the real, previously-verified NEUROVOICE project
content (from the existing Review-2 submission) PLUS the full additional
verified experimentation completed since then in this session (model
search, feature engineering, hyperparameter re-tuning, PCA-SVM/SAE-SVM
paper replication, subject-level aggregation). No numeric result in this
script is invented; every number here was independently produced and
reported earlier in this project.
"""
import os
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.section import WD_SECTION
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

HERE = os.path.dirname(os.path.abspath(__file__))
IMG = lambda p: os.path.join(HERE, "..", p)

FONT = "Times New Roman"
BODY_SIZE = Pt(12)
HEAD_SIZE = Pt(14)
SUBHEAD_SIZE = Pt(12)
CAP_SIZE = Pt(10)

# ---------------------------------------------------------------- low level

def set_doc_defaults(doc):
    style = doc.styles["Normal"]
    style.font.name = FONT
    style.font.size = BODY_SIZE
    rpr = style.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:ascii"), FONT)
    rfonts.set(qn("w:hAnsi"), FONT)
    rfonts.set(qn("w:cs"), FONT)
    # auto-update TOC field on open
    settings = doc.settings.element
    upd = OxmlElement("w:updateFields")
    upd.set(qn("w:val"), "true")
    settings.append(upd)


def set_margins(section, left=1.5, right=1.0, top=1.0, bottom=1.0):
    section.left_margin = Inches(left)
    section.right_margin = Inches(right)
    section.top_margin = Inches(top)
    section.bottom_margin = Inches(bottom)
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)


def set_page_number_format(section, fmt, start=None):
    """fmt: 'lowerRoman' or 'decimal'. start: int page number to start at."""
    sectPr = section._sectPr
    pgNumType = sectPr.find(qn("w:pgNumType"))
    if pgNumType is None:
        pgNumType = OxmlElement("w:pgNumType")
        sectPr.append(pgNumType)
    pgNumType.set(qn("w:fmt"), fmt)
    if start is not None:
        pgNumType.set(qn("w:start"), str(start))


def add_page_number_footer(section, hidden_on_first=False):
    footer = section.footer
    footer.is_linked_to_previous = False
    # A new section's sectPr starts as a COPY of the previous section's, so
    # different_first_page_header_footer (titlePg) silently carries forward
    # from the cover section unless explicitly cleared here.
    section.different_first_page_header_footer = bool(hidden_on_first)
    if hidden_on_first:
        section.different_first_page_header_footer = True
        # first-page footer left intentionally blank (cover page, no visible number)
        first_footer = section.first_page_footer
        first_footer.is_linked_to_previous = False
        p0 = first_footer.paragraphs[0]
        p0.text = ""
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    run.font.name = FONT
    run.font.size = Pt(11)
    fldChar1 = OxmlElement("w:fldChar")
    fldChar1.set(qn("w:fldCharType"), "begin")
    instrText = OxmlElement("w:instrText")
    instrText.set(qn("xml:space"), "preserve")
    instrText.text = "PAGE"
    fldChar2 = OxmlElement("w:fldChar")
    fldChar2.set(qn("w:fldCharType"), "end")
    run._r.append(fldChar1)
    run._r.append(instrText)
    run._r.append(fldChar2)


def new_section(doc, start_type=WD_SECTION.NEW_PAGE):
    sec = doc.add_section(start_type)
    set_margins(sec)
    return sec


def _set_run(run, size=BODY_SIZE, bold=False, italic=False, caps=False, color=None):
    run.font.name = FONT
    run.font.size = size
    run.font.bold = bold
    run.font.italic = italic
    if caps:
        run.font.all_caps = True
    # Always pin an explicit color: built-in Heading styles default to a
    # theme blue, which must be overridden to plain black for this template.
    run.font.color.rgb = color if color else RGBColor(0, 0, 0)
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:ascii"), FONT)
    rfonts.set(qn("w:hAnsi"), FONT)
    return run


_chapter_state = {"first_para_pending": False}


def start_chapter(doc, number, title):
    """CHAPTER N / TITLE, centered bold caps 14pt, per template example.
    Also applies Heading 1 so the TOC field can find it."""
    p = doc.add_paragraph(style="Heading 1")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(0)
    r = p.add_run(f"CHAPTER {number}")
    _set_run(r, size=HEAD_SIZE, bold=True)
    p2 = doc.add_paragraph()
    p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p2.paragraph_format.space_after = Pt(18)
    r2 = p2.add_run(title.upper())
    _set_run(r2, size=HEAD_SIZE, bold=True)
    _chapter_state["first_para_pending"] = True


def add_subheading(doc, text, level=2):
    p = doc.add_paragraph(style="Heading 2" if level == 2 else "Heading 3")
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(4)
    r = p.add_run(text)
    _set_run(r, size=SUBHEAD_SIZE, bold=True)
    return p


def add_body(doc, text, justify=True):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.line_spacing = 1.5
    pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY if justify else WD_ALIGN_PARAGRAPH.LEFT
    pf.space_after = Pt(6)
    if _chapter_state["first_para_pending"]:
        pf.first_line_indent = Inches(0)
        _chapter_state["first_para_pending"] = False
    else:
        pf.first_line_indent = Inches(0.5)
    r = p.add_run(text)
    _set_run(r, size=BODY_SIZE)
    return p


def add_bullets(doc, items):
    for it in items:
        p = doc.add_paragraph(style="List Bullet")
        p.paragraph_format.line_spacing = 1.5
        p.paragraph_format.space_after = Pt(2)
        r = p.add_run(it)
        _set_run(r, size=BODY_SIZE)


def add_table_caption(doc, label):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(2)
    r = p.add_run(label)
    _set_run(r, size=CAP_SIZE, bold=True)


def add_figure_caption(doc, label):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(10)
    r = p.add_run(label)
    _set_run(r, size=CAP_SIZE, bold=True)


def shade_cell(cell, hex_color):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:fill"), hex_color)
    tcPr.append(shd)


def add_table(doc, caption, headers, rows, header_shade="D9D9D9", col_widths=None):
    add_table_caption(doc, caption)
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr_cells = table.rows[0].cells
    for i, h in enumerate(headers):
        hdr_cells[i].text = ""
        p = hdr_cells[i].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(h)
        _set_run(r, size=CAP_SIZE, bold=True)
        shade_cell(hdr_cells[i], header_shade)
    for row in rows:
        cells = table.add_row().cells
        for i, val in enumerate(row):
            cells[i].text = ""
            p = cells[i].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            r = p.add_run(str(val))
            _set_run(r, size=CAP_SIZE)
    if col_widths:
        for row in table.rows:
            for i, w in enumerate(col_widths):
                row.cells[i].width = Inches(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(6)
    return table


def add_figure(doc, path, caption, width_in=5.5):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    if os.path.exists(path):
        run.add_picture(path, width=Inches(width_in))
    else:
        r2 = p.add_run(f"[MISSING IMAGE: {path}]")
        _set_run(r2, size=BODY_SIZE)
    add_figure_caption(doc, caption)


def add_toc_field(doc):
    p = doc.add_paragraph()
    run = p.add_run()
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = 'TOC \\o "1-2" \\h \\z \\u'
    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    txt = OxmlElement("w:t")
    txt.text = "Right-click and choose Update Field (or press F9) to generate the Table of Contents."
    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run._r.append(fld_begin)
    run._r.append(instr)
    run._r.append(fld_sep)
    run._r.append(txt)
    run._r.append(fld_end)


print("helpers module loaded OK")
