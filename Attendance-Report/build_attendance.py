# -*- coding: utf-8 -*-
"""Attendance Report for NEUROVOICE, matching the structure of the
reference VIT attendance-report template exactly: same header block,
same REG.NO/NAME/GUIDE lines, same 4-column table (Sl.No, Date & Time,
Discussion Made, Signature (Guide)), same 6+6 row split across two
pages, same page-border box. No extra rows or columns added."""
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

FONT = "Times New Roman"


def _set_run(r, size=Pt(11), bold=False, italic=False, color=None):
    r.font.name = FONT
    r.font.size = size
    r.font.bold = bold
    r.font.italic = italic
    r.font.color.rgb = color if color else RGBColor(0, 0, 0)
    rpr = r._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:ascii"), FONT)
    rfonts.set(qn("w:hAnsi"), FONT)
    rfonts.set(qn("w:cs"), FONT)


def add_page_border(section):
    sectPr = section._sectPr
    pgBorders = OxmlElement("w:pgBorders")
    pgBorders.set(qn("w:offsetFrom"), "page")
    for side in ("top", "left", "bottom", "right"):
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:val"), "double")
        el.set(qn("w:sz"), "6")
        el.set(qn("w:space"), "24")
        el.set(qn("w:color"), "000000")
        pgBorders.append(el)
    sectPr.append(pgBorders)


def set_cell_borders(cell):
    tcPr = cell._tc.get_or_add_tcPr()
    borders = OxmlElement("w:tcBorders")
    for side in ("top", "left", "bottom", "right"):
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), "4")
        el.set(qn("w:space"), "0")
        el.set(qn("w:color"), "000000")
        borders.append(el)
    tcPr.append(borders)


def set_cell_text(cell, text, size=Pt(10), bold=False, center=False, valign_center=True):
    cell.text = ""
    p = cell.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER if center else WD_ALIGN_PARAGRAPH.LEFT
    lines = text.split("\n")
    for i, line in enumerate(lines):
        if i > 0:
            p.add_run().add_break()
        r = p.add_run(line)
        _set_run(r, size=size, bold=bold)
    set_cell_borders(cell)
    if valign_center:
        tcPr = cell._tc.get_or_add_tcPr()
        va = OxmlElement("w:vAlign")
        va.set(qn("w:val"), "center")
        tcPr.append(va)


COL_WIDTHS = [0.55, 1.1, 3.75, 1.1]
HEADERS = ["Sl.No", "DATE & TIME", "DISCUSSION MADE", "SIGNATURE\n(GUIDE)"]

ROWS = [
    ("1", "08-07-2026\n11:00 AM",
     "Discussed the initial problem statement and scope; finalised the "
     "subject-grouped binary classification approach using the Sakar et al. "
     "Parkinson's voice dataset."),
    ("2", "22-07-2026\n11:00 AM",
     "Reviewed the literature survey and finalised the base-paper comparison "
     "set, including the Khan et al. (2025) FPGA-based detection study as the "
     "primary benchmark."),
    ("3", "05-08-2026\n11:00 AM",
     "Presented the six-member stacking ensemble design (KNN, Decision Tree, "
     "Logistic Regression, SVM, Gradient Boosting, bagged ANN); guide approved "
     "the architecture."),
    ("4", "19-08-2026\n11:00 AM",
     "Discussed leakage-safe preprocessing and the subject-grouped nested "
     "cross-validation protocol to prevent recording-level data leakage."),
    ("5", "02-09-2026\n11:00 AM",
     "Reviewed the feature-selection sweep (Chi-squared, ANOVA, mRMR across "
     "k = 5-400) and finalised mRMR@150 as the default configuration."),
    ("6", "16-09-2026\n11:00 AM",
     "Discussed the SHAP explainability module and the FastAPI backend / "
     "browser dashboard design for the web application."),
    ("7", "30-09-2026\n11:00 AM",
     "Reviewed Review-1 baseline results; discussed the 85.82% nested-CV "
     "accuracy and the specificity weakness caused by class imbalance."),
    ("8", "07-10-2026\n11:00 AM",
     "Review-2 presentation; guide advised on the extended rigor campaign "
     "design and the quick-check-then-verify evaluation discipline."),
    ("9", "12-10-2026\n11:00 AM",
     "Guide review: discussed the dataset-compatibility investigation "
     "findings (UCI Telemonitoring and UCI-301) and the decision not to "
     "integrate either dataset."),
    ("10", "15-10-2026\n11:00 AM",
     "Presented the independent PCA-SVM / SAE-SVM paper replication results; "
     "discussed why neither matched the deployed ensemble under nested CV."),
    ("11", "21-10-2026\n11:00 AM",
     "Reviewed the subject-level aggregation finding (88.48% accuracy, 92.70% "
     "F1) as the one verified improvement from the extended campaign."),
    ("12", "24-10-2026\n11:00 AM",
     "Final report structure and content reviewed; discussed preparation for "
     "Review-3 / FAT."),
]

doc = Document()
section = doc.sections[0]
section.page_width = Inches(8.5)
section.page_height = Inches(11.0)
section.left_margin = Inches(0.8)
section.right_margin = Inches(0.8)
section.top_margin = Inches(0.7)
section.bottom_margin = Inches(0.7)
add_page_border(section)

style = doc.styles["Normal"]
style.font.name = FONT
style.font.size = Pt(11)


def centered(text, size=12, bold=True, space_after=2):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(space_after)
    r = p.add_run(text)
    _set_run(r, size=Pt(size), bold=bold)
    return p


centered("VIT", size=28, bold=True, space_after=2)
centered("Vellore Institute of Technology", size=12, bold=False, space_after=0)
centered("(Deemed to be University under section 3 of UGC Act, 1956)", size=9, bold=False, space_after=10)
centered("School of Computer Science Engineering and Information Systems", size=13, bold=True, space_after=2)
centered("Fall Semester 2026-2027", size=12, bold=True, space_after=2)
centered("M. TECH. (INTEGRATED)", size=12, bold=True, space_after=0)
centered("SOFTWARE ENGINEERING", size=12, bold=True, space_after=10)
centered("ATTENDANCE REPORT", size=13, bold=True, space_after=14)

p = doc.add_paragraph()
p.paragraph_format.space_after = Pt(4)
r1 = p.add_run("REG.NO : ")
_set_run(r1, size=Pt(11), bold=True)
r2 = p.add_run("22MIS0190")
_set_run(r2, size=Pt(11), bold=False)

p = doc.add_paragraph()
p.paragraph_format.space_after = Pt(4)
r1 = p.add_run("NAME : ")
_set_run(r1, size=Pt(11), bold=True)
r2 = p.add_run("ASHISH A")
_set_run(r2, size=Pt(11), bold=False)

p = doc.add_paragraph()
p.paragraph_format.space_after = Pt(12)
r1 = p.add_run("GUIDE: ")
_set_run(r1, size=Pt(11), bold=True)
r2 = p.add_run("Dr. UMA K., Associate Professor Grade 1, SCORE, VIT-Vellore")
_set_run(r2, size=Pt(11), bold=False)


def build_table(rows_slice):
    table = doc.add_table(rows=1, cols=4)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    for i, w in enumerate(COL_WIDTHS):
        table.columns[i].width = Inches(w)
    hdr = table.rows[0].cells
    for i, label in enumerate(HEADERS):
        hdr[i].width = Inches(COL_WIDTHS[i])
        set_cell_text(hdr[i], label, size=Pt(10), bold=True, center=True)
    for sl, dt, disc in rows_slice:
        row = table.add_row().cells
        row[0].width = Inches(COL_WIDTHS[0])
        row[1].width = Inches(COL_WIDTHS[1])
        row[2].width = Inches(COL_WIDTHS[2])
        row[3].width = Inches(COL_WIDTHS[3])
        set_cell_text(row[0], sl, size=Pt(10), center=True)
        set_cell_text(row[1], dt, size=Pt(10), center=True)
        set_cell_text(row[2], disc, size=Pt(10), center=False)
        set_cell_text(row[3], "", size=Pt(10), center=True)
    return table


build_table(ROWS[:6])
doc.add_page_break()
build_table(ROWS[6:])

doc.save("Attendance_Report_ASHISH_A_22MIS0190.docx")
print("SAVED Attendance_Report_ASHISH_A_22MIS0190.docx")
