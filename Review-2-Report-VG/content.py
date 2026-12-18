# -*- coding: utf-8 -*-
"""Cover, Declaration, Certificate -- VisionGuard-style NEUROVOICE report."""
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.section import WD_SECTION
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

from build_report import (
    set_doc_defaults, set_margins, set_page_number_format, add_page_number_footer,
    new_section, start_chapter, add_subheading, add_body, add_bullets,
    add_table, add_figure, add_toc_field, _set_run, IMG, ASSET, _chapter_state,
    add_plain_list,
)

doc = Document()
set_doc_defaults(doc)

sec0 = doc.sections[0]
set_margins(sec0)

def centered(text, size=20, bold=True, space_after=4, color=None):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(space_after)
    r = p.add_run(text)
    _set_run(r, size=Pt(size), bold=bold, color=color)
    return p

for _ in range(3):
    doc.add_paragraph()
centered("NEUROVOICE: An AI-Powered Intelligent Framework for", size=18, bold=True)
centered("Parkinson's Disease Detection Using Voice Signals", size=18, bold=True)
centered("SWE3004 – Software Design and Development Project", size=16, bold=True, space_after=20)
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("Submitted in partial fulfillment of the requirements for the degree of")
_set_run(r, size=Pt(13), italic=True)
p.paragraph_format.space_after = Pt(18)
centered("Master of Technology in Software Engineering", size=18, bold=True)
centered("in", size=12, bold=False)
centered("Department of Software and Systems Engineering", size=16, bold=True, space_after=24)
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("by"); _set_run(r, size=Pt(12), italic=True)
centered("ASHISH A", size=15, bold=True, space_after=0)
centered("22MIS0190", size=15, bold=True, space_after=16)
centered("Under the guidance of", size=14, bold=False, space_after=2)
centered("Dr. UMA K", size=14, bold=True, space_after=20)
centered("School of Computer Science Engineering and Information Systems", size=12, bold=True, space_after=0)
centered("VIT, Vellore", size=12, bold=True, space_after=30)
centered("November, 2026", size=12, bold=True)

add_page_number_footer(sec0, hidden_on_first=True)
set_page_number_format(sec0, "lowerRoman", start=1)

sec1 = new_section(doc)
set_page_number_format(sec1, "lowerRoman", start=2)
add_page_number_footer(sec1)

def heading_center(text, size=14):
    p = doc.add_paragraph(style="Heading 1")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(14)
    r = p.add_run(text)
    _set_run(r, size=Pt(size), bold=True)
    return p

def plain(text, justify=True, indent=False, space_after=8):
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_after = Pt(space_after)
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY if justify else WD_ALIGN_PARAGRAPH.LEFT
    if indent:
        p.paragraph_format.first_line_indent = Inches(0.5)
    r = p.add_run(text)
    _set_run(r, size=Pt(12))
    return p

heading_center("DECLARATION")
plain(
    "I hereby declare that the SWE3004 - Software Design and Development Project entitled "
    "“NEUROVOICE: An AI-Powered Intelligent Framework for Parkinson's Disease Detection Using "
    "Voice Signals” submitted by me, for the award of the degree of Master of Technology in "
    "Software Engineering in Department of Software and Systems Engineering, School of Computer "
    "Science Engineering and Information Systems to VIT is a record of bonafide work carried out "
    "by me under the supervision of Dr. UMA K, School of Computer Science Engineering and "
    "Information Systems, VIT, Vellore."
)
plain(
    "I further declare that the work reported in this project has not been submitted and will "
    "not be submitted, either in part or in full, for the award of any other degree or diploma "
    "in this institute or any other institute or university."
)
plain("Place: Vellore", justify=False, space_after=2)
plain("Date: <to be filled on submission>", justify=False, space_after=40)
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
r = p.add_run("Signature of the Candidate"); _set_run(r, size=Pt(12), bold=True)

doc.add_page_break()

heading_center("CERTIFICATE")
plain(
    "This is to certify that the SWE3004 - Software Design and Development Project entitled "
    "“NEUROVOICE: An AI-Powered Intelligent Framework for Parkinson's Disease Detection Using "
    "Voice Signals” submitted by ASHISH A, Reg. No. 22MIS0190, SCSEIS, VIT, for the award of "
    "the degree of Master of Technology in Software Engineering in Department of Software and "
    "Systems Engineering, is a record of bonafide work carried out by him under my supervision "
    "during the period, <start date> to <submission date>, as per the VIT code of academic and "
    "research ethics."
)
plain(
    "The contents of this report have not been submitted and will not be submitted either in "
    "part or in full, for the award of any other degree or diploma in this institute or any "
    "other institute or university. The project fulfills the requirements and regulations of "
    "the University and in my opinion meets the necessary standards for submission."
)
plain("Place: Vellore", justify=False, space_after=2)
plain("Date:", justify=False, space_after=40)
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
r = p.add_run("Signature of the VIT Guide"); _set_run(r, size=Pt(12), bold=True)
for _ in range(3):
    doc.add_paragraph()
p = doc.add_paragraph()
r1 = p.add_run("Internal Examiner"); _set_run(r1, size=Pt(12), bold=True)
tabs = p.paragraph_format
r2 = p.add_run("\t\t\t\t\tExternal Examiner"); _set_run(r2, size=Pt(12), bold=True)
doc.add_paragraph()
centered("Head of the Department", size=12, bold=True, space_after=0)
centered("Department of Software and Systems Engineering", size=12, bold=True)

doc.add_page_break()

print("content.py (cover, declaration, certificate) loaded OK")
