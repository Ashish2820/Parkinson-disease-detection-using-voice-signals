# -*- coding: utf-8 -*-
"""NEUROVOICE Final Review deck — 25 slides, python-pptx (Node/pptxgenjs
unavailable in this environment). Real project content and real images
only; every number here matches the already-verified NEUROVOICE results."""
import os
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.chart.data import CategoryChartData
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION
from pptx.oxml.ns import qn
import copy

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
IMG = lambda p: os.path.join(ROOT, p)

# ---------------------------------------------------------------- THEME
NAVY = RGBColor(0x16, 0x23, 0x3A)
TEAL = RGBColor(0x1C, 0x72, 0x93)
AMBER = RGBColor(0xF2, 0xA5, 0x41)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
INK = RGBColor(0x1A, 0x1A, 0x1A)
LT_BG = RGBColor(0xF4, 0xF6, 0xF9)
GREY = RGBColor(0x6B, 0x76, 0x85)
GREEN = RGBColor(0x3C, 0x8C, 0x5E)
RED = RGBColor(0xC2, 0x4A, 0x4A)

HEAD_FONT = "Cambria"
BODY_FONT = "Calibri"

SW, SH = Inches(13.333), Inches(7.5)

prs = Presentation()
prs.slide_width = SW
prs.slide_height = SH
BLANK = prs.slide_layouts[6]


def add_slide():
    return prs.slides.add_slide(BLANK)


def fill_bg(slide, color):
    bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, SW, SH)
    bg.fill.solid()
    bg.fill.fore_color.rgb = color
    bg.line.fill.background()
    bg.shadow.inherit = False
    bg._element.addprevious(bg._element)  # no-op keeps order
    spTree = slide.shapes._spTree
    spTree.remove(bg._element)
    spTree.insert(2, bg._element)
    return bg


def textbox(slide, x, y, w, h, text, size=14, color=INK, bold=False, italic=False,
            align=PP_ALIGN.LEFT, font=BODY_FONT, anchor=MSO_ANCHOR.TOP, line_spacing=1.0,
            space_after=0):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = 0
    tf.margin_right = 0
    tf.margin_top = 0
    tf.margin_bottom = 0
    lines = text.split("\n")
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = line_spacing
        p.space_after = Pt(space_after)
        r = p.add_run()
        r.text = line
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.italic = italic
        r.font.name = font
        r.font.color.rgb = color
    return tb


def bullets(slide, x, y, w, h, items, size=14, color=INK, font=BODY_FONT,
            space_after=10, bullet_color=TEAL, line_spacing=1.08):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = 0
    tf.margin_right = 0
    tf.margin_top = 0
    tf.margin_bottom = 0
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.LEFT
        p.space_after = Pt(space_after)
        p.line_spacing = line_spacing
        if isinstance(item, tuple):
            lead, rest = item
            r1 = p.add_run()
            r1.text = lead
            r1.font.bold = True
            r1.font.size = Pt(size)
            r1.font.name = font
            r1.font.color.rgb = bullet_color
            r2 = p.add_run()
            r2.text = rest
            r2.font.size = Pt(size)
            r2.font.name = font
            r2.font.color.rgb = color
        else:
            pPr = p._pPr if p._pPr is not None else p.get_or_add_pPr()
            buChar = pPr.makeelement(qn('a:buChar'), {'char': '•'})
            buFont = pPr.makeelement(qn('a:buFont'), {'typeface': 'Arial'})
            buClr = pPr.makeelement(qn('a:buClr'))
            srgb = buClr.makeelement(qn('a:srgbClr'), {'val': '%02X%02X%02X' % (bullet_color[0], bullet_color[1], bullet_color[2])})
            buClr.append(srgb)
            pPr.append(buClr)
            pPr.append(buFont)
            pPr.append(buChar)
            pPr.set('marL', '228600')
            pPr.set('indent', '-228600')
            r = p.add_run()
            r.text = item
            r.font.size = Pt(size)
            r.font.name = font
            r.font.color.rgb = color
    return tb


def rect(slide, x, y, w, h, color, line=False, shadow=False, round_=False):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if round_ else MSO_SHAPE.RECTANGLE
    sh = slide.shapes.add_shape(shape_type, x, y, w, h)
    if round_:
        try:
            sh.adjustments[0] = 0.06
        except Exception:
            pass
    sh.fill.solid()
    sh.fill.fore_color.rgb = color
    if line:
        sh.line.color.rgb = line
        sh.line.width = Pt(0.75)
    else:
        sh.line.fill.background()
    sh.shadow.inherit = False
    return sh


def circle(slide, x, y, d, color, line_color=None):
    sh = slide.shapes.add_shape(MSO_SHAPE.OVAL, x, y, d, d)
    sh.fill.solid()
    sh.fill.fore_color.rgb = color
    if line_color:
        sh.line.color.rgb = line_color
        sh.line.width = Pt(1.25)
    else:
        sh.line.fill.background()
    sh.shadow.inherit = False
    return sh


def page_number(slide, n):
    textbox(slide, SW - Inches(0.9), SH - Inches(0.45), Inches(0.6), Inches(0.3),
            str(n), size=10, color=GREY, align=PP_ALIGN.RIGHT, font=BODY_FONT)


def kicker(slide, text, x=Inches(0.6), y=Inches(0.45)):
    textbox(slide, x, y, Inches(6), Inches(0.35), text.upper(), size=12, color=TEAL,
            bold=True, font=BODY_FONT)


def slide_title(slide, text, x=Inches(0.6), y=Inches(0.75), w=Inches(12.1), size=30):
    textbox(slide, x, y, w, Inches(0.8), text, size=size, color=NAVY, bold=True, font=HEAD_FONT)


def content_header(slide, kick, title, n):
    fill_bg(slide, WHITE)
    kicker(slide, kick)
    slide_title(slide, title)
    page_number(slide, n)


def add_picture_fit(slide, path, x, y, max_w, max_h):
    from PIL import Image
    with Image.open(path) as im:
        iw, ih = im.size
    ar = iw / ih
    box_ar = max_w / max_h
    if ar > box_ar:
        w = max_w
        h = int(max_w / ar)
    else:
        h = max_h
        w = int(max_h * ar)
    px = x + (max_w - w) // 2
    py = y + (max_h - h) // 2
    slide.shapes.add_picture(path, px, py, width=w, height=h)


def style_chart_text(chart, color=INK, size=11, font=BODY_FONT):
    try:
        chart.category_axis.tick_labels.font.size = Pt(size)
        chart.category_axis.tick_labels.font.color.rgb = color
        chart.category_axis.tick_labels.font.name = font
    except Exception:
        pass
    try:
        chart.value_axis.tick_labels.font.size = Pt(size)
        chart.value_axis.tick_labels.font.color.rgb = color
        chart.value_axis.tick_labels.font.name = font
    except Exception:
        pass

# ================================================================= SLIDE 1 — TITLE
s = add_slide()
fill_bg(s, NAVY)
circle(s, Inches(10.6), Inches(0.9), Inches(2.6), RGBColor(0x1E, 0x30, 0x4D))
circle(s, Inches(11.6), Inches(4.6), Inches(1.6), RGBColor(0x1E, 0x30, 0x4D))
textbox(s, Inches(0.9), Inches(1.9), Inches(8), Inches(0.4), "FINAL REVIEW  \u00b7  SWE3004", size=14,
        color=AMBER, bold=True, font=BODY_FONT)
textbox(s, Inches(0.9), Inches(2.35), Inches(10.8), Inches(1.9),
        "NEUROVOICE", size=58, color=WHITE, bold=True, font=HEAD_FONT)
textbox(s, Inches(0.9), Inches(3.55), Inches(10.6), Inches(1.0),
        "An AI-Powered Intelligent Framework for Parkinson's Disease\nDetection Using Voice Signals",
        size=20, color=RGBColor(0xCF, 0xDC, 0xEA), font=BODY_FONT, line_spacing=1.2)
textbox(s, Inches(0.9), Inches(5.2), Inches(8), Inches(0.4), "ASHISH A   \u00b7   22MIS0190", size=15,
        color=WHITE, bold=True, font=BODY_FONT)
textbox(s, Inches(0.9), Inches(5.6), Inches(8), Inches(0.4),
        "Guide: Dr. Uma K., School of Computer Science Engineering and Information Systems",
        size=12, color=RGBColor(0xA9, 0xB7, 0xC9), font=BODY_FONT)
textbox(s, Inches(0.9), Inches(5.95), Inches(8), Inches(0.4),
        "Department of Software and Systems Engineering, VIT Vellore", size=12,
        color=RGBColor(0xA9, 0xB7, 0xC9), font=BODY_FONT)

# ================================================================= SLIDE 2 — AGENDA
s = add_slide()
fill_bg(s, WHITE)
kicker(s, "Agenda")
slide_title(s, "What We'll Cover")
page_number(s, 2)
agenda = [
    ("01", "Problem, Motivation & Objectives"),
    ("02", "Key Terminology & Dataset"),
    ("03", "System Design & Methodology"),
    ("04", "Evaluation Protocol & Metrics"),
    ("05", "Results: Baseline & Extended Campaign"),
    ("06", "Explainability & the Web Application"),
    ("07", "Limitations, Conclusion & Contributions"),
]
y = Inches(1.9)
for num, label in agenda:
    circle(s, Inches(0.7), y, Inches(0.55), LT_BG, line_color=TEAL)
    textbox(s, Inches(0.7), y, Inches(0.55), Inches(0.55), num, size=14, color=TEAL, bold=True,
            align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, font=BODY_FONT)
    textbox(s, Inches(1.55), y + Inches(0.07), Inches(9), Inches(0.5), label, size=17, color=INK,
            bold=True, font=BODY_FONT, anchor=MSO_ANCHOR.MIDDLE)
    y += Inches(0.68)

# ================================================================= SLIDE 3 — PROBLEM STATEMENT
s = add_slide()
content_header(s, "The Problem", "Why Voice, Why This Matters", 3)
bullets(s, Inches(0.6), Inches(1.9), Inches(6.9), Inches(4.5), [
    ("Parkinson's Disease (PD): ", "a progressive neurological disorder caused by the "
     "loss of dopamine-producing neurons, producing both motor symptoms (tremor, rigidity, "
     "slowed movement) and non-motor symptoms."),
    ("An early, overlooked signal: ", "up to 90% of people with Parkinson's eventually "
     "develop a measurable speech impairment \u2014 reduced loudness, flattened pitch, a "
     "breathy or strained voice \u2014 often before a formal motor diagnosis."),
    ("The opportunity: ", "a short sustained-vowel recording can be captured with an "
     "ordinary microphone, making voice an attractive, low-cost, non-invasive screening signal."),
    ("The real problem this project targets: ", "published voice-based detectors often "
     "report high accuracy without disclosing whether their evaluation protocol actually "
     "prevents the model from memorizing who a speaker is."),
], size=15, space_after=16)
rect(s, Inches(8.0), Inches(1.9), Inches(4.75), Inches(4.5), LT_BG, round_=True)
textbox(s, Inches(8.3), Inches(2.15), Inches(4.2), Inches(0.4), "WHY VOICE WORKS", size=12,
        color=TEAL, bold=True, font=BODY_FONT)
textbox(s, Inches(8.3), Inches(2.55), Inches(4.2), Inches(1.0), "90%", size=58, color=NAVY,
        bold=True, font=HEAD_FONT, line_spacing=1.0)
textbox(s, Inches(8.3), Inches(3.65), Inches(4.2), Inches(0.75),
        "of PD patients develop a measurable speech change", size=15.5, color=NAVY, bold=True,
        font=BODY_FONT, line_spacing=1.15)
textbox(s, Inches(8.3), Inches(4.65), Inches(4.2), Inches(1.6),
        "A voice recording costs nothing to capture, needs no clinic visit, and can be "
        "screened in seconds \u2014 if the model behind it is evaluated honestly.",
        size=12.5, color=GREY, font=BODY_FONT, line_spacing=1.25)

# ================================================================= SLIDE 4 — MOTIVATION
s = add_slide()
content_header(s, "Motivation", "Two Reasons This Project Exists", 4)
cards = [
    ("Clinical", "A non-invasive, low-cost screening signal can prompt earlier referral for "
     "clinical assessment \u2014 and a repeatable acoustic measure can help track how a "
     "person's symptoms change over time, not just answer yes/no once."),
    ("Methodological", "Many published voice-PD studies evaluate on a split that doesn't "
     "keep a subject's recordings together, which can silently inflate accuracy. This "
     "project treats evaluation discipline as the main contribution, not an afterthought."),
]
x = Inches(0.6)
for title, body in cards:
    rect(s, x, Inches(1.95), Inches(5.95), Inches(4.3), LT_BG, round_=True)
    circle(s, x + Inches(0.4), Inches(2.35), Inches(0.6), TEAL)
    textbox(s, x + Inches(0.4), Inches(2.35), Inches(0.6), Inches(0.6), title[0], size=20, color=WHITE,
            bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, font=BODY_FONT)
    textbox(s, x + Inches(1.2), Inches(2.4), Inches(4.4), Inches(0.5), title, size=19, color=NAVY,
            bold=True, font=HEAD_FONT, anchor=MSO_ANCHOR.MIDDLE)
    textbox(s, x + Inches(0.4), Inches(3.2), Inches(5.2), Inches(2.85), body, size=14, color=INK,
            font=BODY_FONT, line_spacing=1.3)
    x += Inches(6.35)

# ================================================================= SLIDE 5 — OBJECTIVES
s = add_slide()
content_header(s, "Project Goals", "Five Objectives", 5)
goals = [
    "Classify a voice recording as Parkinson's or Healthy using a stacking ensemble, "
    "comparing feature selection across three methods instead of assuming one.",
    "Validate every result under subject-grouped nested cross-validation, so accuracy "
    "reflects performance on truly unseen people, not unseen recordings of seen people.",
    "Explain every prediction with SHAP, translated into a plain-language sentence.",
    "Test, with full nested verification, whether plausible improvements — alternative "
    "algorithms, deeper search, engineered features — actually beat the baseline.",
    "Deliver a working web application so the validated model is something people can "
    "actually use, not a result trapped in a notebook.",
]
y = Inches(1.95)
for i, g in enumerate(goals, start=1):
    circle(s, Inches(0.6), y, Inches(0.5), TEAL if i != 2 else AMBER)
    textbox(s, Inches(0.6), y, Inches(0.5), Inches(0.5), str(i), size=16, color=WHITE, bold=True,
            align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, font=BODY_FONT)
    textbox(s, Inches(1.35), y - Inches(0.02), Inches(11.3), Inches(0.85), g, size=14.5, color=INK,
            font=BODY_FONT, line_spacing=1.15, anchor=MSO_ANCHOR.TOP)
    y += Inches(1.0)

# ================================================================= SLIDE 6 — DEFINITIONS I
s = add_slide()
content_header(s, "Key Terminology - Part 1", "Clinical & Acoustic Definitions", 6)
defs = [
    ("Parkinson's Disease (PD)", "A progressive neurological disorder caused by loss of "
     "dopamine-producing neurons, producing motor symptoms (tremor, rigidity, slowed "
     "movement) and non-motor symptoms, including speech changes."),
    ("Acoustic Biomarker", "A measurable property of a voice recording — such as jitter, "
     "shimmer, or an MFCC coefficient — that correlates with an underlying physiological "
     "condition and can be computed automatically from audio."),
    ("Jitter / Shimmer", "Jitter is cycle-to-cycle variation in a voice's fundamental "
     "frequency (pitch instability). Shimmer is cycle-to-cycle variation in amplitude "
     "(loudness instability). Both tend to rise in Parkinsonian speech."),
    ("Sustained Vowel Phonation", "A recording of a person holding a single vowel sound "
     "steady in pitch and loudness, the standard task used to extract acoustic features "
     "in this project's dataset."),
]
y = Inches(1.95)
for term, body in defs:
    rect(s, Inches(0.6), y, Inches(12.1), Inches(1.12), LT_BG, round_=True)
    circle(s, Inches(0.9), y + Inches(0.28), Inches(0.56), TEAL)
    textbox(s, Inches(0.9), y + Inches(0.28), Inches(0.56), Inches(0.56), term[0], size=16,
            color=WHITE, bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, font=BODY_FONT)
    textbox(s, Inches(1.65), y + Inches(0.1), Inches(2.6), Inches(0.9), term, size=13.5, color=NAVY,
            bold=True, font=BODY_FONT, anchor=MSO_ANCHOR.MIDDLE, line_spacing=1.05)
    textbox(s, Inches(4.45), y + Inches(0.1), Inches(8.0), Inches(0.9), body, size=12.5, color=INK,
            font=BODY_FONT, anchor=MSO_ANCHOR.MIDDLE, line_spacing=1.15)
    y += Inches(1.27)

# ================================================================= SLIDE 7 — DATASET
s = add_slide()
content_header(s, "The Dataset", "Sakar et al. (2019), UCI Machine Learning Repository", 7)
stats = [("756", "Voice Recordings"), ("252", "Subjects"), ("753", "Acoustic Features"), ("3", "Recordings / Subject")]
x = Inches(0.6)
for num, label in stats:
    rect(s, x, Inches(1.95), Inches(2.85), Inches(1.7), NAVY, round_=True)
    textbox(s, x, Inches(2.1), Inches(2.85), Inches(0.9), num, size=34, color=AMBER, bold=True,
            align=PP_ALIGN.CENTER, font=HEAD_FONT)
    textbox(s, x, Inches(2.95), Inches(2.85), Inches(0.5), label, size=12, color=WHITE,
            align=PP_ALIGN.CENTER, font=BODY_FONT)
    x += Inches(3.07)
bullets(s, Inches(0.6), Inches(4.05), Inches(12.1), Inches(2.9), [
    "Each subject contributes three sustained-vowel recordings, processed into 753 "
    "pre-extracted features: MFCCs, Tunable-Q Wavelet Transform (TQWT) measures, jitter, "
    "shimmer, and nonlinear dynamics measures (RPDE, DFA, PPE).",
    "Binary target: Healthy vs. Parkinson's, label assigned by the original clinical "
    "data collectors — not a severity score.",
    "Roughly a 3-to-1 class imbalance toward Parkinson's recordings, a factor that shapes "
    "the specificity results discussed later.",
], size=14, space_after=12)

# ================================================================= SLIDE 8 — DEFINITIONS II
s = add_slide()
content_header(s, "Key Terminology - Part 2", "The Core Evaluation Discipline", 8)
rect(s, Inches(0.6), Inches(1.95), Inches(5.95), Inches(4.3), LT_BG, round_=True)
circle(s, Inches(1.0), Inches(2.35), Inches(0.6), TEAL)
textbox(s, Inches(1.0), Inches(2.35), Inches(0.6), Inches(0.6), "S", size=20, color=WHITE, bold=True,
        align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, font=BODY_FONT)
textbox(s, Inches(1.8), Inches(2.4), Inches(4.5), Inches(0.5), "Subject-Grouped Split", size=17,
        color=NAVY, bold=True, font=HEAD_FONT, anchor=MSO_ANCHOR.MIDDLE)
textbox(s, Inches(1.0), Inches(3.2), Inches(5.2), Inches(2.85),
        "A train/test split that keeps every recording from one subject entirely on one "
        "side of the split — never letting a person's recordings appear on both sides "
        "at once. This is what stops a model from learning to recognize a voice instead "
        "of the disease.", size=14, color=INK, font=BODY_FONT, line_spacing=1.3)
rect(s, Inches(6.75), Inches(1.95), Inches(5.95), Inches(4.3), LT_BG, round_=True)
circle(s, Inches(7.15), Inches(2.35), Inches(0.6), RED)
textbox(s, Inches(7.15), Inches(2.35), Inches(0.6), Inches(0.6), "L", size=20, color=WHITE, bold=True,
        align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, font=BODY_FONT)
textbox(s, Inches(7.95), Inches(2.4), Inches(4.5), Inches(0.5), "Data Leakage", size=17,
        color=NAVY, bold=True, font=HEAD_FONT, anchor=MSO_ANCHOR.MIDDLE)
textbox(s, Inches(7.15), Inches(3.2), Inches(5.2), Inches(2.85),
        "Any way information from outside the intended training data improperly informs "
        "the model, inflating apparent performance. Here: near-identical recordings of the "
        "same subject landing on both sides of a split, letting the model partly recognize "
        "a person it has already partly seen.", size=14, color=INK, font=BODY_FONT, line_spacing=1.3)

# ================================================================= SLIDE 9 — DEFINITIONS III (CV)
s = add_slide()
content_header(s, "Key Terminology - Part 3", "Cross-Validation & Nested Cross-Validation", 9)
textbox(s, Inches(0.6), Inches(1.95), Inches(12.1), Inches(0.6),
        "Cross-Validation (CV): repeatedly splitting data into folds, training on some and "
        "testing on the rest, then averaging results — a more honest estimate than one split.",
        size=14, color=INK, font=BODY_FONT, line_spacing=1.2)
textbox(s, Inches(0.6), Inches(2.75), Inches(12.1), Inches(0.5),
        "Nested CV used in this project — two loops, so the same data never both tunes and evaluates a model:",
        size=14, color=NAVY, bold=True, font=BODY_FONT)
rect(s, Inches(0.6), Inches(3.4), Inches(5.95), Inches(2.7), LT_BG, round_=True)
textbox(s, Inches(0.95), Inches(3.65), Inches(5.3), Inches(0.5), "Outer Loop — 5 folds", size=15,
        color=TEAL, bold=True, font=BODY_FONT)
textbox(s, Inches(0.95), Inches(4.15), Inches(5.3), Inches(1.8),
        "Produces the honest performance estimate reported throughout this review "
        "(mean plus/minus standard deviation across folds). Each fold's test subjects are "
        "never touched during that fold's training or tuning.", size=13, color=INK, font=BODY_FONT, line_spacing=1.25)
rect(s, Inches(6.75), Inches(3.4), Inches(5.95), Inches(2.7), LT_BG, round_=True)
textbox(s, Inches(7.1), Inches(3.65), Inches(5.3), Inches(0.5), "Inner Loop — 3 folds", size=15,
        color=TEAL, bold=True, font=BODY_FONT)
textbox(s, Inches(7.1), Inches(4.15), Inches(5.3), Inches(1.8),
        "Drives hyperparameter search strictly inside each outer training partition, "
        "never touching that fold's held-out test subjects — preventing tuning-time "
        "leakage into the reported number.", size=13, color=INK, font=BODY_FONT, line_spacing=1.25)

# ================================================================= SLIDE 10 — ARCHITECTURE
s = add_slide()
content_header(s, "System Design", "System Architecture", 10)
bullets(s, Inches(0.6), Inches(1.95), Inches(6.5), Inches(5.1), [
    ("Input: ", "a dataset sample, manual entry, or live-microphone recording enters the "
     "same leakage-safe preprocessing stage."),
    ("Feature selection: ", "compared, not assumed -- Chi2 vs. ANOVA vs. mRMR, swept "
     "across k, chosen per base learner."),
    ("Six base learners: ", "each independently tuned inside the inner 3-fold GroupKFold, "
     "feeding the stacking meta-learner."),
    ("Stacking ensemble: ", "a logistic-regression meta-learner trained only on "
     "out-of-fold base-learner predictions."),
    ("Nested cross-validation: ", "wraps the whole pipeline, producing the honest, "
     "fold-averaged accuracy reported throughout this review."),
    ("Output: ", "a class label, PD probability, and a plain-language SHAP explanation, "
     "served through the FastAPI backend."),
], size=13.5, space_after=14)
add_picture_fit(s, IMG("doc_build/architecture_clean.png"), Inches(7.35), Inches(1.75), Inches(5.4), Inches(5.5))

# ================================================================= SLIDE 11 — PREPROCESSING
s = add_slide()
content_header(s, "System Design", "Leakage-Safe Preprocessing Pipeline", 11)
steps = [
    ("1", "Clean", "Missing values and duplicate rows are checked and removed; the "
     "subject-ID column is dropped from model inputs (grouping only, not a feature)."),
    ("2", "Split", "GroupKFold / GroupShuffleSplit keyed on subject ID — a subject's "
     "three recordings always move together, verified empirically on every fold."),
    ("3", "Scale", "Standardization is fit on the training fold only and applied to the "
     "test fold — never the reverse."),
    ("4", "Select", "Chi-squared, ANOVA F-test, and mRMR are each swept inside every "
     "outer training fold — never fit on the full dataset first."),
]
x = Inches(0.6)
for num, title, body in steps:
    rect(s, x, Inches(2.0), Inches(2.85), Inches(4.2), WHITE, line=RGBColor(0xDD, 0xE3, 0xEA), round_=True)
    circle(s, x + Inches(0.25), Inches(2.3), Inches(0.55), TEAL)
    textbox(s, x + Inches(0.25), Inches(2.3), Inches(0.55), Inches(0.55), num, size=16, color=WHITE,
            bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, font=BODY_FONT)
    textbox(s, x + Inches(0.25), Inches(3.05), Inches(2.4), Inches(0.5), title, size=16, color=NAVY,
            bold=True, font=HEAD_FONT)
    textbox(s, x + Inches(0.25), Inches(3.6), Inches(2.4), Inches(2.4), body, size=11.5, color=INK,
            font=BODY_FONT, line_spacing=1.2)
    x += Inches(3.08)

# ================================================================= SLIDE 12 — FEATURE SELECTION
s = add_slide()
content_header(s, "Methodology", "Feature Selection — Three Methods Compared", 12)
defs = [
    ("Chi-Squared Test", "Ranks each feature by its statistical dependence on the class "
     "label, treated independently of every other feature."),
    ("ANOVA F-test", "Ranks each feature by how well it separates the two classes by "
     "variance — also an independent, per-feature ranking."),
    ("mRMR (Minimum Redundancy Maximum Relevance)", "Selects features that are both "
     "relevant to the target and non-redundant with features already chosen — actively "
     "penalizing near-duplicate measurements."),
]
y = Inches(1.95)
for term, body in defs:
    rect(s, Inches(0.6), y, Inches(12.1), Inches(1.15), LT_BG, round_=True)
    circle(s, Inches(0.9), y + Inches(0.3), Inches(0.56), AMBER)
    textbox(s, Inches(0.9), y + Inches(0.3), Inches(0.56), Inches(0.56), term[0].upper(), size=16,
            color=WHITE, bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, font=BODY_FONT)
    textbox(s, Inches(1.65), y + Inches(0.12), Inches(3.4), Inches(0.9), term, size=13.5, color=NAVY,
            bold=True, font=BODY_FONT, anchor=MSO_ANCHOR.MIDDLE, line_spacing=1.05)
    textbox(s, Inches(5.25), y + Inches(0.12), Inches(7.2), Inches(0.9), body, size=12.5, color=INK,
            font=BODY_FONT, anchor=MSO_ANCHOR.MIDDLE, line_spacing=1.15)
    y += Inches(1.3)
textbox(s, Inches(0.6), y + Inches(0.1), Inches(12.1), Inches(0.6),
        "Finding: mRMR wins for five of six base learners, swept across k = 5 to 400 per fold.",
        size=13.5, color=TEAL, bold=True, font=BODY_FONT)

# ================================================================= SLIDE 13 — BASE LEARNERS
s = add_slide()
content_header(s, "Methodology", "Six Base Learners", 13)
models = [
    ("KNN", "Classifies a point by majority vote among its nearest neighbors in feature space."),
    ("Decision Tree", "Learns a sequence of if/else feature-value splits ending in a class label."),
    ("Logistic Regression", "A linear model estimating class probability via a weighted sum of features."),
    ("SVM", "Finds the maximum-margin boundary separating classes, kernelized for nonlinearity."),
    ("Gradient Boosting", "Builds trees sequentially, each one correcting the previous ensemble's errors."),
    ("Bagged ANN", "Multiple neural networks trained on resampled data, averaged to reduce variance."),
]
cols, rows = 3, 2
cw, ch = Inches(3.95), Inches(1.95)
gx, gy = Inches(0.6), Inches(1.95)
for i, (name, body) in enumerate(models):
    col, row = i % cols, i // cols
    x = gx + col * (cw + Inches(0.15))
    y = gy + row * (ch + Inches(0.2))
    rect(s, x, y, cw, ch, WHITE, line=RGBColor(0xDD, 0xE3, 0xEA), round_=True)
    circle(s, x + Inches(0.25), y + Inches(0.25), Inches(0.4), TEAL)
    textbox(s, x + Inches(0.25), y + Inches(0.25), Inches(0.4), Inches(0.4), name[0], size=14,
            color=WHITE, bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, font=BODY_FONT)
    textbox(s, x + Inches(0.8), y + Inches(0.22), cw - Inches(1.0), Inches(0.5), name, size=14.5,
            color=NAVY, bold=True, font=BODY_FONT, anchor=MSO_ANCHOR.MIDDLE)
    textbox(s, x + Inches(0.25), y + Inches(0.8), cw - Inches(0.5), Inches(1.0), body, size=11,
            color=INK, font=BODY_FONT, line_spacing=1.15)

# ================================================================= SLIDE 14 — DEFINITIONS IV (STACKING)
s = add_slide()
content_header(s, "Key Terminology - Part 4", "Stacking Ensemble", 14)
textbox(s, Inches(0.6), Inches(1.95), Inches(12.1), Inches(0.9),
        "A stacking ensemble combines several base learners' predictions as inputs to a "
        "second model (the meta-learner), which learns how to best combine them — "
        "rather than picking one \"winning\" algorithm.", size=15, color=INK, font=BODY_FONT,
        line_spacing=1.25)
bx = Inches(0.6)
labels = [("Base Learner 1..6", "KNN, Tree, LogReg,\nSVM, GBoost, Bagged ANN"),
          ("Out-of-Fold Predictions", "Each base learner's\nprediction on held-out folds"),
          ("Meta-Learner", "Logistic Regression\nlearns the best combination")]
for i, (title, body) in enumerate(labels):
    rect(s, bx, Inches(3.15), Inches(3.75), Inches(2.6), LT_BG if i != 2 else NAVY, round_=True)
    tcol = INK if i != 2 else WHITE
    tcol2 = GREY if i != 2 else RGBColor(0xCF, 0xDC, 0xEA)
    textbox(s, bx + Inches(0.3), Inches(3.45), Inches(3.15), Inches(0.5), title, size=14.5,
            color=NAVY if i != 2 else AMBER, bold=True, font=BODY_FONT)
    textbox(s, bx + Inches(0.3), Inches(4.0), Inches(3.15), Inches(1.5), body, size=12, color=tcol,
            font=BODY_FONT, line_spacing=1.2)
    if i < 2:
        textbox(s, bx + Inches(3.78), Inches(4.2), Inches(0.5), Inches(0.6), "→", size=28,
                color=TEAL, bold=True, align=PP_ALIGN.CENTER, font=BODY_FONT)
    bx += Inches(4.22)
textbox(s, Inches(0.6), Inches(6.0), Inches(12.1), Inches(0.9),
        "Trained only on out-of-fold predictions, never on predictions a base learner made on data "
        "it was fit on — the same leakage discipline applied at every other stage of this project.",
        size=12.5, color=GREY, italic=True, font=BODY_FONT, line_spacing=1.2)

# ================================================================= SLIDE 15 — METRICS
s = add_slide()
content_header(s, "Methodology", "Evaluation Metrics, Clearly Defined", 15)
metrics = [
    ("Accuracy", "(TP+TN) / Total", "Fraction of all predictions that were correct."),
    ("Precision", "TP / (TP+FP)", "Of everything predicted Parkinson's, how much really was."),
    ("Recall (Sensitivity)", "TP / (TP+FN)", "Of everyone who actually has Parkinson's, how many were caught."),
    ("Specificity", "TN / (TN+FP)", "Of everyone actually healthy, how many were correctly cleared."),
    ("F1-Score", "2·P·R / (P+R)", "The harmonic mean of precision and recall, in one number."),
]
y = Inches(1.95)
for name, formula, body in metrics:
    rect(s, Inches(0.6), y, Inches(12.1), Inches(0.92), WHITE, line=RGBColor(0xDD, 0xE3, 0xEA), round_=True)
    textbox(s, Inches(0.9), y, Inches(2.9), Inches(0.92), name, size=14, color=NAVY, bold=True,
            font=BODY_FONT, anchor=MSO_ANCHOR.MIDDLE)
    rect(s, Inches(3.85), y + Inches(0.18), Inches(2.4), Inches(0.56), LT_BG, round_=True)
    textbox(s, Inches(3.85), y + Inches(0.18), Inches(2.4), Inches(0.56), formula, size=13,
            color=TEAL, bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, font=BODY_FONT)
    textbox(s, Inches(6.55), y, Inches(6.0), Inches(0.92), body, size=12, color=INK, font=BODY_FONT,
            anchor=MSO_ANCHOR.MIDDLE, line_spacing=1.15)
    y += Inches(1.02)

# ================================================================= SLIDE 16 — BASELINE RESULTS
s = add_slide()
content_header(s, "Results", "Baseline: The Deployed Stacking Ensemble", 16)
stats = [("85.82%", "Accuracy", "± 3.79%"), ("90.92%", "F1-Score", "± 2.49%")]
x = Inches(0.6)
for num, label, sub in stats:
    rect(s, x, Inches(1.95), Inches(2.9), Inches(1.9), NAVY, round_=True)
    textbox(s, x, Inches(2.05), Inches(2.9), Inches(0.8), num, size=30, color=AMBER, bold=True,
            align=PP_ALIGN.CENTER, font=HEAD_FONT)
    textbox(s, x, Inches(2.75), Inches(2.9), Inches(0.4), label, size=13, color=WHITE,
            align=PP_ALIGN.CENTER, font=BODY_FONT, bold=True)
    textbox(s, x, Inches(3.1), Inches(2.9), Inches(0.4), sub + " across 5 outer folds", size=10,
            color=RGBColor(0xA9, 0xB7, 0xC9), align=PP_ALIGN.CENTER, font=BODY_FONT)
    x += Inches(3.1)
textbox(s, Inches(0.6), Inches(4.1), Inches(3.0), Inches(2.2),
        "Evaluated under full 5-fold subject-grouped nested cross-validation — every fold's "
        "standard deviation reported openly rather than hidden behind a single number.",
        size=12.5, color=INK, font=BODY_FONT, line_spacing=1.25)
add_picture_fit(s, IMG("results/nested_cv_comparison_k150.png"), Inches(4.0), Inches(4.0), Inches(8.7), Inches(3.2))

# ================================================================= SLIDE 17 — RIGOR CAMPAIGN
s = add_slide()
content_header(s, "Results", "The Extended Rigor Campaign", 17)
rect(s, Inches(0.6), Inches(1.95), Inches(12.1), Inches(1.15), LT_BG, round_=True)
textbox(s, Inches(0.95), Inches(2.08), Inches(11.4), Inches(0.4), "Quick-Check-Then-Verify Discipline",
        size=15, color=NAVY, bold=True, font=BODY_FONT)
textbox(s, Inches(0.95), Inches(2.5), Inches(11.4), Inches(0.55),
        "Every candidate improvement is screened with a cheap single-split check first, then "
        "only trusted after passing full nested-CV verification — a win on one split is a "
        "hypothesis, never a result.", size=12.5, color=INK, font=BODY_FONT, line_spacing=1.2)
stats2 = [("26", "Candidates Tested", TEAL), ("2", "Verified Gains", GREEN), ("24", "Honestly Rejected", RED)]
x = Inches(0.6)
for num, label, col in stats2:
    rect(s, x, Inches(3.4), Inches(3.9), Inches(1.5), WHITE, line=RGBColor(0xDD, 0xE3, 0xEA), round_=True)
    textbox(s, x, Inches(3.5), Inches(3.9), Inches(0.8), num, size=36, color=col, bold=True,
            align=PP_ALIGN.CENTER, font=HEAD_FONT)
    textbox(s, x, Inches(4.3), Inches(3.9), Inches(0.5), label, size=12.5, color=INK,
            align=PP_ALIGN.CENTER, font=BODY_FONT, bold=True)
    x += Inches(4.1)
bullets(s, Inches(0.6), Inches(5.15), Inches(12.1), Inches(1.6), [
    "Candidates spanned: 4 alternative algorithms, 2 deep architectures (TabNet, "
    "FT-Transformer), 2 hyperparameter-search strategies, 41 engineered features, 2 "
    "replicated published models, and a 2-dataset compatibility check.",
], size=12.5, space_after=0)

# ================================================================= SLIDE 18 — ALT ALGORITHMS
s = add_slide()
content_header(s, "Results", "What Didn't Work — and Why That's Useful", 18)
rows = [
    ("LightGBM / CatBoost / ExtraTrees / AdaBoost swaps", "82.4% - 85.6%", "Rejected"),
    ("TabNet / FT-Transformer (deep tabular)", "80.4% - 85.0%", "Rejected"),
    ("Deep hyperparameter tuning (2 search methods)", "86.3% (both)", "Rejected"),
    ("Widened search, all 5 base learners", "84.97%", "Rejected"),
    ("41 engineered acoustic features", "86.27%", "Not pursued"),
    ("PCA-SVM / SAE-SVM paper replication", "76.8% - 83.7%", "Rejected"),
]
y = Inches(2.0)
rect(s, Inches(0.6), y, Inches(12.1), Inches(0.5), NAVY)
textbox(s, Inches(0.9), y, Inches(7.5), Inches(0.5), "Candidate", size=12.5, color=WHITE, bold=True,
        font=BODY_FONT, anchor=MSO_ANCHOR.MIDDLE)
textbox(s, Inches(8.5), y, Inches(2.1), Inches(0.5), "Accuracy", size=12.5, color=WHITE, bold=True,
        font=BODY_FONT, anchor=MSO_ANCHOR.MIDDLE, align=PP_ALIGN.CENTER)
textbox(s, Inches(10.6), y, Inches(2.0), Inches(0.5), "Outcome", size=12.5, color=WHITE, bold=True,
        font=BODY_FONT, anchor=MSO_ANCHOR.MIDDLE, align=PP_ALIGN.CENTER)
y += Inches(0.5)
for i, (name, acc, status) in enumerate(rows):
    rowcol = WHITE if i % 2 == 0 else LT_BG
    rect(s, Inches(0.6), y, Inches(12.1), Inches(0.58), rowcol)
    textbox(s, Inches(0.9), y, Inches(7.5), Inches(0.58), name, size=12, color=INK, font=BODY_FONT,
            anchor=MSO_ANCHOR.MIDDLE)
    textbox(s, Inches(8.5), y, Inches(2.1), Inches(0.58), acc, size=12, color=INK, font=BODY_FONT,
            anchor=MSO_ANCHOR.MIDDLE, align=PP_ALIGN.CENTER)
    textbox(s, Inches(10.6), y, Inches(2.0), Inches(0.58), status, size=12, color=RED, bold=True,
            font=BODY_FONT, anchor=MSO_ANCHOR.MIDDLE, align=PP_ALIGN.CENTER)
    y += Inches(0.58)
textbox(s, Inches(0.6), y + Inches(0.15), Inches(12.1), Inches(0.5),
        "Baseline: 85.82% accuracy / 90.92% F1 — none of the above beat it under honest nested CV.",
        size=12.5, color=TEAL, bold=True, font=BODY_FONT)

# ================================================================= SLIDE 19 — SUBJECT-LEVEL AGGREGATION
s = add_slide()
content_header(s, "Results", "The One Verified Win: Subject-Level Aggregation", 19)
rect(s, Inches(0.6), Inches(1.9), Inches(5.6), Inches(1.5), LT_BG, round_=True)
textbox(s, Inches(0.9), Inches(2.02), Inches(5.0), Inches(0.4), "Definition", size=12.5, color=TEAL,
        bold=True, font=BODY_FONT)
textbox(s, Inches(0.9), Inches(2.42), Inches(5.0), Inches(0.9),
        "Averaging a subject's three recordings into one prediction, instead of scoring each "
        "recording independently.", size=12.5, color=INK, font=BODY_FONT, line_spacing=1.2)
cd = CategoryChartData()
cd.categories = ["Recording-Level\n(Baseline)", "Subject-Level\n(Aggregated)"]
cd.add_series("Accuracy", (85.82, 88.48))
gframe = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.6), Inches(3.55), Inches(5.6),
                             Inches(3.55), cd)
chart = gframe.chart
chart.has_legend = False
chart.has_title = False
plot = chart.plots[0]
plot.has_data_labels = True
plot.data_labels.number_format = '0.00"%"'
plot.data_labels.number_format_is_linked = False
plot.data_labels.font.size = Pt(13)
plot.data_labels.font.bold = True
plot.data_labels.font.color.rgb = NAVY
series = plot.series[0]
series.format.fill.solid()
series.format.fill.fore_color.rgb = TEAL
pts = series.points
pts[1].format.fill.solid()
pts[1].format.fill.fore_color.rgb = AMBER
chart.value_axis.minimum_scale = 80
chart.value_axis.maximum_scale = 95
style_chart_text(chart)
add_picture_fit(s, IMG("Review-2-Report-VG/assets/confusion_matrix_real.png"), Inches(6.5), Inches(1.9), Inches(6.2), Inches(4.5))
textbox(s, Inches(6.5), Inches(6.55), Inches(6.2), Inches(0.5),
        "Confusion matrix, 80/20 subject-grouped quick-check split (153 test recordings)",
        size=10.5, color=GREY, italic=True, font=BODY_FONT, align=PP_ALIGN.CENTER)

# ================================================================= SLIDE 20 — EXPLAINABILITY
s = add_slide()
content_header(s, "Explainability", "SHAP — Why the Model Decided What It Decided", 20)
rect(s, Inches(0.6), Inches(1.9), Inches(5.6), Inches(2.1), LT_BG, round_=True)
textbox(s, Inches(0.9), Inches(2.1), Inches(5.0), Inches(0.5), "SHAP", size=15, color=NAVY,
        bold=True, font=HEAD_FONT)
textbox(s, Inches(0.9), Inches(2.6), Inches(5.0), Inches(1.3),
        "SHapley Additive exPlanations: a game-theory-based method that assigns each input "
        "feature a contribution value, showing how much it pushed one specific prediction "
        "toward or away from the predicted class.", size=12.5, color=INK, font=BODY_FONT, line_spacing=1.2)
bullets(s, Inches(0.6), Inches(4.2), Inches(5.6), Inches(2.9), [
    "TreeExplainer for the tree-based base learners, KernelExplainer with a sampled "
    "background for the rest.",
    "Per-feature contributions ranked by magnitude and converted into a plain-language "
    "sentence naming the feature, its value, and its pull toward Parkinson's or Healthy.",
    "Lets a non-technical reader see why a prediction was made, not just the number itself.",
], size=12.5, space_after=12)
add_picture_fit(s, IMG("doc_build/shots/explainability.png"), Inches(6.5), Inches(1.9), Inches(6.2), Inches(5.3))

# ================================================================= SLIDE 21 — WEB APPLICATION
s = add_slide()
content_header(s, "Deployment", "A Working Web Application", 21)
add_picture_fit(s, IMG("Review-2-Report-VG/assets/prediction_screenshot_real.png"), Inches(0.6),
                 Inches(1.9), Inches(12.1), Inches(3.5))
bullets(s, Inches(0.6), Inches(5.55), Inches(12.1), Inches(1.7), [
    "FastAPI backend + browser dashboard — dataset-sample, manual-entry, and "
    "live-microphone prediction modes, plus a plain-language SHAP explanation panel.",
    "The saved ensemble and scaler load once at process startup; a prediction responds "
    "in under a second, with no per-request retraining.",
], size=12.5, space_after=8)

# ================================================================= SLIDE 22 — INDEPENDENT VALIDATION
s = add_slide()
content_header(s, "Results", "Independent Validation of the Approach", 22)
rect(s, Inches(0.6), Inches(1.95), Inches(5.95), Inches(4.3), LT_BG, round_=True)
circle(s, Inches(1.0), Inches(2.35), Inches(0.6), TEAL)
textbox(s, Inches(1.0), Inches(2.35), Inches(0.6), Inches(0.6), "D", size=20, color=WHITE, bold=True,
        align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, font=BODY_FONT)
textbox(s, Inches(1.8), Inches(2.4), Inches(4.5), Inches(0.5), "Dataset Compatibility Check", size=15,
        color=NAVY, bold=True, font=HEAD_FONT, anchor=MSO_ANCHOR.MIDDLE)
textbox(s, Inches(1.0), Inches(3.2), Inches(5.2), Inches(2.85),
        "Two further public datasets (UCI Telemonitoring, UCI-301) were checked, fully "
        "isolated from the production pipeline. UCI-301's naive, non-grouped split gave "
        "62.1% accuracy against 56.7% for an honest subject-grouped split on the identical "
        "model — a 5.4-point inflation from split strategy alone, independently confirming "
        "the same leakage mechanism found with the primary dataset. Neither dataset was integrated.",
        size=12.5, color=INK, font=BODY_FONT, line_spacing=1.25)
rect(s, Inches(6.75), Inches(1.95), Inches(5.95), Inches(4.3), LT_BG, round_=True)
circle(s, Inches(7.15), Inches(2.35), Inches(0.6), AMBER)
textbox(s, Inches(7.15), Inches(2.35), Inches(0.6), Inches(0.6), "P", size=20, color=WHITE, bold=True,
        align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, font=BODY_FONT)
textbox(s, Inches(7.95), Inches(2.4), Inches(4.5), Inches(0.5), "Published-Paper Replication", size=15,
        color=NAVY, bold=True, font=HEAD_FONT, anchor=MSO_ANCHOR.MIDDLE)
textbox(s, Inches(7.15), Inches(3.2), Inches(5.2), Inches(2.85),
        "Hoq, Uddin & Park (2021) report a PCA-SVM pipeline at 88.9% and a stacked-"
        "autoencoder SVM at 93.5%. Both were genuinely rebuilt and tested under this "
        "project's stricter 5-fold subject-grouped protocol: 76.8% to 83.7% F1 across both "
        "versions — neither matched this project's own deployed ensemble once evaluated "
        "the same honest way.", size=12.5, color=INK, font=BODY_FONT, line_spacing=1.25)

# ================================================================= SLIDE 23 — LIMITATIONS
s = add_slide()
content_header(s, "Honest Assessment", "Limitations & Threats to Validity", 23)
bullets(s, Inches(0.6), Inches(1.95), Inches(12.1), Inches(5.0), [
    ("Single-dataset evaluation: ", "every number is measured on the Sakar dataset and "
     "its own held-out folds; an independently collected clinical cohort has not been tested."),
    ("Specificity is the weakest, most variable metric ", "(59.1% recording-level), a direct "
     "consequence of the dataset's roughly 3-to-1 class imbalance, disclosed throughout "
     "rather than hidden in one caveat line."),
    ("Not a diagnostic instrument: ", "this is a screening aid, not validated against a "
     "clinician's assessment — every prediction ships with its probability and a SHAP "
     "explanation rather than a bare label."),
    ("Live-microphone mode uses a smaller feature subset, ", "clearly marked as a "
     "secondary, experimental mode and not the validated 753-feature pipeline."),
    ("26 comparisons share one 5-fold partition of one dataset; ", "small gaps between "
     "near-identical candidates could reflect sampling noise, which is why subject-level "
     "aggregation's consistent 5-for-5 fold-wise win carries more weight than its average alone."),
], size=14, space_after=14)
chips = [("1", "Dataset Evaluated"), ("59.1%", "Specificity (weakest metric)"), ("5-for-5", "Folds Confirming the Win")]
x = Inches(0.6)
for num, label in chips:
    rect(s, x, Inches(6.1), Inches(3.9), Inches(1.0), LT_BG, round_=True)
    textbox(s, x + Inches(0.3), Inches(6.22), Inches(1.8), Inches(0.7), num, size=24, color=TEAL,
            bold=True, font=HEAD_FONT, anchor=MSO_ANCHOR.MIDDLE)
    textbox(s, x + Inches(1.6), Inches(6.22), Inches(2.1), Inches(0.7), label, size=11.5, color=INK,
            font=BODY_FONT, anchor=MSO_ANCHOR.MIDDLE, line_spacing=1.1)
    x += Inches(4.1)

# ================================================================= SLIDE 24 — CONCLUSION
s = add_slide()
content_header(s, "Conclusion", "What This Project Contributes", 24)
bullets(s, Inches(0.6), Inches(1.95), Inches(7.1), Inches(4.9), [
    "A validated Parkinson's voice detector: 85.82% accuracy / 90.92% F1 under full "
    "subject-grouped nested cross-validation, improving to 88.48% / 92.70% with "
    "subject-level aggregation.",
    "A disciplined, 26-candidate search for genuine improvement, with every rejection "
    "reported alongside the two adopted changes — evidence, not just a final number.",
    "A working, explainable, deployed system — FastAPI + browser dashboard, SHAP "
    "explanations, live-microphone mode.",
    "Independent confirmation, on two more datasets and one more published model, "
    "that evaluation discipline is what separates a believable result from an inflated one.",
], size=14.5, space_after=16)
rect(s, Inches(8.1), Inches(1.95), Inches(4.65), Inches(4.9), NAVY, round_=True)
textbox(s, Inches(8.45), Inches(2.25), Inches(4.0), Inches(0.5), "HEADLINE NUMBER", size=12,
        color=AMBER, bold=True, font=BODY_FONT)
textbox(s, Inches(8.45), Inches(2.7), Inches(4.0), Inches(1.1), "88.48%", size=46, color=WHITE,
        bold=True, font=HEAD_FONT)
textbox(s, Inches(8.45), Inches(3.75), Inches(4.0), Inches(0.5), "subject-level accuracy", size=13,
        color=RGBColor(0xCF, 0xDC, 0xEA), font=BODY_FONT)
textbox(s, Inches(8.45), Inches(4.4), Inches(4.0), Inches(2.2),
        "...reached not with a better model, but with a better use of the data's own "
        "structure — the central argument of this report.", size=12.5, italic=True,
        color=RGBColor(0xCF, 0xDC, 0xEA), font=BODY_FONT, line_spacing=1.3)

# ================================================================= SLIDE 25 — THANK YOU
s = add_slide()
fill_bg(s, NAVY)
circle(s, Inches(10.8), Inches(1.3), Inches(2.4), RGBColor(0x1E, 0x30, 0x4D))
circle(s, Inches(0.2), Inches(5.6), Inches(1.7), RGBColor(0x1E, 0x30, 0x4D))
textbox(s, Inches(0.9), Inches(2.9), Inches(10), Inches(1.2), "Thank You", size=50, color=WHITE,
        bold=True, font=HEAD_FONT)
textbox(s, Inches(0.9), Inches(4.0), Inches(10), Inches(0.6), "Questions & Discussion", size=20,
        color=AMBER, font=BODY_FONT)
textbox(s, Inches(0.9), Inches(5.9), Inches(10), Inches(0.4), "ASHISH A  ·  22MIS0190", size=14,
        color=WHITE, bold=True, font=BODY_FONT)
textbox(s, Inches(0.9), Inches(6.3), Inches(10), Inches(0.4),
        "Guide: Dr. Uma K.  ·  NEUROVOICE  ·  SWE3004 Final Review", size=12,
        color=RGBColor(0xA9, 0xB7, 0xC9), font=BODY_FONT)

prs.save("NeuroVoice_Final_Review.pptx")
print("SAVED NeuroVoice_Final_Review.pptx, slides:", len(prs.slides))

