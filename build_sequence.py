"""Generates neurovoice_sequence.excalidraw -- Sequence Diagram for a
prediction request, hand-drawn via Excalidraw's native renderer.
"""
import sys
sys.path.insert(0, ".")
from excalidraw_helpers import rect, text, line, arrow, save, elements

INK = "#1e1e1e"
BLUE = "#1971c2"
GREEN = "#2f9e44"
GREY = "#495057"
RED = "#e03131"

title_y = 20
text(60, title_y, "NeuroVoice -- Sequence Diagram: Prediction Request", font_size=22, color=INK)

participants = [
    ("User", 60, INK),
    ("Frontend\n(Browser)", 280, BLUE),
    ("FastAPI\n/api/predict/sample", 560, BLUE),
    ("Prediction Pipeline\n(Scaler + mRMR Selector)", 880, GREEN),
    ("Stacking Ensemble\n(6 base + LogReg meta)", 1220, GREEN),
    ("SHAP Explainer", 1520, "#e8590c"),
]
box_w = 200
box_y = 70
box_h = 50
lifeline_bottom = 1180

centers = {}
for name, x, color in participants:
    rect(x, box_y, box_w, box_h, stroke=color, stroke_width=2, roughness=1.2,
         label=name, font_size=13, text_color=color, bg="transparent")
    cx = x + box_w / 2
    centers[name.split("\n")[0]] = cx
    line(cx, box_y + box_h, cx, lifeline_bottom, stroke=GREY, stroke_width=1.2,
         roughness=0.8, dashed=True)

U = centers["User"]
FE = centers["Frontend"]
API = centers["FastAPI"]
PIPE = centers["Prediction Pipeline"]
STACK = centers["Stacking Ensemble"]
SHAP = centers["SHAP Explainer"]


def msg(y, x1, x2, label, color=INK, dashed=False, label_above=True):
    arrow(x1, y, x2, y, stroke=color, stroke_width=1.6, roughness=1.2, dashed=dashed)
    ty = y - 20 if label_above else y + 6
    mx = min(x1, x2) + abs(x2 - x1) / 2
    text(mx, ty, label, font_size=12, color=color, align="center", width=abs(x2 - x1) + 40)


def self_note(y, x, label, color=GREY):
    text(x + 14, y, label, font_size=11.5, color=color, align="left", width=230)


y = 150
msg(y, U, FE, "select sample / click Run Prediction")
y += 60
msg(y, FE, API, "GET /api/predict/sample/{idx}?model_key=stacking")
y += 55
msg(y, API, PIPE, "scaler.transform(full_row)")
y += 50
self_note(y, PIPE, "select mRMR@150 feature\nsubset from scaled row")
y += 60
msg(y, API, STACK, "model.predict(X) / predict_proba(X)")
y += 50
self_note(y, STACK, "6 base learners vote ->\nLogReg meta-learner\n(out-of-fold trained)")
y += 70
msg(y, STACK, API, "prediction, pd_probability", color=GREY, dashed=True, label_above=False)
y += 60
msg(y, API, SHAP, "shap_values_for(explainer, X)")
y += 50
self_note(y, SHAP, "TreeExplainer (GB) or\nKernelExplainer (others)\nranks feature contributions")
y += 70
msg(y, SHAP, API, "per-feature SHAP contributions", color=GREY, dashed=True, label_above=False)
y += 60
self_note(y, API, "build plain-language\nnarrative from top SHAP features")
y += 60
msg(y, API, FE, "JSON: prediction, probability, shap, narrative", color=GREY, dashed=True, label_above=False)
y += 60
msg(y, FE, U, "render verdict, probability bar,\nSHAP chart, narrative", color=GREY, dashed=True, label_above=False)

text(60, lifeline_bottom + 30,
     "Dashed returns carry data back up the call stack; solid arrows are requests/calls down it.\n"
     "The same pipeline (scaler -> selector -> stacking model -> SHAP) serves all three input modes:\n"
     "dataset sample, manual feature entry, and live-microphone audio.",
     font_size=12, color=GREY)

save("neurovoice_sequence.excalidraw")
