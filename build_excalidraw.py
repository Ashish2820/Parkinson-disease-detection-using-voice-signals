"""Generates neurovoice_architecture.excalidraw — a native Excalidraw file
(not an SVG import) so the hand-drawn look comes from Excalidraw's own
renderer, not a faked filter. Open it at excalidraw.com or the desktop app.
"""
import json
import random
import string

elements = []


def _id():
    return ''.join(random.choices(string.ascii_letters + string.digits, k=16))


def _seed():
    return random.randint(1, 2_000_000_000)


def rect(x, y, w, h, stroke="#1e1e1e", bg="transparent", fill="hachure",
         stroke_width=2, stroke_style="solid", roughness=2, label=None,
         font_size=16, text_color=None, dashed_group=None):
    rid = _id()
    el = {
        "id": rid, "type": "rectangle", "x": x, "y": y, "width": w, "height": h,
        "angle": 0, "strokeColor": stroke, "backgroundColor": bg,
        "fillStyle": fill, "strokeWidth": stroke_width, "strokeStyle": stroke_style,
        "roughness": roughness, "opacity": 100, "groupIds": [], "frameId": None,
        "roundness": {"type": 3}, "seed": _seed(), "version": 1, "versionNonce": _seed(),
        "isDeleted": False, "boundElements": [], "updated": 1, "link": None, "locked": False,
    }
    elements.append(el)
    if label:
        add_bound_text(rid, x, y, w, h, label, font_size, text_color or stroke)
    return rid


def add_bound_text(container_id, x, y, w, h, text, font_size=16, color="#1e1e1e"):
    tid = _id()
    lines = text.split("\n")
    line_height = font_size * 1.25
    text_h = line_height * len(lines)
    el = {
        "id": tid, "type": "text", "x": x + 8, "y": y + (h - text_h) / 2, "width": w - 16,
        "height": text_h, "angle": 0, "strokeColor": color, "backgroundColor": "transparent",
        "fillStyle": "hachure", "strokeWidth": 1, "strokeStyle": "solid", "roughness": 1,
        "opacity": 100, "groupIds": [], "frameId": None, "roundness": None, "seed": _seed(),
        "version": 1, "versionNonce": _seed(), "isDeleted": False, "boundElements": [],
        "updated": 1, "link": None, "locked": False, "text": text, "fontSize": font_size,
        "fontFamily": 1, "textAlign": "center", "verticalAlign": "middle",
        "containerId": container_id, "originalText": text, "lineHeight": 1.25,
    }
    elements.append(el)
    for e in elements:
        if e["id"] == container_id:
            e["boundElements"].append({"id": tid, "type": "text"})


def text(x, y, content, font_size=16, color="#1e1e1e", align="left", width=None):
    tid = _id()
    lines = content.split("\n")
    line_height = font_size * 1.25
    el = {
        "id": tid, "type": "text", "x": x, "y": y, "width": width or (font_size * 0.6 * max(len(l) for l in lines)),
        "height": line_height * len(lines), "angle": 0, "strokeColor": color,
        "backgroundColor": "transparent", "fillStyle": "hachure", "strokeWidth": 1,
        "strokeStyle": "solid", "roughness": 1, "opacity": 100, "groupIds": [], "frameId": None,
        "roundness": None, "seed": _seed(), "version": 1, "versionNonce": _seed(),
        "isDeleted": False, "boundElements": [], "updated": 1, "link": None, "locked": False,
        "text": content, "fontSize": font_size, "fontFamily": 1, "textAlign": align,
        "verticalAlign": "top", "containerId": None, "originalText": content, "lineHeight": 1.25,
    }
    elements.append(el)
    return tid


def arrow(x1, y1, x2, y2, stroke="#1e1e1e", stroke_width=2, stroke_style="solid",
          roughness=2, dashed=False):
    el = {
        "id": _id(), "type": "arrow", "x": x1, "y": y1, "width": x2 - x1, "height": y2 - y1,
        "angle": 0, "strokeColor": stroke, "backgroundColor": "transparent", "fillStyle": "hachure",
        "strokeWidth": stroke_width, "strokeStyle": "dashed" if dashed else stroke_style,
        "roughness": roughness, "opacity": 100, "groupIds": [], "frameId": None, "roundness": {"type": 2},
        "seed": _seed(), "version": 1, "versionNonce": _seed(), "isDeleted": False,
        "boundElements": [], "updated": 1, "link": None, "locked": False,
        "points": [[0, 0], [x2 - x1, y2 - y1]], "lastCommittedPoint": None,
        "startBinding": None, "endBinding": None, "startArrowhead": None, "endArrowhead": "triangle",
    }
    elements.append(el)


def multi_arrow(points, stroke="#1e1e1e", stroke_width=2, roughness=2, dashed=False):
    # roundness=None keeps these as sharp right-angle polylines -- with the
    # default curved roundness, Excalidraw smooths multi-point paths that
    # reverse direction into loops that swoop through unrelated boxes.
    x0, y0 = points[0]
    rel = [[px - x0, py - y0] for px, py in points]
    el = {
        "id": _id(), "type": "arrow", "x": x0, "y": y0,
        "width": max(p[0] for p in rel), "height": max(p[1] for p in rel),
        "angle": 0, "strokeColor": stroke, "backgroundColor": "transparent", "fillStyle": "hachure",
        "strokeWidth": stroke_width, "strokeStyle": "dashed" if dashed else "solid",
        "roughness": roughness, "opacity": 100, "groupIds": [], "frameId": None, "roundness": None,
        "seed": _seed(), "version": 1, "versionNonce": _seed(), "isDeleted": False,
        "boundElements": [], "updated": 1, "link": None, "locked": False,
        "points": rel, "lastCommittedPoint": None,
        "startBinding": None, "endBinding": None, "startArrowhead": None, "endArrowhead": "triangle",
    }
    elements.append(el)


def line(x1, y1, x2, y2, stroke="#1e1e1e", stroke_width=2, roughness=2, dashed=False):
    el = {
        "id": _id(), "type": "line", "x": x1, "y": y1, "width": x2 - x1, "height": y2 - y1,
        "angle": 0, "strokeColor": stroke, "backgroundColor": "transparent", "fillStyle": "hachure",
        "strokeWidth": stroke_width, "strokeStyle": "dashed" if dashed else "solid",
        "roughness": roughness, "opacity": 100, "groupIds": [], "frameId": None, "roundness": {"type": 2},
        "seed": _seed(), "version": 1, "versionNonce": _seed(), "isDeleted": False,
        "boundElements": [], "updated": 1, "link": None, "locked": False,
        "points": [[0, 0], [x2 - x1, y2 - y1]], "lastCommittedPoint": None,
        "startBinding": None, "endBinding": None, "startArrowhead": None, "endArrowhead": None,
    }
    elements.append(el)


RED = "#c0392b"
BLUE = "#1971c2"
GREEN = "#2f9e44"
INK = "#1e1e1e"

# ---------------------------------------------------------------------
# Title
# ---------------------------------------------------------------------
text(40, 20, "NeuroVoice -- System Architecture", font_size=30, color=INK)
text(40, 58, "one recording in, one explained prediction out -- and no subject ever on both sides of the line",
     font_size=16, color="#495057")

# ---------------------------------------------------------------------
# Stage 1: dataset
# ---------------------------------------------------------------------
rect(40, 110, 230, 100, stroke=INK,
     label="pd_speech_features.csv\n756 recordings\n252 subjects (188 PD / 64 Healthy)", font_size=14)
arrow(270, 160, 310, 160)

# ---------------------------------------------------------------------
# Stage 2: subject-grouped split mechanism
# ---------------------------------------------------------------------
split_x, split_y, split_w, split_h = 315, 95, 560, 330
rect(split_x, split_y, split_w, split_h, stroke=BLUE, stroke_style="dashed", roughness=1)
text(split_x + 20, split_y - 28, "GroupKFold -- the SUBJECT is the split unit, never the recording",
     font_size=15, color=BLUE)

# subject S07 -> train
sx, sy = split_x + 30, split_y + 35
text(sx, sy, "subject S07", font_size=14, color=INK)
for i in range(3):
    rect(sx + i * 42, sy + 22, 36, 26, stroke=INK, stroke_width=1.5, roughness=1,
         label=f"rec{i+1}", font_size=11)
rect(sx - 8, sy + 14, 42 * 3 - 6 + 16, 42, stroke=BLUE, stroke_width=1.5, roughness=1)
arrow(sx + 55, sy + 56, sx + 55, sy + 85, stroke=BLUE)
text(sx, sy + 92, "-> TRAIN (all 3)", font_size=14, color=BLUE)

# subject S31 -> test
tx, ty = split_x + 330, split_y + 35
text(tx, ty, "subject S31", font_size=14, color=INK)
for i in range(3):
    rect(tx + i * 42, ty + 22, 36, 26, stroke=INK, stroke_width=1.5, roughness=1,
         label=f"rec{i+1}", font_size=11)
rect(tx - 8, ty + 14, 42 * 3 - 6 + 16, 42, stroke=GREEN, stroke_width=1.5, roughness=1)
arrow(tx + 55, ty + 56, tx + 55, ty + 85, stroke=GREEN)
text(tx, ty + 92, "-> TEST (all 3, held out)", font_size=14, color=GREEN)

# the forbidden move
fx, fy = split_x + 60, split_y + 175
text(fx + 60, fy, "what this prevents:", font_size=14, color=RED)
for i in range(3):
    rect(fx + i * 42, fy + 25, 36, 24, stroke="#868e96", stroke_width=1.2, roughness=1,
         label=f"rec{i+1}", font_size=10, text_color="#868e96")
line(fx + 18, fy + 49, fx - 10, fy + 80, stroke=RED, stroke_width=2)
line(fx + 100, fy + 49, fx + 250, fy + 80, stroke=RED, stroke_width=2)
text(fx - 25, fy + 88, "train", font_size=11, color=RED)
text(fx + 230, fy + 88, "test", font_size=11, color=RED)
line(fx - 45, fy + 58, fx + 265, fy + 100, stroke=RED, stroke_width=2.5)
text(fx - 5, fy + 118, "same person's voice on both sides -- the model \"recognizes\" them\ninstead of learning Parkinson's",
     font_size=12, color=RED, align="center", width=330)

# ---------------------------------------------------------------------
# Stage 3: scaler + feature selection
# ---------------------------------------------------------------------
arrow(split_x + split_w, 160, split_x + split_w + 40, 160)
rect(split_x + split_w + 45, 125, 210, 90, stroke=INK,
     label="StandardScaler\nfit on TRAIN subjects only", font_size=14)

arrow(split_x + split_w + 45 + 210, 160, split_x + split_w + 45 + 210 + 40, 160)
fs_x = split_x + split_w + 45 + 210 + 45
rect(fs_x, 105, 400, 130, stroke=INK,
     label="Feature Selection\nmRMR . Chi² . ANOVA -- ranked on TRAIN only\n753 features -> top k (k chosen per model,\nmRMR@150 wins for most)",
     font_size=14)

# ---------------------------------------------------------------------
# Stage 4: six base learners
# ---------------------------------------------------------------------
# routed BELOW the split-mechanism box (y=440, well clear of its y=95-425
# footprint) so this connector doesn't cut through "what this prevents"
multi_arrow([(fs_x + 200, 235), (fs_x + 200, 440), (270, 440), (270, 448)])

models_y = 450
rect(60, models_y, 880, 110, stroke=INK)
text(60, models_y - 26, "six base learners -- each independently tuned (inner 3-fold GroupKFold)", font_size=15, color=INK)
model_defs = [
    ("KNN", 125), ("Decision\nTree", 135), ("Logistic\nRegression", 150),
    ("SVM", 110), ("Gradient\nBoosting", 135), ("Bagged\nANN x5", 100),
]
mx = 85
for label, w in model_defs:
    rect(mx, models_y + 25, w, 60, stroke=INK, stroke_width=1.6, roughness=1, label=label, font_size=13)
    mx += w + 20

arrow(60 + 880, models_y + 55, 60 + 880 + 40, models_y + 55)

# held-out test path: starts OUTSIDE the split box's left edge (x=split_x-30,
# clear of its subject-bundle content), drops well below the base-learners
# box (y=600, clear of its y=450-560 footprint), then rejoins at the
# scoring box's left edge.
score_x_preview = 60 + 880 + 45 + 420 + 45  # == score_x, computed again below
# x=45 stays left of the base-learners box's left edge (x=60) for its whole
# descent, and the descent only starts at y=300, below the dataset box's
# bottom (y=210), so this vertical run never crosses either box's footprint.
test_path_start_x = 45
multi_arrow([(test_path_start_x, 300), (test_path_start_x, 600),
             (score_x_preview, 600)], stroke=GREEN, dashed=True)
text(split_x + 140, 582,
     "held-out TEST subjects -- untouched, no fitting, no selection, nothing -- until scored at the very end ->",
     font_size=13, color=GREEN)

# ---------------------------------------------------------------------
# Stage 5: stacking -- out-of-fold mechanism
# ---------------------------------------------------------------------
stk_x, stk_y, stk_w, stk_h = 60 + 880 + 45, models_y - 95, 420, 330
rect(stk_x, stk_y, stk_w, stk_h, stroke=RED, stroke_style="dashed", roughness=1)
text(stk_x + 15, stk_y - 26, "meta-learner trains on OUT-OF-FOLD predictions only", font_size=14, color=RED)

fold_y = stk_y + 25
for i, fx2 in enumerate([stk_x + 25, stk_x + 155, stk_x + 285]):
    rect(fx2, fold_y, 110, 34, stroke=INK, stroke_width=1.3, roughness=1, label=f"fold {i+1} held out", font_size=12)
    text(fx2, fold_y + 42, f"-> predicts fold {i+1}", font_size=11, color="#495057", width=110, align="center")

line(stk_x + 80, fold_y + 80, stk_x + 195, fold_y + 125, stroke=INK, stroke_width=1.5)
line(stk_x + 210, fold_y + 80, stk_x + 210, fold_y + 125, stroke=INK, stroke_width=1.5)
arrow(stk_x + 340, fold_y + 80, stk_x + 225, fold_y + 125, stroke=INK, stroke_width=1.5)

text(stk_x + 90, fold_y + 135, "stacked out-of-fold predictions", font_size=13, color=INK)
arrow(stk_x + 210, fold_y + 155, stk_x + 210, fold_y + 190)

rect(stk_x + 90, fold_y + 195, 240, 60, stroke=INK, label="Meta-learner:\nLogistic Regression", font_size=14)

text(stk_x + 15, fold_y + 270, "X never trained on a base model's in-sample predictions --\nthat's the stacking leak this avoids",
     font_size=12, color=RED, align="center", width=390)

arrow(stk_x + stk_w, fold_y + 225, stk_x + stk_w + 40, fold_y + 225)

# ---------------------------------------------------------------------
# Stage 6: held-out scoring
# ---------------------------------------------------------------------
score_x = stk_x + stk_w + 45
rect(score_x, fold_y + 130, 110, 190, stroke=GREEN, stroke_width=2,
     label="score on\nheld-out TEST\nsubjects\n(first time\nthey're ever\ntouched)", font_size=12, text_color=GREEN)

multi_arrow([(score_x + 55, fold_y + 320), (score_x + 55, fold_y + 360), (120, fold_y + 360), (120, fold_y + 395)],
            stroke=GREEN)

# ---------------------------------------------------------------------
# Stage 7: honest result + SHAP
# ---------------------------------------------------------------------
res_y = fold_y + 400
rect(60, res_y, 330, 100, stroke=GREEN, stroke_width=2,
     label="honest result (5-fold mean)\n85.8% accuracy . 90.9% F1\nROC-AUC 88.3% . specificity 59.1%",
     font_size=14, text_color=GREEN)

arrow(60 + 330, res_y + 50, 60 + 330 + 40, res_y + 50)
rect(60 + 330 + 45, res_y, 280, 100, stroke=INK,
     label="SHAP Explainer\nTreeExplainer (tree models)\nKernelExplainer (SVM, LR,\nKNN, the stacked ensemble)",
     font_size=13)

nx = 60 + 330 + 45 + 280
arrow(nx, res_y + 50, nx + 40, res_y + 50)
rect(nx + 45, res_y, 330, 100, stroke=INK,
     label='per-patient explanation\ntop contributing features\n+ plain-language sentence:\n"X sits near the typical PD value"',
     font_size=13)

# ---------------------------------------------------------------------
# Stage 8: web app
# ---------------------------------------------------------------------
app_y = res_y + 160
arrow(nx + 45 + 165, res_y + 100, nx + 45 + 165, app_y - 20)

text(60, app_y - 26, "served to the end user -- three ways in, one pipeline underneath", font_size=15, color=INK)
rect(60, app_y, 1050, 120, stroke=INK)

rect(90, app_y + 25, 300, 70, stroke=INK, stroke_width=1.5, roughness=1,
     label="dataset sample\n(training data -- expect ~100% conf.)", font_size=13)
rect(425, app_y + 25, 300, 70, stroke=INK, stroke_width=1.5, roughness=1,
     label="manual feature entry\ntest the decision boundary", font_size=13)
rect(760, app_y + 25, 320, 70, stroke=INK, stroke_width=1.5, roughness=1,
     label="live microphone\nseparate 32-feature model --\nwavelet features unrecoverable live", font_size=12)

# ---------------------------------------------------------------------
# write file
# ---------------------------------------------------------------------
doc = {
    "type": "excalidraw",
    "version": 2,
    "source": "https://excalidraw.com",
    "elements": elements,
    "appState": {
        "gridSize": None,
        "viewBackgroundColor": "#ffffff",
    },
    "files": {},
}

with open("neurovoice_architecture.excalidraw", "w", encoding="utf-8") as f:
    json.dump(doc, f, indent=2)

print(f"wrote neurovoice_architecture.excalidraw with {len(elements)} elements")
