"""Generates neurovoice_usecase.excalidraw -- UML Use Case Diagram,
hand-drawn via Excalidraw's native renderer. Connector endpoints are
computed as true ellipse-boundary intersection points (toward the other
shape's center) instead of hand-guessed coordinates, so lines start/end
cleanly at the edge of each ellipse rather than overlapping its text.
"""
import math
import sys
sys.path.insert(0, ".")
from excalidraw_helpers import rect, ellipse, text, arrow, line, actor, save, elements

INK = "#1e1e1e"
BLUE = "#1971c2"
GREEN = "#2f9e44"
GREY = "#495057"

shapes = {}  # name -> (cx, cy, rx, ry)


def uc(name, x, y, w, h, label, stroke=INK):
    ellipse(x, y, w, h, stroke=stroke, roughness=1.3, label=label, font_size=13)
    shapes[name] = (x + w / 2, y + h / 2, w / 2, h / 2)


def edge_point(name, toward_xy):
    cx, cy, rx, ry = shapes[name]
    tx, ty = toward_xy
    dx, dy = tx - cx, ty - cy
    if dx == 0 and dy == 0:
        return cx, cy
    angle = math.atan2(dy / ry, dx / rx)
    return cx + rx * math.cos(angle), cy + ry * math.sin(angle)


def connect(src, dst, stroke=GREY, dashed=True, label=None, label_side=1):
    """Draws a connector between two named shapes, endpoints snapped to
    each shape's boundary, with the <<include>> label offset perpendicular
    to the line's midpoint so it never sits on top of either ellipse."""
    cx1, cy1, _, _ = shapes[src]
    cx2, cy2, _, _ = shapes[dst]
    p1 = edge_point(src, (cx2, cy2))
    p2 = edge_point(dst, (cx1, cy1))
    arrow(p1[0], p1[1], p2[0], p2[1], stroke=stroke, stroke_width=1.4, dashed=dashed, roughness=1.2)
    if label:
        mx, my = (p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2
        dx, dy = p2[0] - p1[0], p2[1] - p1[1]
        length = math.hypot(dx, dy) or 1
        # perpendicular unit vector, offset away from the line
        px, py = -dy / length, dx / length
        offset = 14 * label_side
        lx, ly = mx + px * offset - 32, my + py * offset - 7
        text(lx, ly, label, font_size=10, color=stroke)


def actor_connect(ax, ay, dst, stroke=BLUE):
    cx2, cy2, _, _ = shapes[dst]
    p2 = edge_point(dst, (ax, ay))
    line(ax, ay, p2[0], p2[1], stroke=stroke, stroke_width=1.3, roughness=1)


# ---------------------------------------------------------------------
# Title
# ---------------------------------------------------------------------
text(40, 15, "NeuroVoice -- Use Case Diagram", font_size=28, color=INK)

# ---------------------------------------------------------------------
# System boundary
# ---------------------------------------------------------------------
B_X, B_Y, B_W, B_H = 160, 70, 1240, 800
rect(B_X, B_Y, B_W, B_H, stroke=INK, stroke_width=2, roughness=1, rounded=False)
text(B_X + 20, B_Y + 10, "NeuroVoice System", font_size=16, color=INK)

# ---------------------------------------------------------------------
# Actors
# ---------------------------------------------------------------------
user_cx, _, _ = actor(30, 400, color=BLUE, scale=1.3, label="Clinician /\nEnd User")
res_cx, _, _ = actor(1460, 400, color=GREEN, scale=1.3, label="ML Researcher /\nDeveloper")
USER_PT = (user_cx + 15, 400)
RES_PT = (res_cx - 15, 400)

# ---------------------------------------------------------------------
# Use cases
# ---------------------------------------------------------------------
W, H = 190, 74
uc("select_sample", 205, 115, W, H, "Select Dataset\nSample", BLUE)
uc("manual_entry", 205, 215, W, H, "Enter Feature\nValues Manually", BLUE)
uc("record_audio", 205, 315, W, H, "Record / Upload\nVoice Audio", BLUE)
uc("dashboard", 205, 415, W, H, "View Explainability\nDashboard", BLUE)
uc("choose_model", 205, 515, W, H, "Choose Prediction\nModel (primary/stack)", BLUE)

uc("view_result", 610, 115, W, H, "View Prediction\nResult", INK)
uc("inference", 610, 225, W, H, "Run Model\nInference", INK)
uc("view_shap", 610, 335, W, H, "View SHAP\nExplanation", INK)
uc("compute_shap", 610, 445, W, H, "Compute SHAP\nValues", INK)
uc("extract_features", 610, 555, W, H, "Extract Acoustic\nFeatures", INK)

uc("build_stack", 1000, 115, W, H, "Build Stacking\nEnsemble", GREEN)
uc("train_base", 1000, 225, W, H, "Train Base\nModels", GREEN)
uc("tune_hp", 1000, 335, W, H, "Tune\nHyperparameters", GREEN)
uc("select_features", 1000, 445, W, H, "Select Feature\nSubset (chi2/ANOVA/mRMR)", GREEN)
uc("nested_cv", 1000, 555, W, H, "Evaluate via\nNested Cross-Validation", GREEN)

# ---------------------------------------------------------------------
# Actor -> use case associations (plain solid lines)
# ---------------------------------------------------------------------
for uc_name in ["select_sample", "manual_entry", "record_audio", "dashboard", "choose_model"]:
    actor_connect(*USER_PT, uc_name, stroke=BLUE)

for uc_name in ["build_stack", "train_base", "nested_cv"]:
    actor_connect(*RES_PT, uc_name, stroke=GREEN)

# ---------------------------------------------------------------------
# <<include>> relationships
# ---------------------------------------------------------------------
connect("select_sample", "view_result", label="<<include>>", label_side=1)
connect("manual_entry", "view_result", label="<<include>>", label_side=1)
connect("record_audio", "view_result", label="<<include>>", label_side=-1)
connect("record_audio", "extract_features", label="<<include>>", label_side=1)
connect("dashboard", "compute_shap", label="<<include>>", label_side=-1)

connect("view_result", "inference", label="<<include>>", label_side=1)
connect("view_result", "view_shap", label="<<include>>", label_side=-1)
connect("view_shap", "compute_shap", label="<<include>>", label_side=1)

connect("build_stack", "train_base", label="<<include>>", label_side=1)
connect("train_base", "tune_hp", label="<<include>>", label_side=1)
# routed via a wide right-hand detour so it never crosses "Tune Hyperparameters"
cx1, cy1, rx1, ry1 = shapes["train_base"]
cx2, cy2, rx2, ry2 = shapes["select_features"]
p1 = edge_point("train_base", (cx1 + rx1 + 120, cy1))
p2 = edge_point("select_features", (cx2 + rx2 + 120, cy2))
from excalidraw_helpers import multi_arrow
multi_arrow([p1, (cx1 + rx1 + 90, p1[1]), (cx2 + rx2 + 90, p2[1]), p2],
            stroke=GREY, dashed=True, roughness=1.2)
text(cx1 + rx1 + 95, (p1[1] + p2[1]) / 2 - 7, "<<include>>", font_size=10, color=GREY)

connect("nested_cv", "tune_hp", label="<<include>>", label_side=1)

# ---------------------------------------------------------------------
# Legend
# ---------------------------------------------------------------------
text(180, 890, "- - -> <<include>> (dashed -- base use case always invokes the included one)     ---- association (actor triggers directly)",
     font_size=12, color=GREY)

save("neurovoice_usecase.excalidraw")
