"""Generates neurovoice_classdiagram.excalidraw -- UML Class Diagram of the
actual NeuroVoice codebase (src/torch_ann.py, src/feature_selection.py,
src/tuning.py, src/preprocessing.py, src/explain.py, src/audio_features.py),
hand-drawn via Excalidraw's native renderer.
"""
import sys
sys.path.insert(0, ".")
from excalidraw_helpers import (
    uml_class, rect_edge_point, triangle_marker, diamond, arrow, line, text, save, elements
)

INK = "#1e1e1e"
BLUE = "#1971c2"
GREEN = "#2f9e44"
GREY = "#495057"

shapes = {}  # name -> (cx, cy, hw, hh)


def cls(name, x, y, w, title, attrs=None, methods=None, stroke=INK, is_abstract=False):
    shapes[name] = uml_class(x, y, w, title, attrs, methods, stroke=stroke, is_abstract=is_abstract)


def composition(parent, child, mult=None, stroke=INK):
    """Filled-diamond-at-parent connector: parent 'owns' child."""
    pcx, pcy, phw, phh = shapes[parent]
    ccx, ccy, chw, chh = shapes[child]
    p1 = rect_edge_point((pcx, pcy), phw, phh, (ccx, ccy))
    p2 = rect_edge_point((ccx, ccy), chw, chh, (pcx, pcy))
    diamond(p1[0] - 9, p1[1] - 6, 18, 12, stroke=stroke, bg=stroke, fill="solid")
    line(p1[0], p1[1], p2[0], p2[1], stroke=stroke, stroke_width=1.6, roughness=1.2)
    if mult:
        mx, my = p2[0] + (p1[0] - p2[0]) * 0.18, p2[1] + (p1[1] - p2[1]) * 0.18
        text(mx - 10, my - 18, mult, font_size=12, color=stroke)


def realize(child, parent, stroke=INK):
    """Dashed line + hollow triangle at parent (interface/abstract) end."""
    ccx, ccy, chw, chh = shapes[child]
    pcx, pcy, phw, phh = shapes[parent]
    p1 = rect_edge_point((ccx, ccy), chw, chh, (pcx, pcy))
    p2 = rect_edge_point((pcx, pcy), phw, phh, (ccx, ccy))
    line(p1[0], p1[1], p2[0], p2[1], stroke=stroke, stroke_width=1.4, roughness=1.2, dashed=True)
    triangle_marker(p2, (ccx, ccy), size=16, stroke=stroke)


# ---------------------------------------------------------------------
# Title
# ---------------------------------------------------------------------
text(40, 15, "NeuroVoice -- Class Diagram", font_size=28, color=INK)

# ---------------------------------------------------------------------
# Row 1: orchestrator
# ---------------------------------------------------------------------
cls("pipeline", 700, 70, 300, "PredictionPipeline",
    attrs=["scaler: StandardScaler", "selector: FeatureSelector", "model: StackingEnsembleModel", "config: dict"],
    methods=["predict(raw_row)", "explain(prediction)"])

# ---------------------------------------------------------------------
# Row 2: the five things the pipeline is composed of
# ---------------------------------------------------------------------
cls("dataset", 30, 330, 260, "NeuroVoiceDataset",
    attrs=["path: str", "target_col: str", "group_col: str", "extra_drop_cols: list"],
    methods=["load()", "clean()", "split_features_target_groups()"])

cls("selector", 330, 330, 230, "FeatureSelector",
    methods=["rank(X, y, k)"], is_abstract=True)

cls("stack", 610, 330, 280, "StackingEnsembleModel",
    attrs=["base_estimators: dict", "final_estimator: LogisticRegression", "cv_splits: list"],
    methods=["fit(X, y)", "predict(X)", "predict_proba(X)"])

cls("shap", 930, 330, 240, "SHAPExplainer",
    attrs=["explainer_type: str"],
    methods=["make_explainer(model, bg)", "shap_values_for(explainer, X)"])

cls("audio", 1210, 330, 260, "AudioFeatureExtractor",
    attrs=["extractable_features: list"],
    methods=["extract_features(y, sr, gender)"])

# ---------------------------------------------------------------------
# Row 3: feature-selector strategies + base-classifier interface
# ---------------------------------------------------------------------
cls("chi2", 330, 610, 150, "Chi2Selector", methods=["rank(X, y, k)"])
cls("anova", 500, 610, 150, "ANOVASelector", methods=["rank(X, y, k)"])
cls("mrmr", 670, 610, 150, "MRMRSelector", methods=["rank(X, y, k)"])

cls("base_clf", 950, 610, 260, "BaseClassifier",
    methods=["fit(X, y)", "predict(X)", "predict_proba(X)"], is_abstract=True)

# ---------------------------------------------------------------------
# Row 4: the six concrete base learners in the stack
# ---------------------------------------------------------------------
simple_w = 140
simple_x = 850
for name, title in [("knn", "KNeighbors\nClassifier"), ("dtree", "DecisionTree\nClassifier"),
                     ("logreg", "Logistic\nRegression"), ("svm", "SVC"),
                     ("gb", "HistGradient\nBoostingClassifier")]:
    cls(name, simple_x, 850, simple_w, title)
    simple_x += simple_w + 16

cls("bagged_ann", simple_x, 850, 230, "BaggedTorchANN\nClassifier",
    attrs=["n_estimators: int", "estimators_: list"],
    methods=["fit(X, y)", "predict(X)", "predict_proba(X)"])

# ---------------------------------------------------------------------
# Row 5: the hand-built PyTorch network wrapped by the bagger
# ---------------------------------------------------------------------
cls("torch_ann", simple_x, 1090, 300, "TorchANNClassifier",
    attrs=["hidden_sizes: tuple", "dropout: float", "lr: float", "weight_decay: float",
           "max_epochs, patience, batch_size: int"],
    methods=["fit(X, y)", "predict(X)", "predict_proba(X)"])

# ---------------------------------------------------------------------
# Relationships
# ---------------------------------------------------------------------
composition("pipeline", "dataset")
composition("pipeline", "selector")
composition("pipeline", "stack")
composition("pipeline", "shap")
composition("pipeline", "audio")

realize("chi2", "selector")
realize("anova", "selector")
realize("mrmr", "selector")

composition("stack", "base_clf", mult="6")

for name in ["knn", "dtree", "logreg", "svm", "gb", "bagged_ann"]:
    realize(name, "base_clf")

composition("bagged_ann", "torch_ann", mult="5")

# ---------------------------------------------------------------------
# Legend
# ---------------------------------------------------------------------
text(40, 1330, "◆---  composition (whole owns part, part has no independent lifetime)     - -▷  realization (concrete class implements the abstract interface above it)",
     font_size=13, color=GREY)

save("neurovoice_classdiagram.excalidraw")
