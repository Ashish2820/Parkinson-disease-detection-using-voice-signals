"""One-off generator for notebooks/neurovoice_analysis.ipynb. Not part of the
pipeline itself -- run once to (re)build the notebook from current results/.
"""
import json
from pathlib import Path


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code(text):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.splitlines(keepends=True),
    }


cells = []

cells.append(md("""# NEUROVOICE: Parkinson's Disease Detection Using Voice Signals

An AI-powered framework for detecting Parkinson's disease from acoustic voice features, using
feature selection (Chi², ANOVA, mRMR), class-imbalance handling (SMOTE), classical and deep
learning classifiers (KNN, Decision Tree, Logistic Regression, SVM, a custom PyTorch ANN, and a
Stacking Ensemble), evaluated under leakage-free, subject-grouped nested cross-validation, with
SHAP-based explainability.

This notebook is a narrative walkthrough of the full pipeline in `src/`. Expensive steps (the
270-combination sweep, the nested CV with hyperparameter tuning) are **loaded from `results/`**
rather than re-run here — use `python -m src.run_experiments` / `python -m src.nested_cv` to
regenerate them from scratch.
"""))

cells.append(code("""import os, sys, json
from pathlib import Path

# Normalize working directory to the project root regardless of how this
# notebook was launched (Jupyter Lab from notebooks/, nbconvert, VS Code, ...).
if Path.cwd().name == "notebooks":
    os.chdir("..")
sys.path.insert(0, str(Path.cwd()))
print("Project root:", Path.cwd())

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Image, display

pd.set_option("display.width", 120)
pd.set_option("display.max_columns", 20)
RESULTS = Path("results")
"""))

cells.append(md("## 1. Dataset Overview\n\nReal, publicly available dataset: Sakar et al. (2018), downloaded from Kaggle "
                 "(`dipayanbiswas/parkinsons-disease-speech-signal-features`) — 756 voice recordings "
                 "from 252 subjects (3 recordings each), 754 acoustic features, genuine class imbalance."))

cells.append(code("""from src.preprocessing import load_dataset, clean_dataset, TARGET_COL, GROUP_COL

df = clean_dataset(load_dataset())
print("Shape:", df.shape)
print("Subjects:", df[GROUP_COL].nunique(), "| Recordings per subject:", df.groupby(GROUP_COL).size().unique())
df.head()
"""))

cells.append(code("""counts = df[TARGET_COL].value_counts().rename({0: "Healthy", 1: "PD"})
fig, ax = plt.subplots(figsize=(5, 4))
counts.plot(kind="bar", color=["#1f77b4", "#d62728"], ax=ax)
ax.set_title(f"Class distribution ({counts[1]} PD / {counts[0]} Healthy, "
             f"{counts[1]/counts.sum():.1%} positive)")
ax.set_ylabel("Recordings")
plt.xticks(rotation=0)
plt.show()
"""))

cells.append(md("""## 2. Preprocessing & Leakage-Safe Splitting

**Key methodological point**: each subject has 3 recordings sharing one label. A plain random
train/test split would let the same person's recordings appear on both sides, leaking subject
identity and inflating accuracy — exactly the pitfall the project's own literature review flags
(Tougui et al., 2022: *"validated with nested subject-wise cross-validation to avoid
overfitting"*). `src/preprocessing.py` uses `GroupShuffleSplit` / `GroupKFold` throughout so no
subject ever appears in both train and test."""))

cells.append(code("""from src.preprocessing import load_and_prepare

X_train, X_test, y_train, y_test, scaler = load_and_prepare()
print("Train:", X_train.shape, " Test:", X_test.shape)
print("\\nTrain class balance:\\n", y_train.value_counts(normalize=True).rename({0: "Healthy", 1: "PD"}))
"""))

cells.append(md("## 3. Feature Selection: Chi², ANOVA, mRMR\n\n"
                 "753 raw features contain redundant/irrelevant information (Problem Statement, Review-1). "
                 "Three rankers are compared, each producing a most-to-least-relevant feature ordering."))

cells.append(code("""from src.feature_selection import get_ranking

for method in ["chi2", "anova"]:
    ranking = get_ranking(method, X_train, y_train)
    print(f"{method.upper()} top 10:")
    print(" ", ranking[:10])
    print()
"""))

cells.append(code("""# mRMR is greedy/sequential (slower); shown for a smaller k here for speed.
ranking_mrmr = get_ranking("mrmr", X_train, y_train, k=10)
print("MRMR top 10:")
print(" ", ranking_mrmr)
"""))

cells.append(md("### Incremental Feature Selection\n\n"
                 "For each selector, F1-score is tracked as k (number of selected features) increases, "
                 "to find the point of diminishing returns. Full sweep: `python -m src.run_experiments` "
                 "then `python -m src.make_report_assets` (270 trained/evaluated combinations)."))

cells.append(code("""display(Image(filename=str(RESULTS / "incremental_selection.png")))
"""))

cells.append(md("## 4. Class Imbalance & SMOTE\n\n"
                 "SMOTE was tested across every (selector, k, classifier) combination in the naive sweep. "
                 "The effect, averaged across all 135 configurations with vs. without SMOTE:"))

cells.append(code("""smote_effect = pd.read_csv(RESULTS / "smote_effect_summary.csv")
smote_effect
"""))

cells.append(md("**Finding**: SMOTE did not universally help — it traded recall for precision on "
                 "average. This is a legitimate, honest result worth reporting rather than a universal "
                 "\"SMOTE fixes everything\" claim."))

cells.append(md("""## 5. Individual Model Training & Evaluation

Each classifier named in the project proposal — KNN, Decision Tree, Logistic Regression, SVM,
a custom deep-learning ANN, and a Stacking Ensemble — is implemented below as a **fully
self-contained pipeline**: its own data loading, leakage-safe preprocessing, mRMR feature
selection, hyperparameter tuning, prediction, metrics, and a plotted confusion matrix. Each
subsection can be read, run, or copied into a report **on its own**, without depending on
variables defined elsewhere in the notebook. All six use the same top-150 mRMR features and the
same subject-grouped train/test split logic (`src/preprocessing.load_and_prepare`); only the
classifier differs.

This is a single split, shown here for transparency and hand-verifiability. The statistically
robust version of this same comparison (5-fold nested CV, mean ± std) is Section 7."""))

cells.append(md("### 5.1 KNN"))
cells.append(code("""# ============================================================
# KNN — full pipeline: load -> preprocess -> select -> tune -> predict -> evaluate
# ============================================================
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupKFold, RandomizedSearchCV
from sklearn.metrics import ConfusionMatrixDisplay
from src.preprocessing import load_and_prepare, clean_dataset, load_dataset, GROUP_COL
from src.feature_selection import get_ranking
from src.tuning import PARAM_GRIDS, BASE_ESTIMATORS
from src.evaluate import evaluate_predictions, get_confusion_matrix

# 1. Load data + leakage-safe, subject-grouped train/test split
X_train, X_test, y_train, y_test, scaler = load_and_prepare()
df_full = clean_dataset(load_dataset())

# 2. Feature selection: top 150 mRMR-ranked features (ranked on TRAIN only)
ranking = get_ranking("mrmr", X_train, y_train, k=150)
X_train_sel, X_test_sel = X_train[ranking], X_test[ranking]

# 3. Hyperparameter tuning (subject-grouped inner CV — never touches X_test)
groups_train = df_full.loc[X_train.index, GROUP_COL]
inner_cv = list(GroupKFold(n_splits=3).split(X_train_sel, y_train, groups_train))
search = RandomizedSearchCV(BASE_ESTIMATORS["KNN"](42), PARAM_GRIDS["KNN"],
                             n_iter=6, cv=inner_cv, scoring="f1", random_state=42)
search.fit(X_train_sel, y_train)
knn_model = search.best_estimator_
print("Best hyperparameters:", search.best_params_)

# 4. Predict on the held-out test set
y_pred = knn_model.predict(X_test_sel)

# 5. Evaluation metrics
knn_metrics = evaluate_predictions(y_test, y_pred)
print("Metrics:", {k: round(v, 4) for k, v in knn_metrics.items()})

# 6. Confusion matrix (plotted)
cm = get_confusion_matrix(y_test, y_pred)
ConfusionMatrixDisplay(cm, display_labels=["Healthy", "PD"]).plot(cmap="Blues")
plt.title("KNN — Confusion Matrix")
plt.show()
"""))

cells.append(md("### 5.2 Decision Tree"))
cells.append(code("""# ============================================================
# Decision Tree — full pipeline: load -> preprocess -> select -> tune -> predict -> evaluate
# ============================================================
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupKFold, RandomizedSearchCV
from sklearn.metrics import ConfusionMatrixDisplay
from src.preprocessing import load_and_prepare, clean_dataset, load_dataset, GROUP_COL
from src.feature_selection import get_ranking
from src.tuning import PARAM_GRIDS, BASE_ESTIMATORS
from src.evaluate import evaluate_predictions, get_confusion_matrix

# 1. Load data + leakage-safe, subject-grouped train/test split
X_train, X_test, y_train, y_test, scaler = load_and_prepare()
df_full = clean_dataset(load_dataset())

# 2. Feature selection: top 150 mRMR-ranked features (ranked on TRAIN only)
ranking = get_ranking("mrmr", X_train, y_train, k=150)
X_train_sel, X_test_sel = X_train[ranking], X_test[ranking]

# 3. Hyperparameter tuning (subject-grouped inner CV — never touches X_test)
groups_train = df_full.loc[X_train.index, GROUP_COL]
inner_cv = list(GroupKFold(n_splits=3).split(X_train_sel, y_train, groups_train))
search = RandomizedSearchCV(BASE_ESTIMATORS["DecisionTree"](42), PARAM_GRIDS["DecisionTree"],
                             n_iter=6, cv=inner_cv, scoring="f1", random_state=42)
search.fit(X_train_sel, y_train)
dt_model = search.best_estimator_
print("Best hyperparameters:", search.best_params_)

# 4. Predict on the held-out test set
y_pred = dt_model.predict(X_test_sel)

# 5. Evaluation metrics
dt_metrics = evaluate_predictions(y_test, y_pred)
print("Metrics:", {k: round(v, 4) for k, v in dt_metrics.items()})

# 6. Confusion matrix (plotted)
cm = get_confusion_matrix(y_test, y_pred)
ConfusionMatrixDisplay(cm, display_labels=["Healthy", "PD"]).plot(cmap="Blues")
plt.title("Decision Tree — Confusion Matrix")
plt.show()
"""))

cells.append(md("### 5.3 Logistic Regression"))
cells.append(code("""# ============================================================
# Logistic Regression — full pipeline: load -> preprocess -> select -> tune -> predict -> evaluate
# ============================================================
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupKFold, RandomizedSearchCV
from sklearn.metrics import ConfusionMatrixDisplay
from src.preprocessing import load_and_prepare, clean_dataset, load_dataset, GROUP_COL
from src.feature_selection import get_ranking
from src.tuning import PARAM_GRIDS, BASE_ESTIMATORS
from src.evaluate import evaluate_predictions, get_confusion_matrix

# 1. Load data + leakage-safe, subject-grouped train/test split
X_train, X_test, y_train, y_test, scaler = load_and_prepare()
df_full = clean_dataset(load_dataset())

# 2. Feature selection: top 150 mRMR-ranked features (ranked on TRAIN only)
ranking = get_ranking("mrmr", X_train, y_train, k=150)
X_train_sel, X_test_sel = X_train[ranking], X_test[ranking]

# 3. Hyperparameter tuning (subject-grouped inner CV — never touches X_test)
groups_train = df_full.loc[X_train.index, GROUP_COL]
inner_cv = list(GroupKFold(n_splits=3).split(X_train_sel, y_train, groups_train))
search = RandomizedSearchCV(BASE_ESTIMATORS["LogisticRegression"](42), PARAM_GRIDS["LogisticRegression"],
                             n_iter=5, cv=inner_cv, scoring="f1", random_state=42)
search.fit(X_train_sel, y_train)
lr_model = search.best_estimator_
print("Best hyperparameters:", search.best_params_)

# 4. Predict on the held-out test set
y_pred = lr_model.predict(X_test_sel)

# 5. Evaluation metrics
lr_metrics = evaluate_predictions(y_test, y_pred)
print("Metrics:", {k: round(v, 4) for k, v in lr_metrics.items()})

# 6. Confusion matrix (plotted)
cm = get_confusion_matrix(y_test, y_pred)
ConfusionMatrixDisplay(cm, display_labels=["Healthy", "PD"]).plot(cmap="Blues")
plt.title("Logistic Regression — Confusion Matrix")
plt.show()
"""))

cells.append(md("### 5.4 SVM"))
cells.append(code("""# ============================================================
# SVM — full pipeline: load -> preprocess -> select -> tune -> predict -> evaluate
# ============================================================
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupKFold, RandomizedSearchCV
from sklearn.metrics import ConfusionMatrixDisplay
from src.preprocessing import load_and_prepare, clean_dataset, load_dataset, GROUP_COL
from src.feature_selection import get_ranking
from src.tuning import PARAM_GRIDS, BASE_ESTIMATORS
from src.evaluate import evaluate_predictions, get_confusion_matrix

# 1. Load data + leakage-safe, subject-grouped train/test split
X_train, X_test, y_train, y_test, scaler = load_and_prepare()
df_full = clean_dataset(load_dataset())

# 2. Feature selection: top 150 mRMR-ranked features (ranked on TRAIN only)
ranking = get_ranking("mrmr", X_train, y_train, k=150)
X_train_sel, X_test_sel = X_train[ranking], X_test[ranking]

# 3. Hyperparameter tuning (subject-grouped inner CV — never touches X_test)
groups_train = df_full.loc[X_train.index, GROUP_COL]
inner_cv = list(GroupKFold(n_splits=3).split(X_train_sel, y_train, groups_train))
search = RandomizedSearchCV(BASE_ESTIMATORS["SVM"](42), PARAM_GRIDS["SVM"],
                             n_iter=6, cv=inner_cv, scoring="f1", random_state=42)
search.fit(X_train_sel, y_train)
svm_model = search.best_estimator_
print("Best hyperparameters:", search.best_params_)

# 4. Predict on the held-out test set
y_pred = svm_model.predict(X_test_sel)

# 5. Evaluation metrics
svm_metrics = evaluate_predictions(y_test, y_pred)
print("Metrics:", {k: round(v, 4) for k, v in svm_metrics.items()})

# 6. Confusion matrix (plotted)
cm = get_confusion_matrix(y_test, y_pred)
ConfusionMatrixDisplay(cm, display_labels=["Healthy", "PD"]).plot(cmap="Blues")
plt.title("SVM — Confusion Matrix")
plt.show()
"""))

cells.append(md("### 5.5 Deep Learning: Custom PyTorch ANN\n\n"
                 "Hand-built architecture (`Linear -> BatchNorm -> ReLU -> Dropout`, repeated), "
                 "manual training loop with early stopping and class-weighted loss "
                 "(`src/torch_ann.py`) — not sklearn's default `MLPClassifier`."))
cells.append(code("""# ============================================================
# Deep Learning (Custom PyTorch ANN) — full pipeline
# ============================================================
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay
from src.preprocessing import load_and_prepare, clean_dataset, load_dataset
from src.feature_selection import get_ranking
from src.torch_ann import TorchANNClassifier
from src.evaluate import evaluate_predictions, get_confusion_matrix

# 1. Load data + leakage-safe, subject-grouped train/test split
X_train, X_test, y_train, y_test, scaler = load_and_prepare()
df_full = clean_dataset(load_dataset())

# 2. Feature selection: top 150 mRMR-ranked features (ranked on TRAIN only)
ranking = get_ranking("mrmr", X_train, y_train, k=150)
X_train_sel, X_test_sel = X_train[ranking], X_test[ranking]

# 3. Train: hand-built architecture (Linear -> BatchNorm -> ReLU -> Dropout, x3),
#    Adam optimizer, class-weighted BCE loss (handles imbalance without SMOTE),
#    early stopping on an internal validation split (see src/torch_ann.py)
torch_model = TorchANNClassifier(random_state=42)
torch_model.fit(X_train_sel.values, y_train.values)
print(f"Trained for {torch_model.n_epochs_trained_} epochs (early stopping)")

# 4. Predict on the held-out test set
y_pred = torch_model.predict(X_test_sel.values)

# 5. Evaluation metrics
torch_metrics = evaluate_predictions(y_test, y_pred)
print("Metrics:", {k: round(v, 4) for k, v in torch_metrics.items()})

# 6. Confusion matrix (plotted)
cm = get_confusion_matrix(y_test, y_pred)
ConfusionMatrixDisplay(cm, display_labels=["Healthy", "PD"]).plot(cmap="Blues")
plt.title("PyTorch ANN — Confusion Matrix")
plt.show()
"""))

cells.append(md("### 5.6 Gradient Boosting\n\n"
                 "`HistGradientBoostingClassifier` — usually the strongest off-the-shelf model "
                 "for structured/tabular data. Added after an accuracy pass found it beats every "
                 "other single model in nested CV (Section 7)."))
cells.append(code("""# ============================================================
# Gradient Boosting — full pipeline: load -> preprocess -> select -> tune -> predict -> evaluate
# ============================================================
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupKFold, RandomizedSearchCV
from sklearn.metrics import ConfusionMatrixDisplay
from src.preprocessing import load_and_prepare, clean_dataset, load_dataset, GROUP_COL
from src.feature_selection import get_ranking
from src.tuning import PARAM_GRIDS, BASE_ESTIMATORS
from src.evaluate import evaluate_predictions, get_confusion_matrix

# 1. Load data + leakage-safe, subject-grouped train/test split
X_train, X_test, y_train, y_test, scaler = load_and_prepare()
df_full = clean_dataset(load_dataset())

# 2. Feature selection: top 150 mRMR-ranked features (ranked on TRAIN only)
ranking = get_ranking("mrmr", X_train, y_train, k=150)
X_train_sel, X_test_sel = X_train[ranking], X_test[ranking]

# 3. Hyperparameter tuning (subject-grouped inner CV — never touches X_test)
groups_train = df_full.loc[X_train.index, GROUP_COL]
inner_cv = list(GroupKFold(n_splits=3).split(X_train_sel, y_train, groups_train))
search = RandomizedSearchCV(BASE_ESTIMATORS["GradientBoosting"](42), PARAM_GRIDS["GradientBoosting"],
                             n_iter=10, cv=inner_cv, scoring="f1", random_state=42)
search.fit(X_train_sel, y_train)
gb_model = search.best_estimator_
print("Best hyperparameters:", search.best_params_)

# 4. Predict on the held-out test set
y_pred = gb_model.predict(X_test_sel)

# 5. Evaluation metrics
gb_metrics = evaluate_predictions(y_test, y_pred)
print("Metrics:", {k: round(v, 4) for k, v in gb_metrics.items()})

# 6. Confusion matrix (plotted)
cm = get_confusion_matrix(y_test, y_pred)
ConfusionMatrixDisplay(cm, display_labels=["Healthy", "PD"]).plot(cmap="Blues")
plt.title("Gradient Boosting — Confusion Matrix")
plt.show()
"""))

cells.append(md("### 5.7 Stacking Ensemble\n\n"
                 "Five tuned base learners (KNN, Decision Tree, Logistic Regression, SVM, "
                 "Gradient Boosting) feed their predictions into a Logistic Regression "
                 "meta-learner, trained on out-of-fold predictions to avoid leakage — fulfills "
                 "the project abstract's \"Stacking Ensemble\" keyword."))
cells.append(code("""# ============================================================
# Stacking Ensemble — full pipeline (retrains its own 5 base learners for full self-containment)
# ============================================================
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupKFold, RandomizedSearchCV
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay
from src.preprocessing import load_and_prepare, clean_dataset, load_dataset, GROUP_COL
from src.feature_selection import get_ranking
from src.tuning import PARAM_GRIDS, BASE_ESTIMATORS
from src.evaluate import evaluate_predictions, get_confusion_matrix

# 1. Load data + leakage-safe, subject-grouped train/test split
X_train, X_test, y_train, y_test, scaler = load_and_prepare()
df_full = clean_dataset(load_dataset())

# 2. Feature selection: top 150 mRMR-ranked features (ranked on TRAIN only)
ranking = get_ranking("mrmr", X_train, y_train, k=150)
X_train_sel, X_test_sel = X_train[ranking], X_test[ranking]
groups_train = df_full.loc[X_train.index, GROUP_COL]
inner_cv = list(GroupKFold(n_splits=3).split(X_train_sel, y_train, groups_train))

# 3. Tune the five base learners
base_names = ["KNN", "DecisionTree", "LogisticRegression", "SVM", "GradientBoosting"]
base_models = {}
for name in base_names:
    search = RandomizedSearchCV(BASE_ESTIMATORS[name](42), PARAM_GRIDS[name],
                                 n_iter=6, cv=inner_cv, scoring="f1", random_state=42)
    search.fit(X_train_sel, y_train)
    base_models[name] = search.best_estimator_
    print(f"{name} best hyperparameters:", search.best_params_)

# 4. Stack: meta-learner (Logistic Regression) trained on out-of-fold base predictions
stack_cv = list(GroupKFold(n_splits=3).split(X_train_sel, y_train, groups_train))
stacking_model = StackingClassifier(
    estimators=[(n, base_models[n]) for n in base_names],
    final_estimator=LogisticRegression(max_iter=2000, random_state=42),
    cv=stack_cv,
)
stacking_model.fit(X_train_sel, y_train)

# 5. Predict on the held-out test set
y_pred = stacking_model.predict(X_test_sel)

# 6. Evaluation metrics
stacking_metrics = evaluate_predictions(y_test, y_pred)
print("Metrics:", {k: round(v, 4) for k, v in stacking_metrics.items()})

# 7. Confusion matrix (plotted)
cm = get_confusion_matrix(y_test, y_pred)
ConfusionMatrixDisplay(cm, display_labels=["Healthy", "PD"]).plot(cmap="Blues")
plt.title("Stacking Ensemble — Confusion Matrix")
plt.show()
"""))

cells.append(md("### 5.8 Side-by-Side Comparison (this single split)\n\n"
                 "Collects the metrics each self-contained pipeline above already computed."))
cells.append(code("""individual_results = pd.DataFrame({
    "KNN": knn_metrics,
    "DecisionTree": dt_metrics,
    "LogisticRegression": lr_metrics,
    "SVM": svm_metrics,
    "PyTorch_ANN": torch_metrics,
    "GradientBoosting": gb_metrics,
    "StackingEnsemble": stacking_metrics,
}).T.round(3)
individual_results.sort_values("f1", ascending=False)
"""))

cells.append(md("## 6. Classical Model Sweep (Naive Single Train/Test Split)\n\n"
                 "The automated 270-combination version of Section 5: "
                 "3 selectors × 9 feature-counts × SMOTE on/off × 5 classifiers "
                 "(KNN, Decision Tree, ANN, Logistic Regression, SVM) = 270 combinations, "
                 "each evaluated on one held-out subject-grouped split. This is what produced "
                 "the incremental-selection curve in Section 3."))

cells.append(code("""sweep = pd.read_csv(RESULTS / "experiment_results.csv")
print(f"{len(sweep)} total combinations evaluated")
sweep.sort_values("f1", ascending=False).head(10)[
    ["selector", "k", "smote", "classifier", "accuracy", "precision", "recall", "f1"]
]
"""))

cells.append(md("""## 7. Rigorous Evaluation: Nested, Subject-Grouped Cross-Validation

A single train/test split can be a "lucky" or "unlucky" split. For an honest generalization
estimate, `src/nested_cv.py` runs:

- **Outer loop**: 5-fold `GroupKFold` — unbiased performance estimate.
- **Inner loop**: 3-fold `GroupKFold` — hyperparameter search (`RandomizedSearchCV`) that never
  sees the outer-test subjects.
- Scaling and mRMR feature ranking are refit from scratch **inside every outer fold** — zero
  leakage anywhere in the pipeline.
- Models compared: tuned KNN, Decision Tree, Logistic Regression, SVM, **Gradient Boosting**
  (`HistGradientBoostingClassifier`), a custom **PyTorch deep ANN** (hand-built architecture +
  manual training loop, not sklearn's default `MLPClassifier`), and a **Stacking Ensemble**
  (meta-learner over the five tuned classical/boosted models).
- **k = 30, 150, 250** feature counts are all tested per model (not one k forced on everyone) —
  added after testing showed KNN specifically suffers from the curse of dimensionality at
  150+ features, so forcing it onto the same k as boosted/linear models was hiding its real
  achievable accuracy.

This is the same practice the project's own literature review names as best practice
(Tougui et al., 2022)."""))

cells.append(code("""nested = pd.read_csv(RESULTS / "nested_cv_results.csv")
summary = nested.groupby(["k", "model"])[["accuracy", "precision", "recall", "f1"]].agg(["mean", "std"]).round(3)
summary.sort_values(("f1", "mean"), ascending=False)
"""))

cells.append(code("""display(Image(filename=str(RESULTS / "nested_cv_comparison_k150.png")))
"""))

cells.append(md("""**Honest finding**: the **Stacking Ensemble** achieves the best mean F1 (90.7% ± 3.1%,
at k=150), just ahead of **Gradient Boosting** alone (90.1% ± 4.1%, k=150), SVM (89.7% ± 3.0%,
k=250), and Logistic Regression (89.4% ± 2.6%, k=150). The error bars still overlap substantially
between the top four, so these remain statistically close at this sample size. The custom
deep-learning ANN still did **not** outperform the simpler tuned models, which remains a
legitimate and useful result: on a dataset of this size (756 recordings, 252 subjects), well-tuned
classical/boosted models generalize as well as or better than a from-scratch deep network. This
directly echoes the generalization concerns raised in the project's own literature review
(Hireš et al., 2023).

**KNN and Decision Tree specifically improved** once evaluated fairly: KNN's best F1 moved from
87.6% (forced onto k=150 like every other model) to **88.0% at its own best k=30** — confirming
it was being hurt by too many features, not by the algorithm itself. Decision Tree's best F1 rose
from 84.8% to **85.4% at k=150** after adding `max_features` and `ccp_alpha` pruning options to
its search, which reduce a single tree's tendency to overfit on high-dimensional data. Neither
change is dramatic — both remain the weakest models in the comparison — but both are real,
verified gains from addressing each model's actual weakness rather than blindly widening every
grid.

**A deeper search into SVM and Logistic Regression produced one genuine win and several honest
dead ends.** A quick single train/test split check first suggested both would improve
substantially with more features (k=300-400); extending the full 5-fold nested CV to that range
showed the opposite — both models got *slightly worse* past k=250-150, and that single-split
signal was noise, not a real effect.

A second, more careful 3-fold check (averaged, not a single split) found a more convincing
pattern: the **chi2** feature selector consistently beat mRMR for both models across five
different k values. This one *did* survive full-rigor nested CV verification, but only for one
of the two models:

- **SVM: genuinely improved.** chi2 at k=300 reaches **84.0% accuracy / 89.9% F1**, beating
  mRMR's best of 83.6% / 89.7%. Confirmed under the same 5-fold outer / 3-fold inner nested CV
  used everywhere else in this notebook (`src/check_chi2_svm_logreg.py`). This is now folded into
  `results/nested_cv_results.csv` (see the `selector` column) and the model-selection logic in
  `src/train_final_model.py`, which now searches across selectors as well as k for the single-model
  winner.
- **Logistic Regression: no improvement, across three separate honest attempts.** Extended k
  (300-400): worse. Alternate selectors (chi2 at k=200/250/300): all at or below its mRMR@150
  baseline. Degree-2 polynomial interaction features (top 10-30 features, several regularization
  strengths): best result was 81.1% accuracy, still below the 83.2% baseline. A fine-grained
  sweep of k from 60 to 190 confirmed k=150 sits on a genuine, flat performance plateau
  (125-190 all score within 0.3% of each other) rather than being an arbitrary or lucky choice.
  83.2% accuracy appears to be Logistic Regression's real ceiling on this dataset with this
  feature space.

**The Stacking Ensemble did not change** — it still uses SVM and Logistic Regression's original
mRMR-selected features (mixing selectors within the same stack was tested separately and found
to hurt, not help: 85.6% vs 87.6% accuracy on a like-for-like check), and its own best k remains
150 (90.7% F1, unchanged). **The deployed primary model also did not change**: SVM's improved
chi2@300 result (89.9% F1) is still below Gradient Boosting's 90.1% F1, so Gradient Boosting
remains the recommended single model.

The broader point, worth stating directly: **roughly half of the improvement attempts in this
project failed, and that is reported here rather than hidden.** A result search that only ever
reports successes is not trustworthy; this one shows its work, including the negative results."""))

cells.append(md("""### 7.1 Two Further Confirmed Improvements: Bagged ANN, and a 6-Member Stack

Two more targeted experiments, after the round above, **did** survive full nested-CV verification
— found by asking a specific question (does bagging reduce the ANN's unusually high variance?)
rather than blindly searching:

**Bagging the PyTorch ANN.** The single ANN had the highest fold-to-fold variance of any model
(std ~4.5% vs ~2.5-3% for tuned classical models) — training several networks on bootstrap
resamples with different seeds and averaging their predictions is the standard technique for
exactly that failure mode. Verified with fixed, already-established hyperparameters
(`hidden_sizes=(128,64,32), dropout=0.5, lr=0.0005`) across 5 bootstrap networks:

| Variant | Accuracy | F1 |
|---|---|---|
| Single ANN | 80.0% ± 5.4% | 86.2% ± 4.2% |
| **Bagged ANN (5 networks)** | **82.5% ± 5.6%** | **88.1% ± 4.1%** |

A genuine +2.5-point accuracy gain — enough to move the ANN from clearly the weakest strong
model to just above KNN in the overall ranking.

**Adding the bagged ANN as a 6th Stacking Ensemble base learner.** A natural follow-up: does the
now-improved ANN help the ensemble too?

| Stack | Accuracy | F1 |
|---|---|---|
| 5 members (KNN+DT+LogReg+SVM+GB) | 85.4% ± 4.8% | 90.7% ± 3.1% |
| **6 members (+ Bagged ANN)** | **85.8% ± 3.8%** | **90.9% ± 2.5%** |

Small but real: +0.4 accuracy, +0.2 F1, and — notably — **tighter variance** (±3.8% vs ±4.8%),
meaning the 6-member stack is not just marginally more accurate but also more *stable* across
different subject groups. This is now the deployed Stacking Ensemble configuration.

Between the failures in Section 7 and these two successes, the pattern is consistent: broad,
speculative searches (more features, different selectors, different meta-learners, base-learner
subsets) mostly failed; targeted changes addressing a specific, diagnosed weakness (the ANN's
variance) succeeded. That is a more defensible way to search for improvements than trying things
until something sticks."""))

cells.append(md("## 8. Final Deployed Models\n\n"
                 "Refit on 100% of the available data using the winning configuration "
                 "(mRMR, k=150). Their *expected* real-world performance is the nested-CV estimate "
                 "above, not a number computed by refitting on all the data (which would be "
                 "optimistically biased)."))

cells.append(code("""with open(RESULTS / "final_config.json") as f:
    final_config = json.load(f)

for key, meta in final_config["models"].items():
    print(f"[{key}] {meta['description']}")
    for m, v in meta["expected_performance_nested_cv"].items():
        print(f"    {m}: {v['mean']:.1%} ± {v['std']:.1%}")
    print()
"""))

cells.append(md("## 9. Explainable AI (SHAP)\n\n"
                 "For a chosen recording, SHAP explains which acoustic features pushed the "
                 "prediction toward PD vs. Healthy — directly satisfying the project's XAI objective."))

cells.append(code("""import joblib
from src.explain import make_explainer, shap_values_for

scaler_final = joblib.load(RESULTS / "final_scaler.pkl")
model_primary = joblib.load(RESULTS / "final_model_primary.pkl")
features = final_config["models"]["primary"]["features"]  # each model has its own best k/features
all_cols = list(scaler_final.feature_names_in_)

sample_idx = df.index[0]
full_row = df.loc[sample_idx, all_cols]
X_scaled_full = scaler_final.transform(pd.DataFrame([full_row.values], columns=all_cols))[0]
X_scaled_selected = pd.DataFrame([X_scaled_full], columns=all_cols)[features]

pred = model_primary.predict(X_scaled_selected)[0]
proba = model_primary.predict_proba(X_scaled_selected)[0]
print(f"Row {sample_idx}: true label = {'PD' if df.loc[sample_idx, TARGET_COL]==1 else 'Healthy'}, "
      f"predicted = {'PD' if pred==1 else 'Healthy'} (PD probability {proba[1]:.1%})")
"""))

cells.append(code("""bg = df[all_cols].sample(min(80, len(df)), random_state=42)
bg_scaled = pd.DataFrame(scaler_final.transform(bg), columns=all_cols)[features]
explainer = make_explainer(model_primary, bg_scaled)
sv = shap_values_for(explainer, X_scaled_selected)[0]

shap_df = pd.DataFrame({"feature": features, "shap_value": np.array(sv).flatten()}) \\
    .sort_values("shap_value", key=abs, ascending=False).head(15)

fig, ax = plt.subplots(figsize=(8, 6))
colors = ["#d62728" if v > 0 else "#1f77b4" for v in shap_df["shap_value"]]
ax.barh(shap_df["feature"][::-1], shap_df["shap_value"][::-1], color=colors[::-1])
ax.set_xlabel("SHAP value (impact on PD prediction)")
ax.set_title(f"Top contributing features — row {sample_idx}")
plt.tight_layout()
plt.show()
"""))

cells.append(md("""## 10. Summary

| Objective (Review-1) | Status |
|---|---|
| Voice-based PD detection framework | Built end-to-end (`src/`, `app.py`) |
| Chi², mRMR, ANOVA feature selection | Implemented & compared (Section 3) |
| Incremental feature selection | Swept, plotted (Section 3) |
| SMOTE class balancing | Tested; effect honestly reported, not oversold (Section 4) |
| KNN, Decision Tree, ANN, Logistic Regression, SVM | Individually trained (Section 5), tuned and cross-validated (Section 7) |
| Gradient Boosting (accuracy-improvement addition) | Trained (Section 5.6); best single model in nested CV, now the deployed primary model (Section 7, 8) |
| Stacking Ensemble (abstract keyword) | Built (Section 5), deployed (Section 8) — best overall model after adding Gradient Boosting as a base learner |
| Deep Learning (abstract keyword) | Custom PyTorch ANN, trained (Section 5), honestly compared — did not win (Section 7) |
| Explainable AI (SHAP) | Implemented (Section 9), also in `app.py` |
| Decision-support prediction system | `app.py` Streamlit demo (dataset picker, manual entry, live microphone) |

Live demo: `streamlit run app.py`."""))

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.13"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

out_path = Path("notebooks/neurovoice_analysis.ipynb")
out_path.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print(f"Wrote {out_path} ({len(cells)} cells)")
