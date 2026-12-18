"""Same rigorous methodology as src/nested_cv.py, run on the small Oxford
dataset (195 recordings, 32 subjects, 22 features) instead of the main Sakar
dataset — specifically to produce a fair, same-data comparison against a
base paper (Khan et al., 2025, IEEE Access, "An FPGA Prototype for
Parkinson's Disease Detection Using Machine Learning on Voice Signal") that
reports 98.86% accuracy (Quadratic-kernel SVM) on this exact dataset using a
single 70/30 split with no subject-grouping mentioned.

Includes a polynomial/quadratic SVM kernel option specifically because
that's the paper's own winning model — this comparison should give their
approach its best shot, not a weaker version of it.

Differences from the main nested_cv.py, driven by the dataset's small size
(32 subjects total):
  - k values scaled down to the dataset's 22 features: [5, 10, 15, 22]
  - No k=30/150/etc — there aren't that many features to select from
  - GradientBoosting kept in the search (still a fair, modern baseline)
"""
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.preprocessing import load_raw_Xyg
from src.feature_selection import get_ranking
from src.tuning import PARAM_GRIDS, BASE_ESTIMATORS
from src.torch_ann import TorchANNClassifier
from src.evaluate import evaluate_predictions

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

DATASET = "oxford"
SELECTOR = "mrmr"
K_VALUES = [5, 10, 15, 22]
OUTER_SPLITS = 5
INNER_SPLITS = 3
N_ITER = 10
N_ITER_OVERRIDES = {"TorchANN": 6}
RANDOM_STATE = 42
STACK_MEMBERS = ["KNN", "DecisionTree", "LogisticRegression", "SVM", "GradientBoosting"]

# Quadratic-kernel SVM grid, matching the base paper's winning model exactly
# (polynomial kernel, degree 2) alongside the RBF option already in PARAM_GRIDS.
SVM_GRID_WITH_POLY = {
    "C": [0.1, 1, 10, 100, 1000],
    "gamma": ["scale", "auto", 0.01, 0.001],
    "kernel": ["rbf", "poly"],
    "degree": [2, 3],
    "class_weight": [None, "balanced"],
}


def tune_classifier(name, X, y, groups, random_state=RANDOM_STATE):
    if name == "TorchANN":
        estimator = TorchANNClassifier(random_state=random_state)
        grid = PARAM_GRIDS["TorchANN"]
    elif name == "SVM":
        estimator = SVC(probability=True, random_state=random_state)
        grid = SVM_GRID_WITH_POLY
    else:
        estimator = BASE_ESTIMATORS[name](random_state)
        grid = PARAM_GRIDS[name]

    n_iter = N_ITER_OVERRIDES.get(name, N_ITER)
    inner_cv = list(GroupKFold(n_splits=INNER_SPLITS).split(X, y, groups))
    search = RandomizedSearchCV(
        estimator, param_distributions=grid, n_iter=min(n_iter, _grid_size(grid)),
        cv=inner_cv, scoring="f1", random_state=random_state, n_jobs=1,
    )
    search.fit(X, y)
    return search.best_estimator_, search.best_params_


def _grid_size(grid: dict) -> int:
    size = 1
    for v in grid.values():
        size *= len(v)
    return size


def build_stacking(tuned_models, X, y, groups, random_state=RANDOM_STATE):
    base = [(name, tuned_models[name]) for name in STACK_MEMBERS]
    cv_splits = list(GroupKFold(n_splits=INNER_SPLITS).split(X, y, groups))
    stack = StackingClassifier(
        estimators=base,
        final_estimator=LogisticRegression(max_iter=2000, random_state=random_state),
        cv=cv_splits, n_jobs=1,
    )
    stack.fit(X, y)
    return stack


def run():
    X, y, groups = load_raw_Xyg(dataset=DATASET)
    print(f"Oxford dataset: {X.shape[0]} recordings, {groups.nunique()} subjects, {X.shape[1]} features")
    outer_cv = GroupKFold(n_splits=OUTER_SPLITS)

    rows = []
    fold_num = 0
    t_start = time.time()

    for train_idx, test_idx in outer_cv.split(X, y, groups):
        fold_num += 1
        X_tr_raw, X_te_raw = X.iloc[train_idx], X.iloc[test_idx]
        y_tr, y_te = y.iloc[train_idx], y.iloc[test_idx]
        groups_tr = groups.iloc[train_idx]

        scaler = StandardScaler()
        X_tr = pd.DataFrame(scaler.fit_transform(X_tr_raw), columns=X.columns, index=X_tr_raw.index)
        X_te = pd.DataFrame(scaler.transform(X_te_raw), columns=X.columns, index=X_te_raw.index)

        ranking = get_ranking(SELECTOR, X_tr, y_tr, k=max(K_VALUES))

        for k in K_VALUES:
            feats = ranking[:k]
            Xtr_k, Xte_k = X_tr[feats], X_te[feats]

            tuned_models = {}
            for name in ["KNN", "DecisionTree", "LogisticRegression", "SVM", "GradientBoosting", "TorchANN"]:
                t0 = time.time()
                best_model, best_params = tune_classifier(name, Xtr_k.values, y_tr.values, groups_tr.values)
                y_pred = best_model.predict(Xte_k.values)
                metrics = evaluate_predictions(y_te, y_pred)
                rows.append({"fold": fold_num, "k": k, "model": name, **metrics,
                             "best_params": json.dumps(best_params, default=str)})
                tuned_models[name] = best_model
                print(f"fold {fold_num} k={k} {name}: f1={metrics['f1']:.3f} acc={metrics['accuracy']:.3f} "
                      f"({time.time() - t0:.1f}s) params={best_params}")

            t0 = time.time()
            stack = build_stacking(tuned_models, Xtr_k.values, y_tr.values, groups_tr.values)
            y_pred = stack.predict(Xte_k.values)
            metrics = evaluate_predictions(y_te, y_pred)
            rows.append({"fold": fold_num, "k": k, "model": "StackingEnsemble", **metrics, "best_params": ""})
            print(f"fold {fold_num} k={k} StackingEnsemble: f1={metrics['f1']:.3f} acc={metrics['accuracy']:.3f} "
                  f"({time.time() - t0:.1f}s)")

    results_df = pd.DataFrame(rows)
    results_df.to_csv(RESULTS_DIR / "oxford_nested_cv_results.csv", index=False)
    print(f"\nTotal time: {time.time() - t_start:.1f}s")

    summary = results_df.groupby(["k", "model"])[["accuracy", "precision", "recall", "f1"]].agg(["mean", "std"])
    summary.to_csv(RESULTS_DIR / "oxford_nested_cv_summary.csv")
    print("\n=== Oxford dataset nested CV summary ===")
    print(summary.round(4).sort_values(("accuracy", "mean"), ascending=False))

    best_row = results_df.groupby("model")["accuracy"].mean().idxmax()
    print(f"\nBest model overall (by mean accuracy): {best_row}")
    print(f"\nFor reference, the base paper (Khan et al., 2025) reports 98.86% accuracy "
          f"(Quadratic SVM, single 70/30 split, no subject-grouping mentioned) on this exact dataset.")

    return results_df


if __name__ == "__main__":
    run()
