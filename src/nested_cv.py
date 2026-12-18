"""Nested, subject-grouped cross-validation with hyperparameter tuning.

Outer GroupKFold: honest, unbiased performance estimate (5 folds).
Inner GroupKFold: hyperparameter search happens only on the outer-training
                  portion, so tuning never sees outer-test subjects.

Everything — scaling, feature ranking, hyperparameter search, and the
stacking ensemble's own internal CV — is refit from scratch inside each outer
fold. This is more expensive than a single train/test split but is the
standard the project's own literature review calls out as best practice
(Tougui et al., 2022: "nested subject-wise cross-validation to avoid
overfitting and confirm generalization").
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

from src.preprocessing import load_raw_Xyg
from src.feature_selection import get_ranking
from src.tuning import PARAM_GRIDS, BASE_ESTIMATORS
from src.torch_ann import TorchANNClassifier
from src.evaluate import evaluate_predictions

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

SELECTOR = "mrmr"
# k=30 added after testing showed KNN specifically suffers from the curse of
# dimensionality at 150+ features (84.3% accuracy at k=30 vs 79.1% at k=150,
# single-split test) — a real, model-specific weakness worth capturing
# honestly in the comparison rather than forcing every model onto one k.
# k=300, 400 added after testing showed the opposite effect for SVM and
# Logistic Regression: both kept improving well past k=250 (SVM peaked
# ~k=400 at 84.3% vs 83.0% at k=250; LogReg peaked ~k=300-400 at 85.6% vs
# 82.4% at k=150, single-split test) before declining beyond k=450.
K_VALUES = [30, 150, 250, 300, 400]
OUTER_SPLITS = 5
INNER_SPLITS = 3
N_ITER = 10  # widened from 6 now that PARAM_GRIDS covers more of the space
N_ITER_OVERRIDES = {"TorchANN": 6}  # each TorchANN fit is much slower; keep its budget as-is
RANDOM_STATE = 42
STACK_MEMBERS = ["KNN", "DecisionTree", "LogisticRegression", "SVM", "GradientBoosting"]


def tune_classifier(name, X, y, groups, random_state=RANDOM_STATE):
    estimator = BASE_ESTIMATORS[name](random_state) if name != "TorchANN" else TorchANNClassifier(random_state=random_state)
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


def build_stacking(tuned_models: dict, X, y, groups, random_state=RANDOM_STATE):
    """Stacking ensemble over the tuned classical base learners (now including
    gradient boosting). Uses a subject-grouped CV internally so meta-feature
    generation doesn't leak subject identity either."""
    base = [(name, tuned_models[name]) for name in STACK_MEMBERS]
    cv_splits = list(GroupKFold(n_splits=INNER_SPLITS).split(X, y, groups))
    stack = StackingClassifier(
        estimators=base,
        final_estimator=LogisticRegression(max_iter=2000, random_state=random_state),
        cv=cv_splits,
        n_jobs=1,
    )
    stack.fit(X, y)
    return stack


def run():
    X, y, groups = load_raw_Xyg()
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
                print(f"fold {fold_num} k={k} {name}: f1={metrics['f1']:.3f} "
                      f"({time.time() - t0:.1f}s) params={best_params}")

            t0 = time.time()
            stack = build_stacking(tuned_models, Xtr_k.values, y_tr.values, groups_tr.values)
            y_pred = stack.predict(Xte_k.values)
            metrics = evaluate_predictions(y_te, y_pred)
            rows.append({"fold": fold_num, "k": k, "model": "StackingEnsemble", **metrics,
                         "best_params": ""})
            print(f"fold {fold_num} k={k} StackingEnsemble: f1={metrics['f1']:.3f} ({time.time() - t0:.1f}s)")

    results_df = pd.DataFrame(rows)
    results_df.to_csv(RESULTS_DIR / "nested_cv_results.csv", index=False)
    print(f"\nTotal nested CV time: {time.time() - t_start:.1f}s")

    summary = results_df.groupby(["k", "model"])[["accuracy", "precision", "recall", "f1"]].agg(["mean", "std"])
    summary.to_csv(RESULTS_DIR / "nested_cv_summary.csv")
    print("\n=== Nested CV summary (mean over 5 outer folds) ===")
    print(summary.round(3))

    return results_df


if __name__ == "__main__":
    run()
