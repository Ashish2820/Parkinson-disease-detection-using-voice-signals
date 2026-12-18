# -*- coding: utf-8 -*-
"""Quick-check: does WIDENING the hyperparameter search for all 5 tunable
stack members (KNN, DecisionTree, LogisticRegression, SVM, GradientBoosting
-- BaggedTorchANN is left untouched, as the user asked to tune these 5
specifically) improve the stacking ensemble's accuracy, vs. the grids/budget
currently used in production (src/tuning.py, n_iter=10)?

Single 80/20 subject-grouped split (cheap). Only proceed to full nested-CV
verification (nested_cv_retune_all5_verify.py) if this looks promising --
same discipline used for every other model-search experiment this session.
Does not modify src/tuning.py, results/*.pkl, or results/final_config.json.
"""
import sys
import time

sys.path.insert(0, ".")

import numpy as np
import pandas as pd
from sklearn.ensemble import StackingClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, RandomizedSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.preprocessing import load_dataset, clean_dataset, split_features_target_groups
from src.feature_selection import get_ranking
from src.tuning import PARAM_GRIDS as CURRENT_GRIDS, BASE_ESTIMATORS
from src.torch_ann import BaggedTorchANNClassifier
from src.evaluate import evaluate_predictions

K = 150
RANDOM_STATE = 42
BAGGED_ANN_PARAMS = dict(hidden_sizes=(128, 64, 32), dropout=0.5, lr=0.0005, n_estimators=5)

# --- Widened grids: broader ranges + more values per hyperparameter than
# the production grids, for all 5 members the user asked to tune. Each
# change is a straightforward widening of the existing axis, not a new
# algorithm family.
WIDE_GRIDS = {
    "KNN": {
        "n_neighbors": [3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 25, 31, 41, 51],
        "weights": ["uniform", "distance"],
        "p": [1, 2, 3],
        "metric": ["minkowski", "manhattan", "chebyshev"],
    },
    "DecisionTree": {
        "max_depth": [2, 3, 4, 5, 6, 8, 10, 12, 16, 20, None],
        "min_samples_split": [2, 3, 5, 8, 10, 15, 20, 30],
        "min_samples_leaf": [1, 2, 3, 5, 8, 12],
        "criterion": ["gini", "entropy", "log_loss"],
        "class_weight": [None, "balanced"],
        "max_features": [None, "sqrt", "log2", 0.3, 0.5, 0.7],
        "ccp_alpha": [0.0, 0.0005, 0.001, 0.002, 0.005, 0.01],
    },
    "LogisticRegression": {
        "C": [0.0001, 0.001, 0.01, 0.1, 0.5, 1, 5, 10, 50, 100, 500, 1000, 5000],
        "penalty": ["l1", "l2", "elasticnet"],
        "solver": ["saga"],
        "l1_ratio": [0.0, 0.25, 0.5, 0.75, 1.0],
        "class_weight": [None, "balanced"],
    },
    "SVM": {
        "C": [0.01, 0.1, 0.5, 1, 5, 10, 50, 100, 500, 1000, 5000],
        "gamma": ["scale", "auto", 0.1, 0.01, 0.005, 0.001, 0.0005, 0.0001],
        "kernel": ["rbf", "poly", "sigmoid"],
        "degree": [2, 3],
        "class_weight": [None, "balanced"],
    },
    "GradientBoosting": {
        "max_iter": [50, 100, 150, 200, 300, 400, 500],
        "learning_rate": [0.005, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3],
        "max_depth": [2, 3, 4, 5, 6, 8, 10, None],
        "max_leaf_nodes": [7, 15, 31, 47, 63, 95, 127],
        "l2_regularization": [0.0, 0.01, 0.1, 0.5, 1.0, 2.0, 5.0],
        "min_samples_leaf": [5, 10, 20, 30, 50],
    },
}
WIDE_N_ITER = 40  # 4x the production budget (n_iter=10) per member

WIDE_BASE_ESTIMATORS = {
    "KNN": lambda rs: KNeighborsClassifier(),
    "DecisionTree": lambda rs: DecisionTreeClassifier(random_state=rs),
    "LogisticRegression": lambda rs: LogisticRegression(max_iter=5000, random_state=rs),
    "SVM": lambda rs: SVC(probability=True, random_state=rs),
    "GradientBoosting": lambda rs: HistGradientBoostingClassifier(random_state=rs),
}


def tune(name, X, y, groups, grids, estimators, n_iter):
    estimator = estimators[name](RANDOM_STATE)
    grid = grids[name]
    cv = list(GroupKFold(n_splits=3).split(X, y, groups))
    search = RandomizedSearchCV(estimator, param_distributions=grid, n_iter=min(n_iter, _grid_size(grid)),
                                 cv=cv, scoring="f1", random_state=RANDOM_STATE, n_jobs=1)
    search.fit(X, y)
    return search.best_estimator_, search.best_params_


def _grid_size(grid):
    size = 1
    for v in grid.values():
        size *= len(v)
    return size


def build_and_eval_stack(Xtr, Xte, y_tr, y_te, groups_tr, grids, estimators, n_iter, label):
    t0 = time.time()
    best_params = {}
    members = []
    for name in ["KNN", "DecisionTree", "LogisticRegression", "SVM", "GradientBoosting"]:
        est, params = tune(name, Xtr, y_tr.values, groups_tr.values, grids, estimators, n_iter)
        members.append((name, est))
        best_params[name] = params
    bagged_ann = BaggedTorchANNClassifier(random_state=RANDOM_STATE, **BAGGED_ANN_PARAMS)
    bagged_ann.fit(Xtr, y_tr.values)
    members.append(("BaggedANN", bagged_ann))
    print(f"  [{label}] base learners tuned ({time.time()-t0:.1f}s)")
    for name, params in best_params.items():
        print(f"    {name} best params: {params}")

    cv_splits = list(GroupKFold(n_splits=3).split(Xtr, y_tr.values, groups_tr.values))
    stack = StackingClassifier(
        estimators=members,
        final_estimator=LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
        cv=cv_splits, n_jobs=1,
    )
    stack.fit(Xtr, y_tr.values)
    pred = stack.predict(Xte)
    proba = stack.predict_proba(Xte)[:, 1]
    metrics = evaluate_predictions(y_te, pred, y_proba=proba)
    print(f"  [{label}] StackingEnsemble6: acc={metrics['accuracy']:.3f} f1={metrics['f1']:.3f} "
          f"spec={metrics['specificity']:.3f} roc_auc={metrics['roc_auc']:.3f} ({time.time()-t0:.1f}s total)")
    return metrics, best_params


def run():
    raw = clean_dataset(load_dataset())
    X_df, y, groups = split_features_target_groups(raw, dataset="sakar")

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
    train_idx, test_idx = next(splitter.split(X_df, y, groups))
    groups_tr = groups.iloc[train_idx]
    y_tr, y_te = y.iloc[train_idx], y.iloc[test_idx]

    X_tr_raw, X_te_raw = X_df.iloc[train_idx], X_df.iloc[test_idx]
    scaler = StandardScaler()
    X_tr_scaled = pd.DataFrame(scaler.fit_transform(X_tr_raw), columns=X_df.columns, index=X_tr_raw.index)
    X_te_scaled = pd.DataFrame(scaler.transform(X_te_raw), columns=X_df.columns, index=X_te_raw.index)
    ranking = get_ranking("mrmr", X_tr_scaled, y_tr, k=K)
    feats = ranking[:K]
    Xtr = X_tr_scaled[feats].values
    Xte = X_te_scaled[feats].values

    results = {}

    print("=== Condition: CURRENT production grids (n_iter=10) ===")
    results["current"], current_params = build_and_eval_stack(
        Xtr, Xte, y_tr, y_te, groups_tr, CURRENT_GRIDS, BASE_ESTIMATORS, 10, "current")

    print("\n=== Condition: WIDENED grids (n_iter=40, broader ranges) ===")
    results["widened"], widened_params = build_and_eval_stack(
        Xtr, Xte, y_tr, y_te, groups_tr, WIDE_GRIDS, WIDE_BASE_ESTIMATORS, WIDE_N_ITER, "widened")

    print("\n=== PRELIMINARY (single-split) COMPARISON ===")
    cols = ["accuracy", "precision", "recall", "specificity", "f1", "roc_auc"]
    comp = pd.DataFrame({
        "current_grids_n_iter10": {c: results["current"][c] for c in cols},
        "widened_grids_n_iter40": {c: results["widened"][c] for c in cols},
    }).T
    print(comp.round(4))
    print("\nWidened best params:")
    for name, params in widened_params.items():
        print(f"  {name}: {params}")
    return results


if __name__ == "__main__":
    run()
