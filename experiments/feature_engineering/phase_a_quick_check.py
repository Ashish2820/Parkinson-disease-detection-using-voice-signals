# -*- coding: utf-8 -*-
"""Phase A: preliminary single-split check -- does adding 41 engineered
features (experiments/feature_engineering/engineer_features.py) to the
existing 753 raw features change the stacking ensemble's performance,
when mRMR is free to select from BOTH the original and engineered pools?

Isolated experiment: imports src/ only for read-only data loading and the
existing model-building blocks (feature selection, tuning grids, base
estimators) -- does not import, call, or modify anything that touches
results/*.pkl or any deployed model. Baseline and engineered conditions
are computed in this same script, on the same subject-grouped split, so
the comparison is apples-to-apples and not a comparison against a
historical number from a different run.

This is a PRELIMINARY check (single 80/20 subject-grouped split). A
promising result here is a hypothesis, not a result -- per this project's
established discipline, it still needs full 5-fold nested-CV verification
(phase_b_full_verification.py) before any claim of improvement.
"""
import os
import sys
import time

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_THIS_DIR, "..", ".."))
sys.path.insert(0, _PROJECT_ROOT)  # for `import src...`
sys.path.insert(0, _THIS_DIR)      # for `import engineer_features`
os.chdir(_PROJECT_ROOT)            # so relative "data/..." and "results/..." paths resolve correctly

import numpy as np
import pandas as pd
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler

from src.preprocessing import load_dataset, clean_dataset, split_features_target_groups, TARGET_COL
from src.feature_selection import get_ranking
from src.tuning import PARAM_GRIDS, BASE_ESTIMATORS
from src.torch_ann import BaggedTorchANNClassifier
from src.evaluate import evaluate_predictions

from engineer_features import add_engineered_features, engineered_column_names

K = 150
RANDOM_STATE = 42
BAGGED_ANN_PARAMS = dict(hidden_sizes=(128, 64, 32), dropout=0.5, lr=0.0005, n_estimators=5)
OUT_DIR = "experiments/feature_engineering"


def tune(name, X, y, groups):
    estimator = BASE_ESTIMATORS[name](RANDOM_STATE)
    grid = PARAM_GRIDS[name]
    cv = list(GroupKFold(n_splits=3).split(X, y, groups))
    search = RandomizedSearchCV(estimator, param_distributions=grid, n_iter=10, cv=cv,
                                 scoring="f1", random_state=RANDOM_STATE, n_jobs=1)
    search.fit(X, y)
    return search.best_estimator_


def build_and_eval_stack(Xtr, Xte, y_tr, y_te, groups_tr, label):
    t0 = time.time()
    knn = tune("KNN", Xtr, y_tr.values, groups_tr.values)
    dt = tune("DecisionTree", Xtr, y_tr.values, groups_tr.values)
    lr = tune("LogisticRegression", Xtr, y_tr.values, groups_tr.values)
    svm = tune("SVM", Xtr, y_tr.values, groups_tr.values)
    gb = tune("GradientBoosting", Xtr, y_tr.values, groups_tr.values)
    bagged_ann = BaggedTorchANNClassifier(random_state=RANDOM_STATE, **BAGGED_ANN_PARAMS)
    bagged_ann.fit(Xtr, y_tr.values)
    print(f"  [{label}] base learners tuned ({time.time()-t0:.1f}s)")

    cv_splits = list(GroupKFold(n_splits=3).split(Xtr, y_tr.values, groups_tr.values))
    stack = StackingClassifier(
        estimators=[("KNN", knn), ("DecisionTree", dt), ("LogisticRegression", lr),
                    ("SVM", svm), ("GradientBoosting", gb), ("BaggedANN", bagged_ann)],
        final_estimator=LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
        cv=cv_splits, n_jobs=1,
    )
    stack.fit(Xtr, y_tr.values)
    pred = stack.predict(Xte)
    proba = stack.predict_proba(Xte)[:, 1]
    metrics = evaluate_predictions(y_te, pred, y_proba=proba)
    print(f"  [{label}] StackingEnsemble6: acc={metrics['accuracy']:.3f} f1={metrics['f1']:.3f} "
          f"spec={metrics['specificity']:.3f} roc_auc={metrics['roc_auc']:.3f} ({time.time()-t0:.1f}s total)")
    return metrics


def run():
    raw = clean_dataset(load_dataset())
    # Reuse the project's own helper so the group transform (subject-ID
    # parsing) and target/id column dropping exactly match every other
    # experiment in this project -- not reinvented here.
    X_base_df, y_full, groups_full = split_features_target_groups(raw, dataset="sakar")
    base_feature_cols = list(X_base_df.columns)

    engineered_full = add_engineered_features(raw)
    eng_cols = engineered_column_names()
    X_eng_df, y_full2, groups_full2 = split_features_target_groups(engineered_full, dataset="sakar")
    # split_features_target_groups only drops the registered target/group/
    # extra_drop cols, so engineered columns ride along in X_eng_df already;
    # sanity-check the non-engineered part is identical to X_base_df.
    assert list(y_full2.values) == list(y_full.values)
    all_feature_cols = list(X_eng_df.columns)
    assert set(base_feature_cols) <= set(all_feature_cols)
    assert set(eng_cols) <= set(all_feature_cols)

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
    train_idx, test_idx = next(splitter.split(X_base_df, y_full, groups_full))
    groups_tr = groups_full.iloc[train_idx]
    y_tr, y_te = y_full.iloc[train_idx], y_full.iloc[test_idx]

    results = {}

    # --- Condition 1: BASELINE -- original 753 features only ---------------
    print("=== Condition: BASELINE (753 original features) ===")
    X_tr_raw, X_te_raw = X_base_df.iloc[train_idx], X_base_df.iloc[test_idx]
    scaler = StandardScaler()
    X_tr_scaled = pd.DataFrame(scaler.fit_transform(X_tr_raw), columns=base_feature_cols, index=X_tr_raw.index)
    X_te_scaled = pd.DataFrame(scaler.transform(X_te_raw), columns=base_feature_cols, index=X_te_raw.index)
    ranking = get_ranking("mrmr", X_tr_scaled, y_tr, k=K)
    feats_base = ranking[:K]
    Xtr = X_tr_scaled[feats_base].values
    Xte = X_te_scaled[feats_base].values
    results["baseline"] = build_and_eval_stack(Xtr, Xte, y_tr, y_te, groups_tr, "baseline")
    results["baseline"]["selected_features"] = feats_base
    results["baseline"]["n_engineered_selected"] = 0

    # --- Condition 2: ENGINEERED -- 753 + 41 engineered, mRMR picks freely --
    print("\n=== Condition: ENGINEERED (753 original + 41 engineered, mRMR picks from all 794) ===")
    X_tr_raw2, X_te_raw2 = X_eng_df.iloc[train_idx], X_eng_df.iloc[test_idx]
    scaler2 = StandardScaler()
    X_tr_scaled2 = pd.DataFrame(scaler2.fit_transform(X_tr_raw2), columns=all_feature_cols, index=X_tr_raw2.index)
    X_te_scaled2 = pd.DataFrame(scaler2.transform(X_te_raw2), columns=all_feature_cols, index=X_te_raw2.index)
    ranking2 = get_ranking("mrmr", X_tr_scaled2, y_tr, k=K)
    feats_eng = ranking2[:K]
    n_eng_selected = sum(1 for f in feats_eng if f in eng_cols)
    print(f"  mRMR selected {n_eng_selected}/{K} engineered features into the top-{K}: "
          f"{[f for f in feats_eng if f in eng_cols]}")
    Xtr2 = X_tr_scaled2[feats_eng].values
    Xte2 = X_te_scaled2[feats_eng].values
    results["engineered"] = build_and_eval_stack(Xtr2, Xte2, y_tr, y_te, groups_tr, "engineered")
    results["engineered"]["selected_features"] = feats_eng
    results["engineered"]["n_engineered_selected"] = n_eng_selected

    print("\n=== PRELIMINARY (single-split) COMPARISON ===")
    cols = ["accuracy", "precision", "recall", "specificity", "f1", "roc_auc"]
    comp = pd.DataFrame({
        "baseline_753feat": {c: results["baseline"][c] for c in cols},
        "engineered_794feat_pool": {c: results["engineered"][c] for c in cols},
    }).T
    print(comp.round(4))
    print(f"\nEngineered features selected into top-{K}: {results['engineered']['n_engineered_selected']} / 41")

    import json
    with open(f"{OUT_DIR}/phase_a_results.json", "w") as f:
        json.dump({
            "baseline": {k: v for k, v in results["baseline"].items() if k != "selected_features"},
            "engineered": {k: v for k, v in results["engineered"].items() if k != "selected_features"},
            "baseline_selected_features": results["baseline"]["selected_features"],
            "engineered_selected_features": results["engineered"]["selected_features"],
            "engineered_features_that_were_selected": [f for f in results["engineered"]["selected_features"] if f in eng_cols],
        }, f, indent=2, default=str)
    comp.to_csv(f"{OUT_DIR}/phase_a_comparison.csv")
    print(f"\nSaved to {OUT_DIR}/phase_a_results.json and phase_a_comparison.csv")
    return results


if __name__ == "__main__":
    run()
