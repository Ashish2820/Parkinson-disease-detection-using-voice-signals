# -*- coding: utf-8 -*-
"""Quick-check: does aggregating the stacking ensemble's per-RECORDING
predictions up to the per-SUBJECT level (each subject has 3 recordings in
this dataset) improve apparent performance, vs. scoring every recording
individually as the production pipeline does?

Rationale: this works WITH the dataset's known structure (3 near-identical
recordings per subject, all sharing one label) rather than against the
small-sample-size ceiling that every model-swap/tuning/feature-engineering
attempt this session has hit. It does NOT require touching the existing
model, grids, or features -- it only changes how predictions on an already
-held-out TEST fold are scored.

IMPORTANT CAVEAT measured and reported honestly below: subject-level and
recording-level accuracy are different units of measurement, not a like-
-for-like "the model got better" comparison. Aggregating 3 noisy votes into
1 structurally reduces variance regardless of model quality. This script
reports both numbers side by side and does not claim the underlying model
improved -- only whether this evaluation/deployment strategy changes
apparent accuracy, which is the open question the user asked about.

Single 80/20 subject-grouped split (same split, same production grids/
n_iter=10 as every other quick-check this session, for direct comparability
with the already-established baseline). Does not modify src/, results/*.pkl,
or results/final_config.json -- read-only reuse of existing helpers only.
"""
import sys
import time

sys.path.insert(0, ".")

import numpy as np
import pandas as pd
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler

from src.preprocessing import load_dataset, clean_dataset, split_features_target_groups
from src.feature_selection import get_ranking
from src.tuning import PARAM_GRIDS, BASE_ESTIMATORS
from src.torch_ann import BaggedTorchANNClassifier
from src.evaluate import evaluate_predictions

K = 150
RANDOM_STATE = 42
BAGGED_ANN_PARAMS = dict(hidden_sizes=(128, 64, 32), dropout=0.5, lr=0.0005, n_estimators=5)


def tune(name, X, y, groups):
    estimator = BASE_ESTIMATORS[name](RANDOM_STATE)
    grid = PARAM_GRIDS[name]
    cv = list(GroupKFold(n_splits=3).split(X, y, groups))
    search = RandomizedSearchCV(estimator, param_distributions=grid, n_iter=10, cv=cv,
                                 scoring="f1", random_state=RANDOM_STATE, n_jobs=1)
    search.fit(X, y)
    return search.best_estimator_


def build_stack(Xtr, y_tr, groups_tr):
    knn = tune("KNN", Xtr, y_tr.values, groups_tr.values)
    dt = tune("DecisionTree", Xtr, y_tr.values, groups_tr.values)
    lr = tune("LogisticRegression", Xtr, y_tr.values, groups_tr.values)
    svm = tune("SVM", Xtr, y_tr.values, groups_tr.values)
    gb = tune("GradientBoosting", Xtr, y_tr.values, groups_tr.values)
    bagged_ann = BaggedTorchANNClassifier(random_state=RANDOM_STATE, **BAGGED_ANN_PARAMS)
    bagged_ann.fit(Xtr, y_tr.values)

    cv_splits = list(GroupKFold(n_splits=3).split(Xtr, y_tr.values, groups_tr.values))
    stack = StackingClassifier(
        estimators=[("KNN", knn), ("DecisionTree", dt), ("LogisticRegression", lr),
                    ("SVM", svm), ("GradientBoosting", gb), ("BaggedANN", bagged_ann)],
        final_estimator=LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
        cv=cv_splits, n_jobs=1,
    )
    stack.fit(Xtr, y_tr.values)
    return stack


def aggregate_to_subject_level(y_te, pred, proba, groups_te):
    """Collapse per-recording predictions to one row per test subject:
    hard prediction via majority vote, probability via mean, true label
    taken as the (unanimous, by dataset construction) label shared by all
    of that subject's recordings."""
    df = pd.DataFrame({"subject": groups_te.values, "y_true": y_te, "pred": pred, "proba": proba})
    agg = df.groupby("subject").agg(
        y_true=("y_true", "first"),
        n_recordings=("y_true", "size"),
        label_agreement=("y_true", lambda s: s.nunique() == 1),
        pred_majority=("pred", lambda s: int(s.mean() >= 0.5)),
        proba_mean=("proba", "mean"),
    )
    assert agg["label_agreement"].all(), "A subject's recordings disagree on label -- dataset assumption violated"
    agg["pred_from_mean_proba"] = (agg["proba_mean"] >= 0.5).astype(int)
    return agg


def run():
    raw = clean_dataset(load_dataset())
    X_df, y, groups = split_features_target_groups(raw, dataset="sakar")

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
    train_idx, test_idx = next(splitter.split(X_df, y, groups))
    groups_tr, groups_te = groups.iloc[train_idx], groups.iloc[test_idx]
    y_tr, y_te = y.iloc[train_idx], y.iloc[test_idx]

    X_tr_raw, X_te_raw = X_df.iloc[train_idx], X_df.iloc[test_idx]
    scaler = StandardScaler()
    X_tr_scaled = pd.DataFrame(scaler.fit_transform(X_tr_raw), columns=X_df.columns, index=X_tr_raw.index)
    X_te_scaled = pd.DataFrame(scaler.transform(X_te_raw), columns=X_df.columns, index=X_te_raw.index)
    ranking = get_ranking("mrmr", X_tr_scaled, y_tr, k=K)
    feats = ranking[:K]
    Xtr = X_tr_scaled[feats].values
    Xte = X_te_scaled[feats].values

    print(f"Test set: {len(y_te)} recordings, {groups_te.nunique()} subjects")

    t0 = time.time()
    stack = build_stack(Xtr, y_tr, groups_tr)
    print(f"Stack built ({time.time()-t0:.1f}s)")

    pred = stack.predict(Xte)
    proba = stack.predict_proba(Xte)[:, 1]

    print("\n=== RECORDING-LEVEL (current production unit of measurement) ===")
    rec_metrics = evaluate_predictions(y_te.values, pred, y_proba=proba)
    for k in ["accuracy", "precision", "recall", "specificity", "f1", "roc_auc"]:
        print(f"  {k}: {rec_metrics[k]:.4f}")

    agg = aggregate_to_subject_level(y_te.values, pred, proba, groups_te)

    print("\n=== SUBJECT-LEVEL, majority vote of 3 recordings' hard predictions ===")
    subj_metrics_majority = evaluate_predictions(agg["y_true"].values, agg["pred_majority"].values,
                                                  y_proba=agg["proba_mean"].values)
    for k in ["accuracy", "precision", "recall", "specificity", "f1", "roc_auc"]:
        print(f"  {k}: {subj_metrics_majority[k]:.4f}")

    print("\n=== SUBJECT-LEVEL, threshold on MEAN probability across 3 recordings ===")
    subj_metrics_meanproba = evaluate_predictions(agg["y_true"].values, agg["pred_from_mean_proba"].values,
                                                   y_proba=agg["proba_mean"].values)
    for k in ["accuracy", "precision", "recall", "specificity", "f1", "roc_auc"]:
        print(f"  {k}: {subj_metrics_meanproba[k]:.4f}")

    print(f"\nRecordings per subject in test set: {agg['n_recordings'].value_counts().to_dict()}")

    comp = pd.DataFrame({
        "recording_level": {k: rec_metrics[k] for k in ["accuracy", "precision", "recall", "specificity", "f1", "roc_auc"]},
        "subject_level_majority_vote": {k: subj_metrics_majority[k] for k in ["accuracy", "precision", "recall", "specificity", "f1", "roc_auc"]},
        "subject_level_mean_proba": {k: subj_metrics_meanproba[k] for k in ["accuracy", "precision", "recall", "specificity", "f1", "roc_auc"]},
    }).T
    print("\n=== COMPARISON ===")
    print(comp.round(4))
    return comp


if __name__ == "__main__":
    run()
