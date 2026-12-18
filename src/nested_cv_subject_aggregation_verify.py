# -*- coding: utf-8 -*-
"""Full verification: does subject-level aggregation (majority vote / mean
probability across each subject's 3 recordings) hold up under proper 5-fold
subject-grouped nested cross-validation, not just the single promising
split in check_subject_level_aggregation.py?

Same outer/inner fold structure, same grids, same n_iter as production
(src/nested_cv.py): OUTER_SPLITS=5, INNER_SPLITS=3, n_iter=10 per base
learner, mRMR k=150. The ONLY difference from production is that each
outer fold's recording-level test predictions are additionally aggregated
to one prediction per subject before scoring, and both units are reported.

Read-only reuse of existing helpers. Does not modify src/, results/*.pkl,
or results/final_config.json.
"""
import sys
import time

sys.path.insert(0, ".")

import numpy as np
import pandas as pd
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler

from src.preprocessing import load_dataset, clean_dataset, split_features_target_groups
from src.feature_selection import get_ranking
from src.tuning import PARAM_GRIDS, BASE_ESTIMATORS
from src.torch_ann import BaggedTorchANNClassifier
from src.evaluate import evaluate_predictions

K = 150
RANDOM_STATE = 42
OUTER_SPLITS = 5
INNER_SPLITS = 3
BAGGED_ANN_PARAMS = dict(hidden_sizes=(128, 64, 32), dropout=0.5, lr=0.0005, n_estimators=5)


def tune(name, X, y, groups):
    estimator = BASE_ESTIMATORS[name](RANDOM_STATE)
    grid = PARAM_GRIDS[name]
    cv = list(GroupKFold(n_splits=INNER_SPLITS).split(X, y, groups))
    search = RandomizedSearchCV(estimator, param_distributions=grid, n_iter=10, cv=cv,
                                 scoring="f1", random_state=RANDOM_STATE, n_jobs=1)
    search.fit(X, y)
    return search.best_estimator_


def build_stack(Xtr, y_tr, groups_tr):
    knn = tune("KNN", Xtr, y_tr, groups_tr)
    dt = tune("DecisionTree", Xtr, y_tr, groups_tr)
    lr = tune("LogisticRegression", Xtr, y_tr, groups_tr)
    svm = tune("SVM", Xtr, y_tr, groups_tr)
    gb = tune("GradientBoosting", Xtr, y_tr, groups_tr)
    bagged_ann = BaggedTorchANNClassifier(random_state=RANDOM_STATE, **BAGGED_ANN_PARAMS)
    bagged_ann.fit(Xtr, y_tr)

    cv_splits = list(GroupKFold(n_splits=INNER_SPLITS).split(Xtr, y_tr, groups_tr))
    stack = StackingClassifier(
        estimators=[("KNN", knn), ("DecisionTree", dt), ("LogisticRegression", lr),
                    ("SVM", svm), ("GradientBoosting", gb), ("BaggedANN", bagged_ann)],
        final_estimator=LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
        cv=cv_splits, n_jobs=1,
    )
    stack.fit(Xtr, y_tr)
    return stack


def aggregate_to_subject_level(y_te, pred, proba, groups_te):
    df = pd.DataFrame({"subject": groups_te, "y_true": y_te, "pred": pred, "proba": proba})
    agg = df.groupby("subject").agg(
        y_true=("y_true", "first"),
        label_agreement=("y_true", lambda s: s.nunique() == 1),
        pred_majority=("pred", lambda s: int(s.mean() >= 0.5)),
        proba_mean=("proba", "mean"),
    )
    assert agg["label_agreement"].all(), "A subject's recordings disagree on label"
    return agg


METRIC_COLS = ["accuracy", "precision", "recall", "specificity", "f1", "roc_auc"]


def run():
    raw = clean_dataset(load_dataset())
    X_df, y, groups = split_features_target_groups(raw, dataset="sakar")

    outer_cv = GroupKFold(n_splits=OUTER_SPLITS)
    rec_fold_metrics = []
    subj_fold_metrics = []

    for fold_i, (train_idx, test_idx) in enumerate(outer_cv.split(X_df, y, groups)):
        t0 = time.time()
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

        stack = build_stack(Xtr, y_tr.values, groups_tr.values)
        pred = stack.predict(Xte)
        proba = stack.predict_proba(Xte)[:, 1]

        rec_m = evaluate_predictions(y_te.values, pred, y_proba=proba)
        rec_fold_metrics.append(rec_m)

        agg = aggregate_to_subject_level(y_te.values, pred, proba, groups_te.values)
        subj_m = evaluate_predictions(agg["y_true"].values, agg["pred_majority"].values,
                                       y_proba=agg["proba_mean"].values)
        subj_fold_metrics.append(subj_m)

        print(f"Fold {fold_i} ({time.time()-t0:.1f}s): "
              f"recording acc={rec_m['accuracy']:.3f} f1={rec_m['f1']:.3f} spec={rec_m['specificity']:.3f} | "
              f"subject acc={subj_m['accuracy']:.3f} f1={subj_m['f1']:.3f} spec={subj_m['specificity']:.3f} "
              f"(n_subjects_test={len(agg)})")

    def summarize(fold_list, label):
        print(f"\n=== {label}: mean +/- std across {OUTER_SPLITS} outer folds ===")
        summary = {}
        for c in METRIC_COLS:
            vals = np.array([m[c] for m in fold_list], dtype=float)
            summary[c] = (float(np.nanmean(vals)), float(np.nanstd(vals)))
            print(f"  {c}: {summary[c][0]:.4f} +/- {summary[c][1]:.4f}")
        return summary

    rec_summary = summarize(rec_fold_metrics, "RECORDING-LEVEL (nested CV)")
    subj_summary = summarize(subj_fold_metrics, "SUBJECT-LEVEL AGGREGATED (nested CV)")

    print("\n=== Existing deployed baseline for reference (same protocol family) ===")
    print("  Stacking ensemble, recording-level nested CV: accuracy=0.8582 +/- 0.0379, f1=0.9092 +/- 0.0249")

    return rec_summary, subj_summary


if __name__ == "__main__":
    run()
