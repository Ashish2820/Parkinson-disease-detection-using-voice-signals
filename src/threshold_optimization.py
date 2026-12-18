"""Threshold optimization for the deployed 6-member stacking ensemble.

Motivation: src/nested_cv_full_metrics.py found specificity (59.1% +- 14.0%)
far weaker and more volatile than sensitivity (95.5% +- 2.1%) at the default
0.5 cutoff — expected given the 74.6%/25.4% PD/Healthy class imbalance, but
worth addressing rather than leaving untuned.

Protocol (threshold chosen WITHOUT ever touching the outer test fold):
  for each of 5 outer GroupKFold folds:
    outer-train subjects -> further subject-grouped 80/20 split into
      (fit-train, threshold-val)
    fit the stack on fit-train
    sweep thresholds on threshold-val predictions, pick the one maximizing
      Youden's J = sensitivity + specificity - 1 (standard threshold-
      selection criterion for imbalanced medical screening — treats
      sensitivity and specificity as equally important, rather than
      defaulting to whichever the model is already biased toward)
    refit the stack on the FULL outer-train (fit-train + threshold-val)
    evaluate BOTH the default 0.5 threshold and the chosen threshold on the
      untouched outer test fold, for a direct paired comparison
"""
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler

from src.preprocessing import load_raw_Xyg
from src.feature_selection import get_ranking
from src.tuning import PARAM_GRIDS, BASE_ESTIMATORS
from src.torch_ann import BaggedTorchANNClassifier
from src.evaluate import evaluate_predictions

K = 150
OUTER_SPLITS = 5
INNER_SPLITS = 3
RANDOM_STATE = 42
BAGGED_ANN_PARAMS = dict(hidden_sizes=(128, 64, 32), dropout=0.5, lr=0.0005, n_estimators=5)
THRESHOLD_GRID = np.arange(0.30, 0.71, 0.05)


def tune(name, X, y, groups):
    estimator = BASE_ESTIMATORS[name](RANDOM_STATE)
    grid = PARAM_GRIDS[name]
    cv = list(GroupKFold(n_splits=INNER_SPLITS).split(X, y, groups))
    search = RandomizedSearchCV(estimator, param_distributions=grid, n_iter=10, cv=cv,
                                 scoring="f1", random_state=RANDOM_STATE, n_jobs=1)
    search.fit(X, y)
    return search.best_estimator_


def fit_stack(Xtr, y_tr, groups_tr):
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


def best_threshold_by_youden(y_val, proba_val):
    best_j, best_t = -1, 0.5
    for t in THRESHOLD_GRID:
        pred = (proba_val >= t).astype(int)
        m = evaluate_predictions(y_val, pred)
        j = m["recall"] + m["specificity"] - 1
        if j > best_j:
            best_j, best_t = j, t
    return best_t


def run():
    X, y, groups = load_raw_Xyg()
    outer_cv = GroupKFold(n_splits=OUTER_SPLITS)
    rows = []
    fold_num = 0
    t_start = time.time()

    for train_idx, test_idx in outer_cv.split(X, y, groups):
        fold_num += 1
        X_tr_raw, X_te_raw = X.iloc[train_idx], X.iloc[test_idx]
        y_tr_full, y_te = y.iloc[train_idx], y.iloc[test_idx]
        groups_tr_full = groups.iloc[train_idx]

        scaler = StandardScaler()
        X_tr_full = pd.DataFrame(scaler.fit_transform(X_tr_raw), columns=X.columns, index=X_tr_raw.index)
        X_te = pd.DataFrame(scaler.transform(X_te_raw), columns=X.columns, index=X_te_raw.index)

        ranking = get_ranking("mrmr", X_tr_full, y_tr_full, k=K)
        feats = ranking[:K]
        Xtr_full_k, Xte_k = X_tr_full[feats].values, X_te[feats].values

        # Carve a subject-grouped validation split from THIS FOLD'S training
        # data only, purely to pick a threshold -- the outer test fold is
        # never touched until final scoring below.
        splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
        fit_idx, val_idx = next(splitter.split(Xtr_full_k, y_tr_full.values, groups_tr_full.values))
        Xfit, Xval = Xtr_full_k[fit_idx], Xtr_full_k[val_idx]
        yfit, yval = y_tr_full.values[fit_idx], y_tr_full.values[val_idx]
        groups_fit = groups_tr_full.values[fit_idx]

        t0 = time.time()
        stack_for_threshold = fit_stack(Xfit, yfit, groups_fit)
        proba_val = stack_for_threshold.predict_proba(Xval)[:, 1]
        chosen_t = best_threshold_by_youden(yval, proba_val)
        print(f"fold {fold_num}: chosen threshold = {chosen_t:.2f} ({time.time()-t0:.1f}s)")

        # Refit on the FULL outer-training fold (fit + val subjects) for the
        # final model, same as every other script in this project does.
        final_stack = fit_stack(Xtr_full_k, y_tr_full.values, groups_tr_full.values)
        proba_test = final_stack.predict_proba(Xte_k)[:, 1]

        pred_default = (proba_test >= 0.5).astype(int)
        pred_optimized = (proba_test >= chosen_t).astype(int)
        m_default = evaluate_predictions(y_te, pred_default, y_proba=proba_test)
        m_optimized = evaluate_predictions(y_te, pred_optimized, y_proba=proba_test)

        rows.append({"fold": fold_num, "threshold": 0.5, "variant": "default", **m_default})
        rows.append({"fold": fold_num, "threshold": chosen_t, "variant": "optimized", **m_optimized})
        print(f"fold {fold_num} default(0.5): acc={m_default['accuracy']:.3f} spec={m_default['specificity']:.3f} "
              f"sens={m_default['recall']:.3f}")
        print(f"fold {fold_num} optimized({chosen_t:.2f}): acc={m_optimized['accuracy']:.3f} "
              f"spec={m_optimized['specificity']:.3f} sens={m_optimized['recall']:.3f} "
              f"({time.time()-t0:.1f}s total)")

    df = pd.DataFrame(rows)
    df.to_csv("results/threshold_optimization_results.csv", index=False)
    print(f"\nTotal time: {time.time()-t_start:.1f}s")
    summary = df.groupby("variant")[["accuracy", "precision", "recall", "specificity", "f1", "roc_auc", "pr_auc"]].agg(["mean", "std"])
    print("\n=== Default (0.5) vs. Youden-optimized threshold, paired across 5 outer folds ===")
    print(summary.round(4))
    print("\nChosen thresholds per fold:", df[df.variant == "optimized"]["threshold"].tolist())
    return df


if __name__ == "__main__":
    run()
