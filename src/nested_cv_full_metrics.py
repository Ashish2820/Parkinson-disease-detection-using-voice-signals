"""Full 5-fold subject-grouped nested-CV evaluation of the currently deployed
6-member stacking ensemble (KNN, DecisionTree, LogisticRegression, SVM,
GradientBoosting, BaggedANN; mRMR, k=150) — now also capturing predict_proba
so evaluate_predictions can report specificity, ROC-AUC, and PR-AUC, which
were missing from every earlier run in this project (src/evaluate.py only
computed accuracy/precision/recall/F1 until now).

Same base-learner tuning approach as src/check_stacking_xgb_verify.py's
baseline path — this is a fresh, honest 5-fold run, not a reuse of past
numbers, since past runs never captured probabilities.
"""
import json
import time
import pandas as pd
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, RandomizedSearchCV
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


def tune(name, X, y, groups):
    estimator = BASE_ESTIMATORS[name](RANDOM_STATE)
    grid = PARAM_GRIDS[name]
    cv = list(GroupKFold(n_splits=INNER_SPLITS).split(X, y, groups))
    search = RandomizedSearchCV(estimator, param_distributions=grid, n_iter=10, cv=cv,
                                 scoring="f1", random_state=RANDOM_STATE, n_jobs=1)
    search.fit(X, y)
    return search.best_estimator_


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

        ranking = get_ranking("mrmr", X_tr, y_tr, k=K)
        feats = ranking[:K]
        Xtr, Xte = X_tr[feats].values, X_te[feats].values

        t0 = time.time()
        knn = tune("KNN", Xtr, y_tr.values, groups_tr.values)
        dt = tune("DecisionTree", Xtr, y_tr.values, groups_tr.values)
        lr = tune("LogisticRegression", Xtr, y_tr.values, groups_tr.values)
        svm = tune("SVM", Xtr, y_tr.values, groups_tr.values)
        gb = tune("GradientBoosting", Xtr, y_tr.values, groups_tr.values)
        bagged_ann = BaggedTorchANNClassifier(random_state=RANDOM_STATE, **BAGGED_ANN_PARAMS)
        bagged_ann.fit(Xtr, y_tr.values)
        print(f"fold {fold_num}: base learners tuned ({time.time()-t0:.1f}s)")

        cv_splits = list(GroupKFold(n_splits=INNER_SPLITS).split(Xtr, y_tr.values, groups_tr.values))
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
        rows.append({"fold": fold_num, "model": "StackingEnsemble6", **metrics})
        print(f"fold {fold_num} StackingEnsemble6: acc={metrics['accuracy']:.3f} f1={metrics['f1']:.3f} "
              f"spec={metrics['specificity']:.3f} roc_auc={metrics['roc_auc']:.3f} "
              f"pr_auc={metrics['pr_auc']:.3f} ({time.time()-t0:.1f}s total)")

    df = pd.DataFrame(rows)
    df.to_csv("results/stacking_full_metrics_results.csv", index=False)
    print(f"\nTotal time: {time.time()-t_start:.1f}s")
    summary = df[["accuracy", "precision", "recall", "specificity", "f1", "roc_auc", "pr_auc"]].agg(["mean", "std"])
    print("\n=== StackingEnsemble6 full metrics (5-fold subject-grouped nested CV) ===")
    print(summary.round(4))
    return df


if __name__ == "__main__":
    run()
