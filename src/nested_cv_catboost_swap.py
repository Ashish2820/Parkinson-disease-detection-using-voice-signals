"""Full 5-fold subject-grouped nested-CV verification: does swapping
GradientBoosting (HistGradientBoostingClassifier) for CatBoost in the
6-member stacking ensemble genuinely improve on the currently deployed
baseline, or is it a false positive like the RF/XGBoost/LightGBM swaps
before it?

Quick single-split check (src/check_stack_more_models.py) showed +1.3pt
accuracy / +0.7pt F1 for this swap — promising, but per this project's own
rule, a single-split result is a hypothesis, not a result. Both variants
are computed per fold, from the same tuned shared base learners (KNN,
DecisionTree, LogisticRegression, SVM, BaggedANN) and the same outer/inner
splits, so the comparison is as close to apples-to-apples as possible —
same approach as src/nested_cv_lightgbm_swap.py.
"""
import time
import pandas as pd
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from catboost import CatBoostClassifier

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

CATBOOST_GRID = {
    "iterations": [100, 200, 300],
    "depth": [3, 5, 7],
    "learning_rate": [0.01, 0.05, 0.1],
    "l2_leaf_reg": [1, 3, 5, 7],
}


def tune(name, X, y, groups):
    estimator = BASE_ESTIMATORS[name](RANDOM_STATE)
    grid = PARAM_GRIDS[name]
    cv = list(GroupKFold(n_splits=INNER_SPLITS).split(X, y, groups))
    search = RandomizedSearchCV(estimator, param_distributions=grid, n_iter=10, cv=cv,
                                 scoring="f1", random_state=RANDOM_STATE, n_jobs=1)
    search.fit(X, y)
    return search.best_estimator_


def tune_catboost(X, y, groups):
    cv = list(GroupKFold(n_splits=INNER_SPLITS).split(X, y, groups))
    search = RandomizedSearchCV(
        CatBoostClassifier(random_state=RANDOM_STATE, verbose=False),
        CATBOOST_GRID, n_iter=12, cv=cv, scoring="f1", random_state=RANDOM_STATE, n_jobs=1,
    )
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
        cb = tune_catboost(Xtr, y_tr.values, groups_tr.values)
        bagged_ann = BaggedTorchANNClassifier(random_state=RANDOM_STATE, **BAGGED_ANN_PARAMS)
        bagged_ann.fit(Xtr, y_tr.values)
        print(f"fold {fold_num}: base learners tuned ({time.time()-t0:.1f}s)")

        cv_splits = list(GroupKFold(n_splits=INNER_SPLITS).split(Xtr, y_tr.values, groups_tr.values))
        shared = [("KNN", knn), ("DecisionTree", dt), ("LogisticRegression", lr), ("SVM", svm), ("BaggedANN", bagged_ann)]

        variants = {
            "StackingEnsemble6_baseline_GB": shared + [("GradientBoosting", gb)],
            "StackingEnsemble6_CatBoost": shared + [("CatBoost", cb)],
        }
        for variant_name, estimators in variants.items():
            tv0 = time.time()
            stack = StackingClassifier(
                estimators=estimators,
                final_estimator=LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
                cv=cv_splits, n_jobs=1,
            )
            stack.fit(Xtr, y_tr.values)
            pred = stack.predict(Xte)
            proba = stack.predict_proba(Xte)[:, 1]
            metrics = evaluate_predictions(y_te, pred, y_proba=proba)
            rows.append({"fold": fold_num, "variant": variant_name, **metrics})
            print(f"fold {fold_num} {variant_name}: acc={metrics['accuracy']:.3f} f1={metrics['f1']:.3f} "
                  f"spec={metrics['specificity']:.3f} roc_auc={metrics['roc_auc']:.3f} ({time.time()-tv0:.1f}s)")

    df = pd.DataFrame(rows)
    df.to_csv("results/nested_cv_catboost_swap_results.csv", index=False)
    print(f"\nTotal time: {time.time()-t_start:.1f}s")
    summary = df.groupby("variant")[["accuracy", "precision", "recall", "specificity", "f1", "roc_auc", "pr_auc"]].agg(["mean", "std"])
    print("\n=== Baseline (GradientBoosting) vs. CatBoost swap — 5-fold subject-grouped nested CV ===")
    print(summary.round(4))
    return df


if __name__ == "__main__":
    run()
