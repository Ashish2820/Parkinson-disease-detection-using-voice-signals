"""Full nested-CV verification (5-fold subject-grouped, not a single lucky
split) of the one promising lead from src/check_stack_rf_xgb.py: does
swapping GradientBoosting for XGBoost in the 6-member stack (keeping KNN,
DecisionTree, LogisticRegression, SVM, BaggedANN unchanged) genuinely beat
the currently-deployed StackingEnsemble6 (85.8% accuracy / 90.9% F1)?

Both variants are evaluated on the SAME 5 outer folds so the comparison is
paired/fair, following the same discipline as every other verification
script in this project (check_bagged_ann.py, check_stacking_subset.py, etc).
"""
import json
import time
import pandas as pd
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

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
XGB_GRID = {
    "n_estimators": [100, 200, 300],
    "max_depth": [2, 3, 4, 6],
    "learning_rate": [0.01, 0.05, 0.1, 0.2],
    "subsample": [0.6, 0.8, 1.0],
    "colsample_bytree": [0.6, 0.8, 1.0],
    "reg_lambda": [0.5, 1.0, 2.0],
}


def tune(name, X, y, groups):
    estimator = BASE_ESTIMATORS[name](RANDOM_STATE)
    grid = PARAM_GRIDS[name]
    cv = list(GroupKFold(n_splits=INNER_SPLITS).split(X, y, groups))
    search = RandomizedSearchCV(estimator, param_distributions=grid, n_iter=10, cv=cv,
                                 scoring="f1", random_state=RANDOM_STATE, n_jobs=1)
    search.fit(X, y)
    return search.best_estimator_


def tune_xgb(X, y, groups):
    cv = list(GroupKFold(n_splits=INNER_SPLITS).split(X, y, groups))
    n_pos, n_neg = (y == 1).sum(), (y == 0).sum()
    search = RandomizedSearchCV(
        XGBClassifier(random_state=RANDOM_STATE, eval_metric="logloss", scale_pos_weight=n_neg / n_pos),
        XGB_GRID, n_iter=12, cv=cv, scoring="f1", random_state=RANDOM_STATE, n_jobs=1,
    )
    search.fit(X, y)
    return search.best_estimator_, search.best_params_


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
        xgb, xgb_params = tune_xgb(Xtr, y_tr.values, groups_tr.values)
        bagged_ann = BaggedTorchANNClassifier(random_state=RANDOM_STATE, **BAGGED_ANN_PARAMS)
        bagged_ann.fit(Xtr, y_tr.values)
        print(f"fold {fold_num}: base learners tuned ({time.time()-t0:.1f}s)")

        cv_splits = list(GroupKFold(n_splits=INNER_SPLITS).split(Xtr, y_tr.values, groups_tr.values))

        for variant_name, estimators in [
            ("StackingEnsemble6_baseline", [("KNN", knn), ("DecisionTree", dt), ("LogisticRegression", lr),
                                             ("SVM", svm), ("GradientBoosting", gb), ("BaggedANN", bagged_ann)]),
            ("StackingEnsemble6_XGB", [("KNN", knn), ("DecisionTree", dt), ("LogisticRegression", lr),
                                        ("SVM", svm), ("XGBoost", xgb), ("BaggedANN", bagged_ann)]),
        ]:
            t0 = time.time()
            stack = StackingClassifier(
                estimators=estimators,
                final_estimator=LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
                cv=cv_splits, n_jobs=1,
            )
            stack.fit(Xtr, y_tr.values)
            pred = stack.predict(Xte)
            metrics = evaluate_predictions(y_te, pred)
            rows.append({"fold": fold_num, "variant": variant_name,
                         "xgb_params": json.dumps(xgb_params, default=str) if "XGB" in variant_name else "",
                         **metrics})
            print(f"fold {fold_num} {variant_name}: acc={metrics['accuracy']:.3f} f1={metrics['f1']:.3f} "
                  f"({time.time()-t0:.1f}s)")

    df = pd.DataFrame(rows)
    df.to_csv("results/stacking_xgb_verify_results.csv", index=False)
    print(f"\nTotal time: {time.time()-t_start:.1f}s")
    summary = df.groupby("variant")[["accuracy", "precision", "recall", "f1"]].agg(["mean", "std"])
    print("\n=== Full 5-fold nested-CV comparison ===")
    print(summary.round(4))
    return df


if __name__ == "__main__":
    run()
