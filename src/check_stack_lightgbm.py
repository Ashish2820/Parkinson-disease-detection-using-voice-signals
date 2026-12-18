"""Quick check (single subject-grouped 80/20 split): does LightGBM -- a
gradient-boosting variant never tried in this project (distinct from the
already-rejected RandomForest/XGBoost additions: leaf-wise growth instead of
level-wise, different regularization defaults) -- improve the stacking
ensemble, either as an added/swapped base learner or as a non-linear
meta-learner in place of Logistic Regression?

Base learners (KNN, DecisionTree, LogisticRegression, SVM, GradientBoosting,
BaggedANN) are tuned once and reused, same approach as
check_stack_rf_xgb.py, so only the stack composition/meta-learner varies
between variants tested. Promising results here still need full 5-fold
nested-CV verification before being trusted or deployed.
"""
import time
import pandas as pd
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from lightgbm import LGBMClassifier

from src.preprocessing import load_raw_Xyg
from src.feature_selection import get_ranking
from src.tuning import PARAM_GRIDS, BASE_ESTIMATORS
from src.torch_ann import BaggedTorchANNClassifier
from src.evaluate import evaluate_predictions

K = 150
RANDOM_STATE = 42
BAGGED_ANN_PARAMS = dict(hidden_sizes=(128, 64, 32), dropout=0.5, lr=0.0005, n_estimators=5)

LGBM_GRID = {
    "n_estimators": [100, 200, 300, 500],
    "max_depth": [3, 5, 8, -1],
    "num_leaves": [15, 31, 63],
    "learning_rate": [0.01, 0.05, 0.1, 0.2],
    "subsample": [0.6, 0.8, 1.0],
    "colsample_bytree": [0.6, 0.8, 1.0],
    "reg_lambda": [0.0, 0.5, 1.0, 2.0],
    "class_weight": [None, "balanced"],
}


def tune(name, X, y, groups):
    estimator = BASE_ESTIMATORS[name](RANDOM_STATE)
    grid = PARAM_GRIDS[name]
    cv = list(GroupKFold(n_splits=3).split(X, y, groups))
    search = RandomizedSearchCV(estimator, param_distributions=grid, n_iter=10, cv=cv,
                                 scoring="f1", random_state=RANDOM_STATE, n_jobs=1)
    search.fit(X, y)
    return search.best_estimator_


def tune_lgbm(X, y, groups):
    cv = list(GroupKFold(n_splits=3).split(X, y, groups))
    search = RandomizedSearchCV(
        LGBMClassifier(random_state=RANDOM_STATE, verbosity=-1),
        LGBM_GRID, n_iter=15, cv=cv, scoring="f1", random_state=RANDOM_STATE, n_jobs=1,
    )
    search.fit(X, y)
    return search.best_estimator_, search.best_params_


def run():
    X, y, groups = load_raw_Xyg()
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
    train_idx, test_idx = next(splitter.split(X, y, groups))
    X_tr_raw, X_te_raw = X.iloc[train_idx], X.iloc[test_idx]
    y_tr, y_te = y.iloc[train_idx], y.iloc[test_idx]
    groups_tr = groups.iloc[train_idx]

    scaler = StandardScaler()
    X_tr = pd.DataFrame(scaler.fit_transform(X_tr_raw), columns=X.columns, index=X_tr_raw.index)
    X_te = pd.DataFrame(scaler.transform(X_te_raw), columns=X.columns, index=X_te_raw.index)

    ranking = get_ranking("mrmr", X_tr, y_tr, k=K)
    feats = ranking[:K]
    Xtr, Xte = X_tr[feats].values, X_te[feats].values

    print("Tuning base learners (shared across all stack variants below)...")
    t0 = time.time()
    knn = tune("KNN", Xtr, y_tr.values, groups_tr.values)
    dt = tune("DecisionTree", Xtr, y_tr.values, groups_tr.values)
    lr = tune("LogisticRegression", Xtr, y_tr.values, groups_tr.values)
    svm = tune("SVM", Xtr, y_tr.values, groups_tr.values)
    gb = tune("GradientBoosting", Xtr, y_tr.values, groups_tr.values)
    print(f"  5 existing base learners tuned ({time.time()-t0:.1f}s)")

    lgbm, lgbm_params = tune_lgbm(Xtr, y_tr.values, groups_tr.values)
    print(f"  LightGBM tuned: {lgbm_params}")
    print(f"  ({time.time()-t0:.1f}s total)")

    bagged_ann = BaggedTorchANNClassifier(random_state=RANDOM_STATE, **BAGGED_ANN_PARAMS)
    bagged_ann.fit(Xtr, y_tr.values)
    print(f"  bagged ANN fit ({time.time()-t0:.1f}s total)")

    cv_splits = list(GroupKFold(n_splits=3).split(Xtr, y_tr.values, groups_tr.values))
    base6 = [("KNN", knn), ("DecisionTree", dt), ("LogisticRegression", lr),
             ("SVM", svm), ("GradientBoosting", gb), ("BaggedANN", bagged_ann)]

    variants = {
        "baseline_6member_LRmeta": (base6, LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
        "7member_+LightGBM_LRmeta": (base6 + [("LightGBM", lgbm)], LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
        "swap_GB_for_LightGBM_LRmeta": (
            [("KNN", knn), ("DecisionTree", dt), ("LogisticRegression", lr),
             ("SVM", svm), ("LightGBM", lgbm), ("BaggedANN", bagged_ann)],
            LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
        ),
        "baseline_6member_LightGBMmeta": (base6, LGBMClassifier(random_state=RANDOM_STATE, verbosity=-1, n_estimators=100, max_depth=3)),
    }

    rows = []
    for name, (estimators, meta) in variants.items():
        t0 = time.time()
        stack = StackingClassifier(estimators=estimators, final_estimator=meta, cv=cv_splits, n_jobs=1)
        stack.fit(Xtr, y_tr.values)
        pred = stack.predict(Xte)
        metrics = evaluate_predictions(y_te, pred)
        rows.append({"variant": name, **metrics})
        print(f"{name}: acc={metrics['accuracy']:.3f} f1={metrics['f1']:.3f} ({time.time()-t0:.1f}s)")

    # Standalone LightGBM, for reference against the stack.
    t0 = time.time()
    pred = lgbm.predict(Xte)
    metrics = evaluate_predictions(y_te, pred)
    rows.append({"variant": "standalone_LightGBM", **metrics})
    print(f"standalone_LightGBM: acc={metrics['accuracy']:.3f} f1={metrics['f1']:.3f} ({time.time()-t0:.1f}s)")

    df = pd.DataFrame(rows).sort_values("f1", ascending=False)
    df.to_csv("results/stack_lightgbm_check.csv", index=False)
    print("\n=== Quick single-split comparison (needs full nested-CV verification if promising) ===")
    print(df.to_string(index=False))
    return df


if __name__ == "__main__":
    run()
