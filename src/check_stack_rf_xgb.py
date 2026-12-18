"""Quick check (single subject-grouped 80/20 split): does adding Random
Forest and/or XGBoost — the one model family never tried in this project —
improve the stacking ensemble? Identified as the highest-expected-value
untried lever in the technical audit (everything else: SMOTE, passthrough,
bagged KNN, more subjects via dataset combination, chi2/anova/mrmr sweep,
were all already tested and either adopted or rejected with evidence).

Base learners (KNN, DecisionTree, LogisticRegression, SVM, GradientBoosting)
are tuned once and reused, same approach as check_stack_passthrough_baggedknn.py,
so only the stack composition/meta-learner varies between variants tested.
Promising results here still need full 5-fold nested-CV verification before
being trusted or deployed.
"""
import time
import pandas as pd
from sklearn.ensemble import StackingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.preprocessing import load_raw_Xyg
from src.feature_selection import get_ranking
from src.tuning import PARAM_GRIDS, BASE_ESTIMATORS
from src.torch_ann import BaggedTorchANNClassifier
from src.evaluate import evaluate_predictions

K = 150
RANDOM_STATE = 42
BAGGED_ANN_PARAMS = dict(hidden_sizes=(128, 64, 32), dropout=0.5, lr=0.0005, n_estimators=5)

RF_GRID = {
    "n_estimators": [200, 400, 600],
    "max_depth": [None, 5, 10, 20],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
    "max_features": ["sqrt", "log2", 0.3],
    "class_weight": [None, "balanced"],
}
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
    cv = list(GroupKFold(n_splits=3).split(X, y, groups))
    search = RandomizedSearchCV(estimator, param_distributions=grid, n_iter=10, cv=cv,
                                 scoring="f1", random_state=RANDOM_STATE, n_jobs=1)
    search.fit(X, y)
    return search.best_estimator_


def tune_rf_xgb(X, y, groups):
    cv = list(GroupKFold(n_splits=3).split(X, y, groups))
    rf_search = RandomizedSearchCV(RandomForestClassifier(random_state=RANDOM_STATE), RF_GRID,
                                    n_iter=12, cv=cv, scoring="f1", random_state=RANDOM_STATE, n_jobs=1)
    rf_search.fit(X, y)
    n_pos = (y == 1).sum()
    n_neg = (y == 0).sum()
    xgb_search = RandomizedSearchCV(
        XGBClassifier(random_state=RANDOM_STATE, eval_metric="logloss",
                       scale_pos_weight=n_neg / n_pos),
        XGB_GRID, n_iter=12, cv=cv, scoring="f1", random_state=RANDOM_STATE, n_jobs=1,
    )
    xgb_search.fit(X, y)
    return rf_search.best_estimator_, xgb_search.best_estimator_, rf_search.best_params_, xgb_search.best_params_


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

    rf, xgb, rf_params, xgb_params = tune_rf_xgb(Xtr, y_tr.values, groups_tr.values)
    print(f"  RandomForest tuned: {rf_params}")
    print(f"  XGBoost tuned: {xgb_params}")
    print(f"  RF + XGB tuned ({time.time()-t0:.1f}s total)")

    bagged_ann = BaggedTorchANNClassifier(random_state=RANDOM_STATE, **BAGGED_ANN_PARAMS)
    bagged_ann.fit(Xtr, y_tr.values)
    print(f"  bagged ANN fit ({time.time()-t0:.1f}s total)")

    cv_splits = list(GroupKFold(n_splits=3).split(Xtr, y_tr.values, groups_tr.values))
    base6 = [("KNN", knn), ("DecisionTree", dt), ("LogisticRegression", lr),
             ("SVM", svm), ("GradientBoosting", gb), ("BaggedANN", bagged_ann)]

    variants = {
        "baseline_6member": base6,
        "7member_+RF": base6 + [("RandomForest", rf)],
        "7member_+XGB": base6 + [("XGBoost", xgb)],
        "8member_+RF+XGB": base6 + [("RandomForest", rf), ("XGBoost", xgb)],
        "swap_DT_for_RF": [("KNN", knn), ("RandomForest", rf), ("LogisticRegression", lr),
                            ("SVM", svm), ("GradientBoosting", gb), ("BaggedANN", bagged_ann)],
        "swap_GB_for_XGB": [("KNN", knn), ("DecisionTree", dt), ("LogisticRegression", lr),
                             ("SVM", svm), ("XGBoost", xgb), ("BaggedANN", bagged_ann)],
    }

    rows = []
    for name, estimators in variants.items():
        t0 = time.time()
        stack = StackingClassifier(
            estimators=estimators,
            final_estimator=LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
            cv=cv_splits, n_jobs=1,
        )
        stack.fit(Xtr, y_tr.values)
        pred = stack.predict(Xte)
        metrics = evaluate_predictions(y_te, pred)
        rows.append({"variant": name, "meta_learner": "LogisticRegression", **metrics})
        print(f"{name}: acc={metrics['accuracy']:.3f} f1={metrics['f1']:.3f} ({time.time()-t0:.1f}s)")

    # Best composition so far also tried with a linear-SVM meta-learner.
    best_variant_name = pd.DataFrame(rows).sort_values("f1", ascending=False).iloc[0]["variant"]
    best_estimators = variants[best_variant_name]
    t0 = time.time()
    stack_svm_meta = StackingClassifier(
        estimators=best_estimators,
        final_estimator=SVC(kernel="linear", probability=True, random_state=RANDOM_STATE),
        cv=cv_splits, n_jobs=1,
    )
    stack_svm_meta.fit(Xtr, y_tr.values)
    pred = stack_svm_meta.predict(Xte)
    metrics = evaluate_predictions(y_te, pred)
    rows.append({"variant": f"{best_variant_name}_LinearSVMmeta", "meta_learner": "LinearSVM", **metrics})
    print(f"{best_variant_name}_LinearSVMmeta: acc={metrics['accuracy']:.3f} f1={metrics['f1']:.3f} ({time.time()-t0:.1f}s)")

    df = pd.DataFrame(rows).sort_values("f1", ascending=False)
    df.to_csv("results/stack_rf_xgb_check.csv", index=False)
    print("\n=== Quick single-split comparison (needs full nested-CV verification if promising) ===")
    print(df.to_string(index=False))
    return df


if __name__ == "__main__":
    run()
