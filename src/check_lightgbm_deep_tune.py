"""Quick check (single subject-grouped 80/20 split): does a much deeper
hyperparameter search close the gap for LightGBM as a GradientBoosting
swap? The first attempt (src/check_stack_lightgbm.py /
src/nested_cv_lightgbm_swap.py) used a modest grid (13,824 combinations)
searched with only n_iter=15, and lost under full nested CV (85.16% vs.
85.82% baseline). This widens the grid substantially (more values per
parameter, added min_child_samples/reg_alpha/boosting_type) and raises the
search budget to n_iter=60, to rule out "under-tuned" as the reason for the
loss before concluding LightGBM genuinely doesn't fit this dataset as well
as GradientBoosting.

Base learners (KNN, DecisionTree, LogisticRegression, SVM, BaggedANN) are
tuned once and reused, same approach as every other check_stack_*.py in
this project. Promising results here still need full 5-fold nested-CV
verification before being trusted or deployed.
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
N_ITER_LGBM = 60

LGBM_GRID_WIDE = {
    "n_estimators": [100, 150, 200, 300, 400, 500, 700, 1000],
    "max_depth": [3, 4, 5, 6, 8, 10, -1],
    "num_leaves": [7, 15, 31, 63, 95, 127],
    "learning_rate": [0.005, 0.01, 0.02, 0.05, 0.08, 0.1, 0.15, 0.2],
    "subsample": [0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
    "colsample_bytree": [0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
    "reg_lambda": [0.0, 0.1, 0.5, 1.0, 2.0, 5.0],
    "reg_alpha": [0.0, 0.1, 0.5, 1.0],
    "min_child_samples": [5, 10, 20, 30],
    "class_weight": [None, "balanced"],
    "boosting_type": ["gbdt", "dart", "goss"],
}


def tune(name, X, y, groups):
    estimator = BASE_ESTIMATORS[name](RANDOM_STATE)
    grid = PARAM_GRIDS[name]
    cv = list(GroupKFold(n_splits=3).split(X, y, groups))
    search = RandomizedSearchCV(estimator, param_distributions=grid, n_iter=10, cv=cv,
                                 scoring="f1", random_state=RANDOM_STATE, n_jobs=1)
    search.fit(X, y)
    return search.best_estimator_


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

    print("Tuning shared base learners...")
    t0 = time.time()
    knn = tune("KNN", Xtr, y_tr.values, groups_tr.values)
    dt = tune("DecisionTree", Xtr, y_tr.values, groups_tr.values)
    lr = tune("LogisticRegression", Xtr, y_tr.values, groups_tr.values)
    svm = tune("SVM", Xtr, y_tr.values, groups_tr.values)
    gb = tune("GradientBoosting", Xtr, y_tr.values, groups_tr.values)
    print(f"  5 existing base learners tuned ({time.time()-t0:.1f}s)")

    bagged_ann = BaggedTorchANNClassifier(random_state=RANDOM_STATE, **BAGGED_ANN_PARAMS)
    bagged_ann.fit(Xtr, y_tr.values)
    print(f"  bagged ANN fit ({time.time()-t0:.1f}s total)")

    print(f"  Deep-tuning LightGBM: {N_ITER_LGBM} iterations over "
          f"{len(LGBM_GRID_WIDE)} hyperparameters (grid size "
          f"{__import__('functools').reduce(lambda a,b: a*len(b), LGBM_GRID_WIDE.values(), 1):,})...")
    cv3 = list(GroupKFold(n_splits=3).split(Xtr, y_tr.values, groups_tr.values))
    lgbm_search = RandomizedSearchCV(
        LGBMClassifier(random_state=RANDOM_STATE, verbosity=-1),
        LGBM_GRID_WIDE, n_iter=N_ITER_LGBM, cv=cv3, scoring="f1",
        random_state=RANDOM_STATE, n_jobs=1,
    )
    lgbm_search.fit(Xtr, y_tr.values)
    lgbm = lgbm_search.best_estimator_
    print(f"  LightGBM deep-tuned: {lgbm_search.best_params_}")
    print(f"  best inner-CV F1 during search: {lgbm_search.best_score_:.4f} ({time.time()-t0:.1f}s total)")

    cv_splits = list(GroupKFold(n_splits=3).split(Xtr, y_tr.values, groups_tr.values))
    shared = [("KNN", knn), ("DecisionTree", dt), ("LogisticRegression", lr), ("SVM", svm), ("BaggedANN", bagged_ann)]

    rows = []
    t0v = time.time()
    stack = StackingClassifier(estimators=shared + [("GradientBoosting", gb)],
                                final_estimator=LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
                                cv=cv_splits, n_jobs=1)
    stack.fit(Xtr, y_tr.values)
    pred = stack.predict(Xte)
    metrics = evaluate_predictions(y_te, pred)
    rows.append({"variant": "baseline_GB", **metrics})
    print(f"baseline_GB: acc={metrics['accuracy']:.3f} f1={metrics['f1']:.3f} ({time.time()-t0v:.1f}s)")

    t0v = time.time()
    stack = StackingClassifier(estimators=shared + [("LightGBM", lgbm)],
                                final_estimator=LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
                                cv=cv_splits, n_jobs=1)
    stack.fit(Xtr, y_tr.values)
    pred = stack.predict(Xte)
    metrics = evaluate_predictions(y_te, pred)
    rows.append({"variant": "swap_GB_for_LightGBM_deeptuned", **metrics})
    print(f"swap_GB_for_LightGBM_deeptuned: acc={metrics['accuracy']:.3f} f1={metrics['f1']:.3f} ({time.time()-t0v:.1f}s)")

    pred_solo = lgbm.predict(Xte)
    metrics_solo = evaluate_predictions(y_te, pred_solo)
    rows.append({"variant": "standalone_LightGBM_deeptuned", **metrics_solo})

    df = pd.DataFrame(rows).sort_values("f1", ascending=False)
    df.to_csv("results/check_lightgbm_deep_tune.csv", index=False)
    print("\n=== Quick single-split comparison (needs full nested-CV verification if promising) ===")
    print(df.to_string(index=False))
    return df


if __name__ == "__main__":
    run()
