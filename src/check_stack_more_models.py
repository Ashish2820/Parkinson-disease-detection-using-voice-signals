"""Quick check (single subject-grouped 80/20 split): does swapping
GradientBoosting for one of several genuinely untried model families help
the stacking ensemble? Candidates, and why each is a distinct hypothesis
from everything already rejected:
  - ExtraTreesClassifier: previously only tried as a KNN swap
    (check_knn_to_extratrees_verify.py, roughly a wash); never tried in
    GradientBoosting's slot specifically.
  - QuadraticDiscriminantAnalysis: assumes per-class Gaussian covariance,
    a fundamentally different inductive bias from every tree/boosting/
    linear/instance-based model already in the stack. Never tried.
  - MLPClassifier (sklearn's plain feed-forward net): distinct from the
    hand-built bagged PyTorch ANN already in the stack (different
    training procedure, no bagging). Never tried.
  - CatBoostClassifier, if installed: ordered boosting + different
    regularization defaults from both GradientBoosting and the
    already-rejected LightGBM. Skipped gracefully if unavailable.

Base learners (KNN, DecisionTree, LogisticRegression, SVM, BaggedANN) are
tuned once and reused; only GradientBoosting's replacement varies between
variants. Promising results here still need full 5-fold nested-CV
verification before being trusted or deployed.
"""
import time
import pandas as pd
from sklearn.ensemble import StackingClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler

from src.preprocessing import load_raw_Xyg
from src.feature_selection import get_ranking
from src.tuning import PARAM_GRIDS, BASE_ESTIMATORS
from src.torch_ann import BaggedTorchANNClassifier
from src.evaluate import evaluate_predictions

try:
    from catboost import CatBoostClassifier
    HAS_CATBOOST = True
except ImportError:
    HAS_CATBOOST = False

K = 150
RANDOM_STATE = 42
BAGGED_ANN_PARAMS = dict(hidden_sizes=(128, 64, 32), dropout=0.5, lr=0.0005, n_estimators=5)

ET_GRID = {
    "n_estimators": [200, 400, 600],
    "max_depth": [None, 5, 10, 20],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
    "max_features": ["sqrt", "log2", 0.3],
    "class_weight": [None, "balanced"],
}
MLP_GRID = {
    "hidden_layer_sizes": [(64,), (128, 64), (64, 32), (100,)],
    "alpha": [0.0001, 0.001, 0.01, 0.1],
    "learning_rate_init": [0.001, 0.0005],
    "activation": ["relu", "tanh"],
}
CATBOOST_GRID = {
    "iterations": [100, 200, 300],
    "depth": [3, 5, 7],
    "learning_rate": [0.01, 0.05, 0.1],
    "l2_leaf_reg": [1, 3, 5, 7],
}


def tune(name, X, y, groups):
    estimator = BASE_ESTIMATORS[name](RANDOM_STATE)
    grid = PARAM_GRIDS[name]
    cv = list(GroupKFold(n_splits=3).split(X, y, groups))
    search = RandomizedSearchCV(estimator, param_distributions=grid, n_iter=10, cv=cv,
                                 scoring="f1", random_state=RANDOM_STATE, n_jobs=1)
    search.fit(X, y)
    return search.best_estimator_


def tune_generic(estimator, grid, X, y, groups, n_iter=12):
    cv = list(GroupKFold(n_splits=3).split(X, y, groups))
    search = RandomizedSearchCV(estimator, grid, n_iter=n_iter, cv=cv,
                                 scoring="f1", random_state=RANDOM_STATE, n_jobs=1)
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

    et, et_params = tune_generic(ExtraTreesClassifier(random_state=RANDOM_STATE), ET_GRID,
                                  Xtr, y_tr.values, groups_tr.values)
    print(f"  ExtraTrees tuned: {et_params} ({time.time()-t0:.1f}s total)")

    mlp, mlp_params = tune_generic(MLPClassifier(random_state=RANDOM_STATE, max_iter=1000), MLP_GRID,
                                    Xtr, y_tr.values, groups_tr.values)
    print(f"  MLP tuned: {mlp_params} ({time.time()-t0:.1f}s total)")

    qda = QuadraticDiscriminantAnalysis(solver="eigen", shrinkage="auto")
    qda.fit(Xtr, y_tr.values)
    print(f"  QDA fit (no hyperparams to tune) ({time.time()-t0:.1f}s total)")

    candidates = {"ExtraTrees": et, "MLP": mlp, "QDA": qda}
    if HAS_CATBOOST:
        cb, cb_params = tune_generic(
            CatBoostClassifier(random_state=RANDOM_STATE, verbose=False), CATBOOST_GRID,
            Xtr, y_tr.values, groups_tr.values,
        )
        print(f"  CatBoost tuned: {cb_params} ({time.time()-t0:.1f}s total)")
        candidates["CatBoost"] = cb
    else:
        print("  CatBoost not installed, skipping")

    cv_splits = list(GroupKFold(n_splits=3).split(Xtr, y_tr.values, groups_tr.values))
    shared = [("KNN", knn), ("DecisionTree", dt), ("LogisticRegression", lr), ("SVM", svm), ("BaggedANN", bagged_ann)]

    rows = []
    # Baseline for reference
    t0v = time.time()
    stack = StackingClassifier(estimators=shared + [("GradientBoosting", gb)],
                                final_estimator=LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
                                cv=cv_splits, n_jobs=1)
    stack.fit(Xtr, y_tr.values)
    pred = stack.predict(Xte)
    metrics = evaluate_predictions(y_te, pred)
    rows.append({"variant": "baseline_GB", **metrics})
    print(f"baseline_GB: acc={metrics['accuracy']:.3f} f1={metrics['f1']:.3f} ({time.time()-t0v:.1f}s)")

    for cand_name, cand_model in candidates.items():
        t0v = time.time()
        stack = StackingClassifier(estimators=shared + [(cand_name, cand_model)],
                                    final_estimator=LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
                                    cv=cv_splits, n_jobs=1)
        stack.fit(Xtr, y_tr.values)
        pred = stack.predict(Xte)
        metrics = evaluate_predictions(y_te, pred)
        rows.append({"variant": f"swap_GB_for_{cand_name}", **metrics})
        print(f"swap_GB_for_{cand_name}: acc={metrics['accuracy']:.3f} f1={metrics['f1']:.3f} ({time.time()-t0v:.1f}s)")

        # Standalone, for reference
        pred_solo = cand_model.predict(Xte)
        metrics_solo = evaluate_predictions(y_te, pred_solo)
        rows.append({"variant": f"standalone_{cand_name}", **metrics_solo})

    df = pd.DataFrame(rows).sort_values("f1", ascending=False)
    df.to_csv("results/stack_more_models_check.csv", index=False)
    print("\n=== Quick single-split comparison (needs full nested-CV verification if promising) ===")
    print(df.to_string(index=False))
    return df


if __name__ == "__main__":
    run()
