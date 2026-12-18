"""Quick check (single subject-grouped 80/20 split): does swapping out the
stack's two weakest members -- KNN and LogisticRegression -- for alternative
models genuinely help? Untested so far: prior RF/XGBoost checks only swapped
GradientBoosting or DecisionTree, never these two.

Candidates chosen for genuine mechanistic diversity, not just raw accuracy
(a weaker-but-differently-wrong model can still help a stack; a
strong-but-redundant one may not):
  - ExtraTrees in place of KNN: still tree-based like DecisionTree/GB, but
    more randomized (random thresholds, not just random features) -- a
    different bias/variance tradeoff than anything currently in the stack.
  - GaussianNB in place of LogisticRegression: a completely different
    mechanism (probabilistic, feature-independence assumption) from every
    other stack member -- likely weak alone, but potentially the most
    diverse error pattern of any candidate.
  - Linear SVM (SVC kernel='linear') in place of LogisticRegression: a
    more conservative swap, same linear-boundary family but different
    margin-based objective than LogisticRegression's.
"""
import time
import pandas as pd
from sklearn.ensemble import StackingClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler

from src.preprocessing import load_raw_Xyg
from src.feature_selection import get_ranking
from src.tuning import PARAM_GRIDS, BASE_ESTIMATORS
from src.torch_ann import BaggedTorchANNClassifier
from src.evaluate import evaluate_predictions

K = 150
RANDOM_STATE = 42
BAGGED_ANN_PARAMS = dict(hidden_sizes=(128, 64, 32), dropout=0.5, lr=0.0005, n_estimators=5)

EXTRATREES_GRID = {
    "n_estimators": [200, 400, 600],
    "max_depth": [None, 5, 10, 20],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
    "max_features": ["sqrt", "log2", 0.3],
    "class_weight": [None, "balanced"],
}
LINSVM_GRID = {
    "C": [0.01, 0.1, 1, 10, 100],
    "class_weight": [None, "balanced"],
}


def tune(estimator, grid, X, y, groups, n_iter=10):
    cv = list(GroupKFold(n_splits=3).split(X, y, groups))
    search = RandomizedSearchCV(estimator, param_distributions=grid, n_iter=n_iter, cv=cv,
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

    print("Tuning base learners (shared across all stack variants below)...")
    t0 = time.time()
    knn, _ = tune(BASE_ESTIMATORS["KNN"](RANDOM_STATE), PARAM_GRIDS["KNN"], Xtr, y_tr.values, groups_tr.values)
    dt, _ = tune(BASE_ESTIMATORS["DecisionTree"](RANDOM_STATE), PARAM_GRIDS["DecisionTree"], Xtr, y_tr.values, groups_tr.values)
    lr, _ = tune(BASE_ESTIMATORS["LogisticRegression"](RANDOM_STATE), PARAM_GRIDS["LogisticRegression"], Xtr, y_tr.values, groups_tr.values)
    svm, _ = tune(BASE_ESTIMATORS["SVM"](RANDOM_STATE), PARAM_GRIDS["SVM"], Xtr, y_tr.values, groups_tr.values)
    gb, _ = tune(BASE_ESTIMATORS["GradientBoosting"](RANDOM_STATE), PARAM_GRIDS["GradientBoosting"], Xtr, y_tr.values, groups_tr.values)
    print(f"  5 existing base learners tuned ({time.time()-t0:.1f}s)")

    et, et_params = tune(ExtraTreesClassifier(random_state=RANDOM_STATE), EXTRATREES_GRID, Xtr, y_tr.values, groups_tr.values, n_iter=12)
    print(f"  ExtraTrees tuned: {et_params}")
    nb = GaussianNB()
    nb.fit(Xtr, y_tr.values)
    linsvm, linsvm_params = tune(SVC(kernel="linear", probability=True, random_state=RANDOM_STATE), LINSVM_GRID,
                                  Xtr, y_tr.values, groups_tr.values)
    print(f"  LinearSVM tuned: {linsvm_params}")

    bagged_ann = BaggedTorchANNClassifier(random_state=RANDOM_STATE, **BAGGED_ANN_PARAMS)
    bagged_ann.fit(Xtr, y_tr.values)
    print(f"  bagged ANN fit ({time.time()-t0:.1f}s total)")

    cv_splits = list(GroupKFold(n_splits=3).split(Xtr, y_tr.values, groups_tr.values))
    base_rest = [("DecisionTree", dt), ("SVM", svm), ("GradientBoosting", gb), ("BaggedANN", bagged_ann)]

    variants = {
        "baseline_6member": [("KNN", knn), ("LogisticRegression", lr)] + base_rest,
        "swap_KNN_for_ExtraTrees": [("ExtraTrees", et), ("LogisticRegression", lr)] + base_rest,
        "swap_LR_for_NaiveBayes": [("KNN", knn), ("NaiveBayes", nb)] + base_rest,
        "swap_LR_for_LinearSVM": [("KNN", knn), ("LinearSVM", linsvm)] + base_rest,
        "swap_both": [("ExtraTrees", et), ("NaiveBayes", nb)] + base_rest,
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
        proba = stack.predict_proba(Xte)[:, 1]
        metrics = evaluate_predictions(y_te, pred, y_proba=proba)
        rows.append({"variant": name, **metrics})
        print(f"{name}: acc={metrics['accuracy']:.3f} f1={metrics['f1']:.3f} roc_auc={metrics['roc_auc']:.3f} ({time.time()-t0:.1f}s)")

    df = pd.DataFrame(rows).sort_values("f1", ascending=False)
    df.to_csv("results/check_stack_swap_weak_members.csv", index=False)
    print("\n=== Quick single-split comparison (needs full nested-CV verification if promising) ===")
    print(df[["variant", "accuracy", "f1", "roc_auc"]].to_string(index=False))
    return df


if __name__ == "__main__":
    run()
