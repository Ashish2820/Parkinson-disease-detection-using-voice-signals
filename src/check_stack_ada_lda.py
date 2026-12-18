"""Quick check (single subject-grouped 80/20 split): does swapping
GradientBoosting for AdaBoost or LDA help? These are the last two
mainstream, genuinely untried classifier families in this project —
everything else in the tree/boosting/probabilistic space (RandomForest,
XGBoost, LightGBM, CatBoost, ExtraTrees, QDA) has already been tested and
rejected.
  - AdaBoostClassifier: sequential sample-reweighting over weak learners —
    a fundamentally different ensemble mechanism from gradient boosting's
    residual-fitting, never tried in this project.
  - LinearDiscriminantAnalysis: QDA's more stable linear-boundary cousin
    (QDA was tried and was the worst-performing swap at quick-check,
    85.6% vs. baseline 86.9%); LDA's extra stability from a shared
    covariance assumption might behave differently on a dataset this
    small for the class split.

Base learners (KNN, DecisionTree, LogisticRegression, SVM, BaggedANN) are
tuned once and reused; only GradientBoosting's replacement varies between
variants. Promising results here still need full 5-fold nested-CV
verification before being trusted or deployed.
"""
import time
import pandas as pd
from sklearn.ensemble import StackingClassifier, AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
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

ADA_GRID = {
    "n_estimators": [50, 100, 200, 300],
    "learning_rate": [0.01, 0.05, 0.1, 0.5, 1.0],
    "estimator": [DecisionTreeClassifier(max_depth=1, random_state=RANDOM_STATE),
                  DecisionTreeClassifier(max_depth=2, random_state=RANDOM_STATE),
                  DecisionTreeClassifier(max_depth=3, random_state=RANDOM_STATE)],
}
LDA_GRID = {
    "solver": ["svd", "lsqr", "eigen"],
    "shrinkage": [None, "auto"],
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

    cv3 = list(GroupKFold(n_splits=3).split(Xtr, y_tr.values, groups_tr.values))
    ada_search = RandomizedSearchCV(AdaBoostClassifier(random_state=RANDOM_STATE), ADA_GRID,
                                     n_iter=12, cv=cv3, scoring="f1", random_state=RANDOM_STATE, n_jobs=1)
    ada_search.fit(Xtr, y_tr.values)
    ada = ada_search.best_estimator_
    print(f"  AdaBoost tuned: {ada_search.best_params_} ({time.time()-t0:.1f}s total)")

    lda_search = RandomizedSearchCV(LinearDiscriminantAnalysis(), LDA_GRID,
                                     n_iter=6, cv=cv3, scoring="f1", random_state=RANDOM_STATE, n_jobs=1)
    lda_search.fit(Xtr, y_tr.values)
    lda = lda_search.best_estimator_
    print(f"  LDA tuned: {lda_search.best_params_} ({time.time()-t0:.1f}s total)")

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

    for cand_name, cand_model in [("AdaBoost", ada), ("LDA", lda)]:
        t0v = time.time()
        stack = StackingClassifier(estimators=shared + [(cand_name, cand_model)],
                                    final_estimator=LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
                                    cv=cv_splits, n_jobs=1)
        stack.fit(Xtr, y_tr.values)
        pred = stack.predict(Xte)
        metrics = evaluate_predictions(y_te, pred)
        rows.append({"variant": f"swap_GB_for_{cand_name}", **metrics})
        print(f"swap_GB_for_{cand_name}: acc={metrics['accuracy']:.3f} f1={metrics['f1']:.3f} ({time.time()-t0v:.1f}s)")

        pred_solo = cand_model.predict(Xte)
        metrics_solo = evaluate_predictions(y_te, pred_solo)
        rows.append({"variant": f"standalone_{cand_name}", **metrics_solo})

    df = pd.DataFrame(rows).sort_values("f1", ascending=False)
    df.to_csv("results/stack_ada_lda_check.csv", index=False)
    print("\n=== Quick single-split comparison (needs full nested-CV verification if promising) ===")
    print(df.to_string(index=False))
    return df


if __name__ == "__main__":
    run()
