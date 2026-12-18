"""Quick check (single subject-grouped 80/20 split): does swapping KNN for
GaussianNB specifically (keeping LogisticRegression, DecisionTree, SVM,
GradientBoosting, BaggedANN unchanged) beat the baseline 6-member stack?

Untested combination -- prior checks tested LR->NaiveBayes (failed full
verification) and KNN->ExtraTrees (not yet verified) separately, but never
this specific swap.
"""
import time
import pandas as pd
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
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

    print("Tuning base learners...")
    t0 = time.time()
    knn = tune("KNN", Xtr, y_tr.values, groups_tr.values)
    dt = tune("DecisionTree", Xtr, y_tr.values, groups_tr.values)
    lr = tune("LogisticRegression", Xtr, y_tr.values, groups_tr.values)
    svm = tune("SVM", Xtr, y_tr.values, groups_tr.values)
    gb = tune("GradientBoosting", Xtr, y_tr.values, groups_tr.values)
    nb = GaussianNB()
    nb.fit(Xtr, y_tr.values)
    bagged_ann = BaggedTorchANNClassifier(random_state=RANDOM_STATE, **BAGGED_ANN_PARAMS)
    bagged_ann.fit(Xtr, y_tr.values)
    print(f"  tuned ({time.time()-t0:.1f}s)")

    cv_splits = list(GroupKFold(n_splits=3).split(Xtr, y_tr.values, groups_tr.values))
    variants = {
        "baseline_6member": [("KNN", knn), ("DecisionTree", dt), ("LogisticRegression", lr),
                              ("SVM", svm), ("GradientBoosting", gb), ("BaggedANN", bagged_ann)],
        "swap_KNN_for_NaiveBayes": [("NaiveBayes", nb), ("DecisionTree", dt), ("LogisticRegression", lr),
                                     ("SVM", svm), ("GradientBoosting", gb), ("BaggedANN", bagged_ann)],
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

    df = pd.DataFrame(rows)
    df.to_csv("results/check_knn_to_nb.csv", index=False)
    print("\n=== Quick single-split comparison (needs full nested-CV verification if promising) ===")
    print(df[["variant", "accuracy", "f1", "roc_auc"]].to_string(index=False))
    return df


if __name__ == "__main__":
    run()
