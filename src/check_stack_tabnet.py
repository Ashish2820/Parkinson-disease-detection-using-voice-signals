"""Quick check (single subject-grouped 80/20 split): does TabNet -- a deep
learning architecture purpose-built for tabular data (sequential attention
over features, Arik & Pfister 2019) -- improve the stacking ensemble, either
as a GradientBoosting swap or standalone? This is a different hypothesis
from the already-rejected sklearn MLPClassifier: TabNet uses learned,
per-sample feature selection (attention masks) rather than a generic dense
network, which is the specific mechanism its authors claim helps on tabular
data where MLPs don't.

Expectation, stated honestly before running: this project's own evidence
(MLP rejected, 7 other challengers rejected) plus the broader tabular-DL
literature (Grinsztajn et al. 2022) both suggest deep nets underperform
gradient boosting on datasets this small (756 rows, 252 subjects). TabNet
specifically is designed for larger tabular datasets than this one. Testing
anyway, under the same rigor as everything else.

Base learners (KNN, DecisionTree, LogisticRegression, SVM, BaggedANN) are
tuned once and reused; only GradientBoosting's replacement varies between
variants. Promising results here still need full 5-fold nested-CV
verification before being trusted or deployed.
"""
import time
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from pytorch_tabnet.tab_model import TabNetClassifier

from src.preprocessing import load_raw_Xyg
from src.feature_selection import get_ranking
from src.tuning import PARAM_GRIDS, BASE_ESTIMATORS
from src.torch_ann import BaggedTorchANNClassifier
from src.evaluate import evaluate_predictions

K = 150
RANDOM_STATE = 42
BAGGED_ANN_PARAMS = dict(hidden_sizes=(128, 64, 32), dropout=0.5, lr=0.0005, n_estimators=5)


class TabNetWrapper(ClassifierMixin, BaseEstimator):
    """Thin sklearn-compatible wrapper: pytorch_tabnet's .fit() needs numpy
    float32/int64 arrays and its own eval_set/patience kwargs, not sklearn's
    plain .fit(X, y) signature, so StackingClassifier can't use it directly.
    Inherits BaseEstimator/ClassifierMixin (rather than hand-rolling
    get_params/set_params) so sklearn's clone()/__sklearn_tags__ machinery
    works correctly -- constructor params must be named explicitly and
    stored unmodified as same-named attributes, per sklearn's convention."""

    def __init__(self, n_d=8, n_a=8, n_steps=3, gamma=1.3, lambda_sparse=1e-3, lr=2e-2):
        self.n_d = n_d
        self.n_a = n_a
        self.n_steps = n_steps
        self.gamma = gamma
        self.lambda_sparse = lambda_sparse
        self.lr = lr

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.int64)
        self.classes_ = np.unique(y)
        n_val = max(1, int(0.15 * len(X)))
        rng = np.random.RandomState(RANDOM_STATE)
        idx = rng.permutation(len(X))
        val_idx, tr_idx = idx[:n_val], idx[n_val:]
        self.model_ = TabNetClassifier(
            n_d=self.n_d, n_a=self.n_a, n_steps=self.n_steps, gamma=self.gamma,
            lambda_sparse=self.lambda_sparse, optimizer_params=dict(lr=self.lr),
            seed=RANDOM_STATE, verbose=0,
        )
        self.model_.fit(
            X[tr_idx], y[tr_idx],
            eval_set=[(X[val_idx], y[val_idx])],
            eval_metric=["logloss"],
            max_epochs=200, patience=20, batch_size=64, virtual_batch_size=16,
        )
        return self

    def predict(self, X):
        return self.model_.predict(np.asarray(X, dtype=np.float32))

    def predict_proba(self, X):
        return self.model_.predict_proba(np.asarray(X, dtype=np.float32))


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

    # Small, heavily-regularized TabNet config -- appropriate for ~600 training
    # rows (the paper's own benchmarks use 10k-1M+ rows; going big here would
    # just overfit immediately).
    print("  Training TabNet (small config: n_d=n_a=8, 3 steps, strong regularization)...")
    tabnet = TabNetWrapper(n_d=8, n_a=8, n_steps=3, gamma=1.3, lambda_sparse=1e-3, lr=2e-2)
    tabnet.fit(Xtr, y_tr.values)
    print(f"  TabNet trained ({time.time()-t0:.1f}s total)")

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
    stack = StackingClassifier(estimators=shared + [("TabNet", tabnet)],
                                final_estimator=LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
                                cv=cv_splits, n_jobs=1)
    stack.fit(Xtr, y_tr.values)
    pred = stack.predict(Xte)
    metrics = evaluate_predictions(y_te, pred)
    rows.append({"variant": "swap_GB_for_TabNet", **metrics})
    print(f"swap_GB_for_TabNet: acc={metrics['accuracy']:.3f} f1={metrics['f1']:.3f} ({time.time()-t0v:.1f}s)")

    pred_solo = tabnet.predict(Xte)
    rows.append({"variant": "standalone_TabNet", **evaluate_predictions(y_te, pred_solo)})

    df = pd.DataFrame(rows).sort_values("f1", ascending=False)
    df.to_csv("results/check_stack_tabnet.csv", index=False)
    print("\n=== Quick single-split comparison (needs full nested-CV verification if promising) ===")
    print(df.to_string(index=False))
    return df


if __name__ == "__main__":
    run()
