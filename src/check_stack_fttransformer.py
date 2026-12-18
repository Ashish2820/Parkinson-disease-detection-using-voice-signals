"""Quick check (single subject-grouped 80/20 split): does FT-Transformer --
the deep tabular architecture that independent benchmarks (Gorishniy et al.
2021; Grinsztajn et al. 2022) generally rank above TabNet -- improve the
stacking ensemble, either as a GradientBoosting swap or standalone?

TabNet (src/check_stack_tabnet.py) already lost outright at the quick-check
stage (85.0% vs. baseline 86.9%). FT-Transformer gets the same test for
completeness, using the official implementation from the paper's own
authors (rtdl-revisiting-models), with the smallest supported config
(n_blocks=1) and early stopping -- appropriate for ~600 training rows,
since the paper's own benchmarks use datasets orders of magnitude larger.

Base learners (KNN, DecisionTree, LogisticRegression, SVM, BaggedANN) are
tuned once and reused; only GradientBoosting's replacement varies between
variants. Promising results here still need full 5-fold nested-CV
verification before being trusted or deployed.
"""
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import rtdl_revisiting_models as rtdl
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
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


class FTTransformerWrapper(ClassifierMixin, BaseEstimator):
    """sklearn-compatible wrapper around rtdl's FTTransformer. Binary output
    (d_out=1, BCEWithLogitsLoss), manual training loop with a held-out
    validation split for early stopping -- same approach as
    check_stack_tabnet.py's TabNetWrapper, same sklearn BaseEstimator/
    ClassifierMixin pattern (ClassifierMixin first in MRO) so clone() and
    __sklearn_tags__ work correctly inside StackingClassifier."""

    def __init__(self, n_blocks=1, lr=1e-4, weight_decay=1e-5, max_epochs=150, patience=15):
        self.n_blocks = n_blocks
        self.lr = lr
        self.weight_decay = weight_decay
        self.max_epochs = max_epochs
        self.patience = patience

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)
        self.classes_ = np.unique(y)
        torch.manual_seed(RANDOM_STATE)

        n_val = max(1, int(0.15 * len(X)))
        rng = np.random.RandomState(RANDOM_STATE)
        idx = rng.permutation(len(X))
        val_idx, tr_idx = idx[:n_val], idx[n_val:]
        Xtr_t = torch.tensor(X[tr_idx])
        ytr_t = torch.tensor(y[tr_idx]).unsqueeze(1)
        Xval_t = torch.tensor(X[val_idx])
        yval_t = torch.tensor(y[val_idx]).unsqueeze(1)

        kwargs = rtdl.FTTransformer.get_default_kwargs(n_blocks=self.n_blocks)
        kwargs["d_out"] = 1
        self.model_ = rtdl.FTTransformer(n_cont_features=X.shape[1], cat_cardinalities=[], **kwargs)
        optimizer = self.model_.make_default_optimizer()
        for g in optimizer.param_groups:
            g["lr"] = self.lr
            g["weight_decay"] = self.weight_decay
        loss_fn = nn.BCEWithLogitsLoss()

        best_val = float("inf")
        best_state = None
        epochs_no_improve = 0
        batch_size = 64
        n = len(Xtr_t)
        for epoch in range(self.max_epochs):
            self.model_.train()
            perm = torch.randperm(n)
            for i in range(0, n, batch_size):
                bidx = perm[i:i + batch_size]
                optimizer.zero_grad()
                out = self.model_(Xtr_t[bidx], None)
                loss = loss_fn(out, ytr_t[bidx])
                loss.backward()
                optimizer.step()

            self.model_.eval()
            with torch.no_grad():
                val_out = self.model_(Xval_t, None)
                val_loss = loss_fn(val_out, yval_t).item()
            if val_loss < best_val - 1e-4:
                best_val = val_loss
                best_state = {k: v.clone() for k, v in self.model_.state_dict().items()}
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= self.patience:
                    break
        if best_state is not None:
            self.model_.load_state_dict(best_state)
        self.best_val_loss_ = best_val
        self.n_epochs_trained_ = epoch + 1
        return self

    def _proba1(self, X):
        X = np.asarray(X, dtype=np.float32)
        self.model_.eval()
        with torch.no_grad():
            logits = self.model_(torch.tensor(X), None).squeeze(1)
            p1 = torch.sigmoid(logits).numpy()
        return p1

    def predict(self, X):
        return (self._proba1(X) >= 0.5).astype(int)

    def predict_proba(self, X):
        p1 = self._proba1(X)
        return np.stack([1 - p1, p1], axis=1)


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

    print("  Training FT-Transformer (n_blocks=1, the smallest supported config)...")
    ft = FTTransformerWrapper(n_blocks=1, lr=1e-4, weight_decay=1e-5, max_epochs=150, patience=15)
    ft.fit(Xtr, y_tr.values)
    print(f"  FT-Transformer trained: {ft.n_epochs_trained_} epochs, "
          f"best val loss {ft.best_val_loss_:.4f} ({time.time()-t0:.1f}s total)")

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
    stack = StackingClassifier(estimators=shared + [("FTTransformer", ft)],
                                final_estimator=LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
                                cv=cv_splits, n_jobs=1)
    stack.fit(Xtr, y_tr.values)
    pred = stack.predict(Xte)
    metrics = evaluate_predictions(y_te, pred)
    rows.append({"variant": "swap_GB_for_FTTransformer", **metrics})
    print(f"swap_GB_for_FTTransformer: acc={metrics['accuracy']:.3f} f1={metrics['f1']:.3f} ({time.time()-t0v:.1f}s)")

    pred_solo = ft.predict(Xte)
    rows.append({"variant": "standalone_FTTransformer", **evaluate_predictions(y_te, pred_solo)})

    df = pd.DataFrame(rows).sort_values("f1", ascending=False)
    df.to_csv("results/check_stack_fttransformer.csv", index=False)
    print("\n=== Quick single-split comparison (needs full nested-CV verification if promising) ===")
    print(df.to_string(index=False))
    return df


if __name__ == "__main__":
    run()
