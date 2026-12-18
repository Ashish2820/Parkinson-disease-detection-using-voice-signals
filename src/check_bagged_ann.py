"""Verification: does bagging the PyTorch ANN (training several networks on
bootstrap resamples, averaging predictions) genuinely reduce its variance
and improve accuracy, under full nested-CV rigor?

Hyperparameters are FIXED at the values already established as best across
5/5 nested-CV folds (hidden_sizes=(128,64,32), dropout=0.5, lr=0.0005) rather
than re-tuned per bagged member — this isolates the bagging effect itself
from re-tuning noise, and keeps the experiment computationally bounded
(re-tuning n_estimators x 5 networks x 5 outer folds would be prohibitively
expensive for a verification check).
"""
import time
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from src.preprocessing import load_raw_Xyg
from src.feature_selection import get_ranking
from src.evaluate import evaluate_predictions
from src.torch_ann import TorchANNClassifier, BaggedTorchANNClassifier

K = 150
OUTER_SPLITS = 5
RANDOM_STATE = 42
FIXED_PARAMS = dict(hidden_sizes=(128, 64, 32), dropout=0.5, lr=0.0005)
N_ESTIMATORS_VALUES = [5, 10]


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

        scaler = StandardScaler()
        X_tr = pd.DataFrame(scaler.fit_transform(X_tr_raw), columns=X.columns, index=X_tr_raw.index)
        X_te = pd.DataFrame(scaler.transform(X_te_raw), columns=X.columns, index=X_te_raw.index)

        ranking = get_ranking("mrmr", X_tr, y_tr, k=K)
        feats = ranking[:K]
        Xtr_k, Xte_k = X_tr[feats].values, X_te[feats].values

        # Baseline: single ANN, same fixed hyperparameters
        t0 = time.time()
        single = TorchANNClassifier(random_state=RANDOM_STATE, **FIXED_PARAMS)
        single.fit(Xtr_k, y_tr.values)
        pred = single.predict(Xte_k)
        metrics = evaluate_predictions(y_te, pred)
        rows.append({"fold": fold_num, "variant": "single", **metrics})
        print(f"fold {fold_num} single: f1={metrics['f1']:.3f} acc={metrics['accuracy']:.3f} "
              f"({time.time()-t0:.1f}s)")

        for n_est in N_ESTIMATORS_VALUES:
            t0 = time.time()
            bagged = BaggedTorchANNClassifier(n_estimators=n_est, random_state=RANDOM_STATE, **FIXED_PARAMS)
            bagged.fit(Xtr_k, y_tr.values)
            pred = bagged.predict(Xte_k)
            metrics = evaluate_predictions(y_te, pred)
            rows.append({"fold": fold_num, "variant": f"bagged_{n_est}", **metrics})
            print(f"fold {fold_num} bagged_{n_est}: f1={metrics['f1']:.3f} acc={metrics['accuracy']:.3f} "
                  f"({time.time()-t0:.1f}s)")

    df = pd.DataFrame(rows)
    df.to_csv("results/bagged_ann_check.csv", index=False)
    print(f"\nTotal time: {time.time()-t_start:.1f}s")
    summary = df.groupby("variant")[["accuracy", "f1"]].agg(["mean", "std"]).round(4)
    print("\n=== Full-rigor comparison ===")
    print(summary.sort_values(("f1", "mean"), ascending=False))
    return df


if __name__ == "__main__":
    run()
