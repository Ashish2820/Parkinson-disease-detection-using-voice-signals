"""Verification: does bagging KNN (highest accuracy variance of any single
model, +-6.4%, even higher than the ANN's pre-bagging +-5.0%) genuinely
improve it, under full nested-CV rigor?

Hyperparameters fixed at the values already established as best across 5/5
nested-CV folds (n_neighbors=21, weights='distance', p=1) — same bounded,
isolate-the-bagging-effect approach as src/check_bagged_ann.py.

A companion check on Gradient Boosting found bagging *hurts* it (87.6% ->
84.3% accuracy in a quick check) — not pursued further; not every model
benefits from the same fix, and that asymmetry is itself worth reporting.
"""
import time
import pandas as pd
from sklearn.ensemble import BaggingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from src.preprocessing import load_raw_Xyg
from src.feature_selection import get_ranking
from src.evaluate import evaluate_predictions

K = 150
OUTER_SPLITS = 5
RANDOM_STATE = 42
FIXED_PARAMS = dict(n_neighbors=21, weights="distance", p=1)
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
        Xtr_k, Xte_k = X_tr[feats], X_te[feats]

        single = KNeighborsClassifier(**FIXED_PARAMS)
        single.fit(Xtr_k, y_tr)
        pred = single.predict(Xte_k)
        metrics = evaluate_predictions(y_te, pred)
        rows.append({"fold": fold_num, "variant": "single", **metrics})
        print(f"fold {fold_num} single: f1={metrics['f1']:.3f} acc={metrics['accuracy']:.3f}")

        for n_est in N_ESTIMATORS_VALUES:
            bagged = BaggingClassifier(
                estimator=KNeighborsClassifier(**FIXED_PARAMS),
                n_estimators=n_est, random_state=RANDOM_STATE,
            )
            bagged.fit(Xtr_k, y_tr)
            pred = bagged.predict(Xte_k)
            metrics = evaluate_predictions(y_te, pred)
            rows.append({"fold": fold_num, "variant": f"bagged_{n_est}", **metrics})
            print(f"fold {fold_num} bagged_{n_est}: f1={metrics['f1']:.3f} acc={metrics['accuracy']:.3f}")

    df = pd.DataFrame(rows)
    df.to_csv("results/bagged_knn_check.csv", index=False)
    print(f"\nTotal time: {time.time()-t_start:.1f}s")
    summary = df.groupby("variant")[["accuracy", "f1"]].agg(["mean", "std"]).round(4)
    print("\n=== Full-rigor comparison ===")
    print(summary.sort_values(("f1", "mean"), ascending=False))
    return df


if __name__ == "__main__":
    run()
