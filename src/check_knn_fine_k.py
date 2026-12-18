"""Verification: does a finer feature-count grid around KNN's current best
(k=30) find a genuinely better point, under full rigor?

A quick 3-fold fixed-hyperparameter check suggested k=25 might beat k=30
(81.1% vs 79.6% accuracy in that check). Given two prior false leads from
quick checks (SVM/LogReg k=300-400, TorchANN k=250) that did not survive
full nested-CV + hyperparameter-tuning verification, this needs the same
treatment before being trusted.
"""
import time
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from src.preprocessing import load_raw_Xyg
from src.feature_selection import get_ranking
from src.evaluate import evaluate_predictions
from src.nested_cv import tune_classifier, OUTER_SPLITS

K_VALUES = [20, 25, 35]  # 30 already has full-rigor results in nested_cv_results.csv
MODEL = "KNN"
SELECTOR = "mrmr"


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
        groups_tr = groups.iloc[train_idx]

        scaler = StandardScaler()
        X_tr = pd.DataFrame(scaler.fit_transform(X_tr_raw), columns=X.columns, index=X_tr_raw.index)
        X_te = pd.DataFrame(scaler.transform(X_te_raw), columns=X.columns, index=X_te_raw.index)

        ranking = get_ranking(SELECTOR, X_tr, y_tr, k=max(K_VALUES))

        for k in K_VALUES:
            feats = ranking[:k]
            Xtr_k, Xte_k = X_tr[feats], X_te[feats]
            t0 = time.time()
            best_model, best_params = tune_classifier(MODEL, Xtr_k.values, y_tr.values, groups_tr.values)
            y_pred = best_model.predict(Xte_k.values)
            metrics = evaluate_predictions(y_te, y_pred)
            rows.append({"fold": fold_num, "k": k, "selector": SELECTOR, "model": MODEL, **metrics})
            print(f"fold {fold_num} k={k}: f1={metrics['f1']:.3f} acc={metrics['accuracy']:.3f} "
                  f"({time.time()-t0:.1f}s) params={best_params}")

    df = pd.DataFrame(rows)
    df.to_csv("results/knn_fine_k_check.csv", index=False)
    print(f"\nTotal time: {time.time()-t_start:.1f}s")
    print(df.groupby("k")[["accuracy", "f1"]].agg(["mean", "std"]).round(4))

    existing = pd.read_csv("results/nested_cv_results.csv")
    k30 = existing[(existing.model == "KNN") & (existing.k == 30)]
    print(f"\nExisting k=30 (full rigor, already verified): acc={k30.accuracy.mean():.4f} f1={k30.f1.mean():.4f}")
    return df


def merge_into_main_results(new_df, main_path="results/nested_cv_results.csv"):
    main = pd.read_csv(main_path)
    if "selector" not in main.columns:
        main["selector"] = "mrmr"
    merged = pd.concat([main, new_df], ignore_index=True)
    merged.to_csv(main_path, index=False)
    print(f"\nMerged into {main_path}, new shape: {merged.shape}")


if __name__ == "__main__":
    results = run()
    merge_into_main_results(results)
