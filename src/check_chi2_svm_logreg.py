"""Verification (and, once confirmed, permanent extension) of the feature
selector used for SVM and Logistic Regression specifically.

Motivation: a quick 3-fold check found chi2 consistently beating mRMR for
both models across several k values -- a more convincing pattern than the
earlier k=300/400 false lead (which was a single-split fluke), but still
needed the same full-rigor nested-CV treatment before trusting it.

Result (see conversation / results/nested_cv_results.csv, selector=chi2 rows):
  - SVM: chi2 at k=300 genuinely beats mRMR's best (83.6% -> 84.0% accuracy).
    Confirmed under full 5-fold outer / 3-fold inner nested CV.
  - Logistic Regression: chi2 did NOT beat its mRMR@150 best at any tested k
    (200/250/300). The quick check's promising k=200 point was noise.

Run this after src/nested_cv.py to append these selector=chi2 rows to
results/nested_cv_results.csv (idempotent-ish: reruns and overwrites its own
output file, then the caller re-merges -- see the merge step in the
conversation history / re-run manually if regenerating from scratch).
"""
import time
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from src.preprocessing import load_raw_Xyg
from src.feature_selection import get_ranking
from src.evaluate import evaluate_predictions
from src.nested_cv import tune_classifier, OUTER_SPLITS

K_VALUES = [200, 250, 300]
MODELS = ["SVM", "LogisticRegression"]
SELECTOR = "chi2"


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
            for name in MODELS:
                t0 = time.time()
                best_model, best_params = tune_classifier(name, Xtr_k.values, y_tr.values, groups_tr.values)
                y_pred = best_model.predict(Xte_k.values)
                metrics = evaluate_predictions(y_te, y_pred)
                rows.append({"fold": fold_num, "k": k, "selector": SELECTOR, "model": name, **metrics})
                print(f"fold {fold_num} k={k} {name} [chi2]: f1={metrics['f1']:.3f} "
                      f"acc={metrics['accuracy']:.3f} ({time.time()-t0:.1f}s) params={best_params}")

    df = pd.DataFrame(rows)
    df.to_csv("results/chi2_svm_logreg_check.csv", index=False)
    print(f"\nTotal time: {time.time()-t_start:.1f}s")
    print("\n=== chi2 results ===")
    print(df.groupby(["model", "k"])[["accuracy", "f1"]].agg(["mean", "std"]).round(4))
    return df


def merge_into_main_results(chi2_df, main_path="results/nested_cv_results.csv"):
    """Append the chi2 rows to the main nested CV results file, tagging
    existing (pre-selector-column) rows as 'mrmr' since that's what
    src/nested_cv.py always used before this experiment."""
    main = pd.read_csv(main_path)
    if "selector" not in main.columns:
        main["selector"] = "mrmr"
    merged = pd.concat([main, chi2_df], ignore_index=True)
    merged.to_csv(main_path, index=False)
    print(f"\nMerged into {main_path}, new shape: {merged.shape}")


if __name__ == "__main__":
    results = run()
    merge_into_main_results(results)
