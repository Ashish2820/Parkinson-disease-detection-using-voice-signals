"""Core NEUROVOICE experiment: incremental feature selection sweep.

For each feature-selection method (Chi2, ANOVA, mRMR) and each feature-count k,
train all 5 classifiers with and without SMOTE balancing, evaluate on a held-out
subject-wise test set, and log every result. This produces the comparison table
and the accuracy-vs-k curves referenced in the project report, and picks the
best-performing (selector, k, balance, classifier) combination as the final
NEUROVOICE model.
"""
import json
import time
import joblib
import pandas as pd
from pathlib import Path

from src.preprocessing import load_and_prepare
from src.feature_selection import get_ranking
from src.balancing import balance_with_smote
from src.models import get_classifiers
from src.evaluate import evaluate_predictions

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

K_VALUES = [5, 10, 20, 30, 50, 75, 100, 150, 200]
SELECTORS = ["chi2", "anova", "mrmr"]


def run():
    X_train, X_test, y_train, y_test, scaler = load_and_prepare()
    max_k = max(K_VALUES)

    print("Computing full rankings on training data only (no leakage)...")
    rankings = {}
    for method in SELECTORS:
        t0 = time.time()
        rankings[method] = get_ranking(method, X_train, y_train, k=max_k)
        print(f"  {method}: ranked in {time.time() - t0:.1f}s")

    rows = []
    best = {"f1": -1}
    classifiers_template = get_classifiers()

    total = len(SELECTORS) * len(K_VALUES) * 2 * len(classifiers_template)
    done = 0

    for method in SELECTORS:
        ranking = rankings[method]
        for k in K_VALUES:
            feats = ranking[:k]
            Xtr_k = X_train[feats]
            Xte_k = X_test[feats]

            for balanced in [False, True]:
                if balanced:
                    Xtr_use, ytr_use = balance_with_smote(Xtr_k, y_train)
                else:
                    Xtr_use, ytr_use = Xtr_k, y_train

                classifiers = get_classifiers()
                for clf_name, clf in classifiers.items():
                    clf.fit(Xtr_use, ytr_use)
                    y_pred = clf.predict(Xte_k)
                    metrics = evaluate_predictions(y_test, y_pred)

                    row = {
                        "selector": method,
                        "k": k,
                        "smote": balanced,
                        "classifier": clf_name,
                        **metrics,
                    }
                    rows.append(row)
                    done += 1

                    if metrics["f1"] > best["f1"]:
                        best = {
                            **row,
                            "features": feats,
                            "model": clf,
                            "scaler": scaler,
                        }

                    if done % 25 == 0:
                        print(f"  [{done}/{total}] {method} k={k} smote={balanced} {clf_name} "
                              f"acc={metrics['accuracy']:.3f} f1={metrics['f1']:.3f}")

    results_df = pd.DataFrame(rows)
    results_df.to_csv(RESULTS_DIR / "experiment_results.csv", index=False)
    print(f"\nSaved {len(results_df)} results to results/experiment_results.csv")

    print("\n=== BEST COMBINATION (by F1) ===")
    print(f"selector={best['selector']} k={best['k']} smote={best['smote']} "
          f"classifier={best['classifier']}")
    print(f"accuracy={best['accuracy']:.4f} precision={best['precision']:.4f} "
          f"recall={best['recall']:.4f} f1={best['f1']:.4f}")

    joblib.dump(best["model"], RESULTS_DIR / "best_model.pkl")
    joblib.dump(best["scaler"], RESULTS_DIR / "best_scaler.pkl")
    with open(RESULTS_DIR / "best_config.json", "w") as f:
        json.dump({
            "selector": best["selector"],
            "k": best["k"],
            "smote": best["smote"],
            "classifier": best["classifier"],
            "features": best["features"],
            "metrics": {m: best[m] for m in ["accuracy", "precision", "recall", "f1"]},
        }, f, indent=2)
    print("Saved best model, scaler, and config to results/")

    return results_df, best


if __name__ == "__main__":
    run()
