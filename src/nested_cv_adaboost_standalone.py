"""Full 5-fold subject-grouped nested-CV evaluation of standalone AdaBoost
(mRMR, k=150) -- same protocol as every other individual-model number
reported in this project (Decision Tree, KNN, SVM, Logistic Regression,
GradientBoosting, Bagged ANN, StackingEnsemble6), so this is directly
comparable to those honest numbers, not just the quick single-split check
(src/check_stack_ada_lda.py) that first flagged it as promising
(standalone: 88.9% acc / 92.7% f1 on one split).

Per this project's own rule, that single-split number is a hypothesis, not
a result — every other "strong-looking" candidate this session (LightGBM,
CatBoost, ExtraTrees swaps) lost most of its apparent edge under full
verification.
"""
import time
import pandas as pd
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GroupKFold, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler

from src.preprocessing import load_raw_Xyg
from src.feature_selection import get_ranking
from src.evaluate import evaluate_predictions

K = 150
OUTER_SPLITS = 5
INNER_SPLITS = 3
RANDOM_STATE = 42

ADA_GRID = {
    "n_estimators": [50, 100, 200, 300],
    "learning_rate": [0.01, 0.05, 0.1, 0.5, 1.0],
    "estimator": [DecisionTreeClassifier(max_depth=1, random_state=RANDOM_STATE),
                  DecisionTreeClassifier(max_depth=2, random_state=RANDOM_STATE),
                  DecisionTreeClassifier(max_depth=3, random_state=RANDOM_STATE)],
}


def tune_ada(X, y, groups):
    cv = list(GroupKFold(n_splits=INNER_SPLITS).split(X, y, groups))
    search = RandomizedSearchCV(
        AdaBoostClassifier(random_state=RANDOM_STATE),
        ADA_GRID, n_iter=12, cv=cv, scoring="f1", random_state=RANDOM_STATE, n_jobs=1,
    )
    search.fit(X, y)
    return search.best_estimator_, search.best_params_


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

        ranking = get_ranking("mrmr", X_tr, y_tr, k=K)
        feats = ranking[:K]
        Xtr, Xte = X_tr[feats].values, X_te[feats].values

        t0 = time.time()
        ada, ada_params = tune_ada(Xtr, y_tr.values, groups_tr.values)
        print(f"fold {fold_num}: AdaBoost tuned {ada_params} ({time.time()-t0:.1f}s)")

        pred = ada.predict(Xte)
        proba = ada.predict_proba(Xte)[:, 1]
        metrics = evaluate_predictions(y_te, pred, y_proba=proba)
        rows.append({"fold": fold_num, "model": "AdaBoost_standalone", **metrics})
        print(f"fold {fold_num} AdaBoost: acc={metrics['accuracy']:.3f} f1={metrics['f1']:.3f} "
              f"spec={metrics['specificity']:.3f} roc_auc={metrics['roc_auc']:.3f} ({time.time()-t0:.1f}s total)")

    df = pd.DataFrame(rows)
    df.to_csv("results/nested_cv_adaboost_standalone_results.csv", index=False)
    print(f"\nTotal time: {time.time()-t_start:.1f}s")
    summary = df[["accuracy", "precision", "recall", "specificity", "f1", "roc_auc", "pr_auc"]].agg(["mean", "std"])
    print("\n=== Standalone AdaBoost (mRMR, k=150) — 5-fold subject-grouped nested CV ===")
    print(summary.round(4))
    print("\nFor reference, other standalone models (same protocol): GradientBoosting 84.4%, "
          "SVM 84.0%, LogisticRegression 83.2%, BaggedANN 82.5%, KNN 80.8%, DecisionTree 78.3% "
          "accuracy; StackingEnsemble6 85.8% accuracy (honest baseline).")
    return df


if __name__ == "__main__":
    run()
