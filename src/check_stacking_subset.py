"""Verification: does a leaner Stacking Ensemble (fewer, stronger base
learners) genuinely beat the current 5-member stack, under full rigor?

A quick 3-fold check with fixed default hyperparameters found two candidates
edging out the current 5-member stack (KNN+DecisionTree+LogReg+SVM+GB):
  ('lr', 'gb')       : acc=0.8489 f1=0.9021  (2 members)
  ('dt', 'lr', 'gb') : acc=0.8490 f1=0.9018  (3 members)
  current full 5     : acc=0.8410 f1=0.8968

Given several prior quick-check "improvements" did not survive full-rigor
verification (SVM/LogReg k=300-400, TorchANN k=250, KNN k=25 — only the SVM
chi2 selector change ever held up), this needs the same 5-fold outer /
3-fold inner nested-CV + real per-fold hyperparameter tuning treatment
before being trusted enough to redeploy.
"""
import time
import pandas as pd
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from src.preprocessing import load_raw_Xyg
from src.feature_selection import get_ranking
from src.evaluate import evaluate_predictions
from src.nested_cv import tune_classifier, OUTER_SPLITS, INNER_SPLITS, RANDOM_STATE

K = 150  # the stack's already-established best k
CANDIDATE_SUBSETS = {
    "full5": ["KNN", "DecisionTree", "LogisticRegression", "SVM", "GradientBoosting"],
    "lr_gb": ["LogisticRegression", "GradientBoosting"],
    "dt_lr_gb": ["DecisionTree", "LogisticRegression", "GradientBoosting"],
}


def build_stack(names, X, y, groups):
    tuned = {}
    for name in names:
        best_model, _ = tune_classifier(name, X, y, groups)
        tuned[name] = best_model
    cv_splits = list(GroupKFold(n_splits=INNER_SPLITS).split(X, y, groups))
    stack = StackingClassifier(
        estimators=[(n, tuned[n]) for n in names],
        final_estimator=LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
        cv=cv_splits, n_jobs=1,
    )
    stack.fit(X, y)
    return stack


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
        Xtr_k, Xte_k = X_tr[feats], X_te[feats]

        for subset_name, members in CANDIDATE_SUBSETS.items():
            t0 = time.time()
            stack = build_stack(members, Xtr_k.values, y_tr.values, groups_tr.values)
            y_pred = stack.predict(Xte_k.values)
            metrics = evaluate_predictions(y_te, y_pred)
            rows.append({"fold": fold_num, "k": K, "subset": subset_name, **metrics})
            print(f"fold {fold_num} subset={subset_name}: f1={metrics['f1']:.3f} "
                  f"acc={metrics['accuracy']:.3f} ({time.time()-t0:.1f}s)")

    df = pd.DataFrame(rows)
    df.to_csv("results/stacking_subset_check.csv", index=False)
    print(f"\nTotal time: {time.time()-t_start:.1f}s")
    summary = df.groupby("subset")[["accuracy", "f1"]].agg(["mean", "std"]).round(4)
    print("\n=== Full-rigor comparison ===")
    print(summary.sort_values(("f1", "mean"), ascending=False))
    return df


if __name__ == "__main__":
    run()
