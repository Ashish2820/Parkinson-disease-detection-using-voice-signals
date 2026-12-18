"""Verification: does adding the (now-verified) Bagged PyTorch ANN as a 6th
base learner improve the Stacking Ensemble, under full nested-CV rigor?

The Bagged ANN's hyperparameters are fixed at the values already established
as best (hidden_sizes=(128,64,32), dropout=0.5, lr=0.0005, n_estimators=5,
from src/check_bagged_ann.py) rather than re-tuned inside the stack, for the
same computational-boundedness reason as before. The other 5 base learners
are tuned normally via RandomizedSearchCV, exactly as in the deployed stack.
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
from src.torch_ann import BaggedTorchANNClassifier

K = 150
STACK_MEMBERS_5 = ["KNN", "DecisionTree", "LogisticRegression", "SVM", "GradientBoosting"]
BAGGED_ANN_PARAMS = dict(hidden_sizes=(128, 64, 32), dropout=0.5, lr=0.0005, n_estimators=5)


def build_stack(X, y, groups, include_ann):
    tuned = {}
    for name in STACK_MEMBERS_5:
        best_model, _ = tune_classifier(name, X, y, groups)
        tuned[name] = best_model

    estimators = [(n, tuned[n]) for n in STACK_MEMBERS_5]
    if include_ann:
        ann = BaggedTorchANNClassifier(random_state=RANDOM_STATE, **BAGGED_ANN_PARAMS)
        estimators.append(("bagged_ann", ann))

    cv_splits = list(GroupKFold(n_splits=INNER_SPLITS).split(X, y, groups))
    stack = StackingClassifier(
        estimators=estimators,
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
        Xtr_k, Xte_k = X_tr[feats].values, X_te[feats].values

        for variant, include_ann in [("stack5", False), ("stack6_with_ann", True)]:
            t0 = time.time()
            stack = build_stack(Xtr_k, y_tr.values, groups_tr.values, include_ann)
            pred = stack.predict(Xte_k)
            metrics = evaluate_predictions(y_te, pred)
            rows.append({"fold": fold_num, "variant": variant, **metrics})
            print(f"fold {fold_num} {variant}: f1={metrics['f1']:.3f} acc={metrics['accuracy']:.3f} "
                  f"({time.time()-t0:.1f}s)")

    df = pd.DataFrame(rows)
    df.to_csv("results/stacking_with_ann_check.csv", index=False)
    print(f"\nTotal time: {time.time()-t_start:.1f}s")
    summary = df.groupby("variant")[["accuracy", "f1"]].agg(["mean", "std"]).round(4)
    print("\n=== Full-rigor comparison ===")
    print(summary.sort_values(("f1", "mean"), ascending=False))
    return df


if __name__ == "__main__":
    run()
