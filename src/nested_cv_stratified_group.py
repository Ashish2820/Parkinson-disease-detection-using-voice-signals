"""Quick methodological check: does StratifiedGroupKFold (keeps each fold's
class balance close to the overall 74.6%/25.4% PD/Healthy ratio, on top of
the existing subject-grouping safety) reduce the stacking ensemble's fold
variance or improve its mean accuracy, compared to plain GroupKFold (which
only guarantees group-safety, not per-fold class balance)?

Same 6-member stack (KNN, DecisionTree, LogisticRegression, SVM,
GradientBoosting, BaggedANN), same k=150/mrmr, same tuning approach as
src/check_stacking_xgb_verify.py's baseline path — only the outer AND inner
CV splitter changes. Compare against the already-established GroupKFold
baseline (85.82% +- 3.79% accuracy, 90.92% +- 2.49% F1, from that same
script) rather than re-running it, since nothing about the model or features
changed.
"""
import time
import pandas as pd
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler

from src.preprocessing import load_raw_Xyg
from src.feature_selection import get_ranking
from src.tuning import PARAM_GRIDS, BASE_ESTIMATORS
from src.torch_ann import BaggedTorchANNClassifier
from src.evaluate import evaluate_predictions

K = 150
OUTER_SPLITS = 5
INNER_SPLITS = 3
RANDOM_STATE = 42
BAGGED_ANN_PARAMS = dict(hidden_sizes=(128, 64, 32), dropout=0.5, lr=0.0005, n_estimators=5)


def tune(name, X, y, groups):
    estimator = BASE_ESTIMATORS[name](RANDOM_STATE)
    grid = PARAM_GRIDS[name]
    cv = list(StratifiedGroupKFold(n_splits=INNER_SPLITS, shuffle=True, random_state=RANDOM_STATE).split(X, y, groups))
    search = RandomizedSearchCV(estimator, param_distributions=grid, n_iter=10, cv=cv,
                                 scoring="f1", random_state=RANDOM_STATE, n_jobs=1)
    search.fit(X, y)
    return search.best_estimator_


def run():
    X, y, groups = load_raw_Xyg()
    outer_cv = StratifiedGroupKFold(n_splits=OUTER_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    fold_num = 0
    t_start = time.time()

    for train_idx, test_idx in outer_cv.split(X, y, groups):
        fold_num += 1
        X_tr_raw, X_te_raw = X.iloc[train_idx], X.iloc[test_idx]
        y_tr, y_te = y.iloc[train_idx], y.iloc[test_idx]
        groups_tr = groups.iloc[train_idx]

        test_balance = y_te.value_counts(normalize=True).to_dict()
        print(f"fold {fold_num}: test-fold class balance = {test_balance}")

        scaler = StandardScaler()
        X_tr = pd.DataFrame(scaler.fit_transform(X_tr_raw), columns=X.columns, index=X_tr_raw.index)
        X_te = pd.DataFrame(scaler.transform(X_te_raw), columns=X.columns, index=X_te_raw.index)

        ranking = get_ranking("mrmr", X_tr, y_tr, k=K)
        feats = ranking[:K]
        Xtr, Xte = X_tr[feats].values, X_te[feats].values

        t0 = time.time()
        knn = tune("KNN", Xtr, y_tr.values, groups_tr.values)
        dt = tune("DecisionTree", Xtr, y_tr.values, groups_tr.values)
        lr = tune("LogisticRegression", Xtr, y_tr.values, groups_tr.values)
        svm = tune("SVM", Xtr, y_tr.values, groups_tr.values)
        gb = tune("GradientBoosting", Xtr, y_tr.values, groups_tr.values)
        bagged_ann = BaggedTorchANNClassifier(random_state=RANDOM_STATE, **BAGGED_ANN_PARAMS)
        bagged_ann.fit(Xtr, y_tr.values)
        print(f"fold {fold_num}: base learners tuned ({time.time()-t0:.1f}s)")

        cv_splits = list(StratifiedGroupKFold(n_splits=INNER_SPLITS, shuffle=True,
                                               random_state=RANDOM_STATE).split(Xtr, y_tr.values, groups_tr.values))
        stack = StackingClassifier(
            estimators=[("KNN", knn), ("DecisionTree", dt), ("LogisticRegression", lr),
                        ("SVM", svm), ("GradientBoosting", gb), ("BaggedANN", bagged_ann)],
            final_estimator=LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
            cv=cv_splits, n_jobs=1,
        )
        stack.fit(Xtr, y_tr.values)
        pred = stack.predict(Xte)
        metrics = evaluate_predictions(y_te, pred)
        rows.append({"fold": fold_num, "variant": "StackingEnsemble6_StratifiedGroupKFold", **metrics})
        print(f"fold {fold_num} StackingEnsemble6_StratifiedGroupKFold: acc={metrics['accuracy']:.3f} "
              f"f1={metrics['f1']:.3f} ({time.time()-t0:.1f}s total)")

    df = pd.DataFrame(rows)
    df.to_csv("results/stratified_group_kfold_check.csv", index=False)
    print(f"\nTotal time: {time.time()-t_start:.1f}s")
    summary = df[["accuracy", "precision", "recall", "f1"]].agg(["mean", "std"])
    print("\n=== StratifiedGroupKFold result (compare to GroupKFold baseline: 85.82% +- 3.79% acc, 90.92% +- 2.49% F1) ===")
    print(summary.round(4))
    return df


if __name__ == "__main__":
    run()
