"""Quick check (single subject-grouped 80/20 split, not yet full nested CV):
does the stacking ensemble improve from either of two untried levers?

  1. passthrough=True — the meta-learner (LogisticRegression) sees the base
     models' predictions AND the original k=150 features, not just the
     predictions. Sometimes helps stacking when base learners disagree in
     ways correlated with specific raw features.
  2. Swapping plain KNN for BaggedKNN (n_neighbors=21, weights='distance',
     p=1, n_estimators=5) as a 7th consideration — bagging was already
     verified (src/check_bagged_knn.py) to genuinely help KNN alone
     (+-6.4% fold variance is the highest of any single model), so it may
     help as a stack member too, on top of the already-verified BaggedTorchANN
     6-member stack (src/check_stacking_with_bagged_ann.py).

Base learners are tuned ONCE on this split and reused across all stack
variants below, so this stays cheap; only the stacking meta-layer changes
between variants. If anything here looks promising, it still needs full
5-fold nested-CV verification before being trusted or deployed — same
discipline as every other change in this project.
"""
import time
import pandas as pd
from sklearn.ensemble import StackingClassifier, BaggingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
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
BAGGED_KNN_PARAMS = dict(n_neighbors=21, weights="distance", p=1)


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

    print("Tuning base learners once (shared across all stack variants below)...")
    t0 = time.time()
    knn = tune("KNN", Xtr, y_tr.values, groups_tr.values)
    dt = tune("DecisionTree", Xtr, y_tr.values, groups_tr.values)
    lr = tune("LogisticRegression", Xtr, y_tr.values, groups_tr.values)
    svm = tune("SVM", Xtr, y_tr.values, groups_tr.values)
    gb = tune("GradientBoosting", Xtr, y_tr.values, groups_tr.values)
    print(f"  base learners tuned ({time.time()-t0:.1f}s)")

    bagged_ann = BaggedTorchANNClassifier(random_state=RANDOM_STATE, **BAGGED_ANN_PARAMS)
    bagged_ann.fit(Xtr, y_tr.values)

    bagged_knn = BaggingClassifier(estimator=KNeighborsClassifier(**BAGGED_KNN_PARAMS),
                                    n_estimators=5, random_state=RANDOM_STATE)
    bagged_knn.fit(Xtr, y_tr.values)
    print(f"  bagged ANN + bagged KNN fit ({time.time()-t0:.1f}s total)")

    cv_splits = list(GroupKFold(n_splits=3).split(Xtr, y_tr.values, groups_tr.values))

    variants = {
        "baseline_6member": ([("KNN", knn), ("DecisionTree", dt), ("LogisticRegression", lr),
                               ("SVM", svm), ("GradientBoosting", gb), ("BaggedANN", bagged_ann)], False),
        "6member_passthrough": ([("KNN", knn), ("DecisionTree", dt), ("LogisticRegression", lr),
                                  ("SVM", svm), ("GradientBoosting", gb), ("BaggedANN", bagged_ann)], True),
        "7member_baggedKNN": ([("KNN", knn), ("BaggedKNN", bagged_knn), ("DecisionTree", dt),
                                ("LogisticRegression", lr), ("SVM", svm), ("GradientBoosting", gb),
                                ("BaggedANN", bagged_ann)], False),
        "7member_baggedKNN_passthrough": ([("KNN", knn), ("BaggedKNN", bagged_knn), ("DecisionTree", dt),
                                            ("LogisticRegression", lr), ("SVM", svm), ("GradientBoosting", gb),
                                            ("BaggedANN", bagged_ann)], True),
        "swap_plainKNN_for_bagged": ([("BaggedKNN", bagged_knn), ("DecisionTree", dt),
                                       ("LogisticRegression", lr), ("SVM", svm), ("GradientBoosting", gb),
                                       ("BaggedANN", bagged_ann)], False),
    }

    rows = []
    for name, (estimators, passthrough) in variants.items():
        t0 = time.time()
        stack = StackingClassifier(
            estimators=estimators,
            final_estimator=LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
            cv=cv_splits, passthrough=passthrough, n_jobs=1,
        )
        stack.fit(Xtr, y_tr.values)
        pred = stack.predict(Xte)
        metrics = evaluate_predictions(y_te, pred)
        rows.append({"variant": name, **metrics})
        print(f"{name}: acc={metrics['accuracy']:.3f} f1={metrics['f1']:.3f} ({time.time()-t0:.1f}s)")

    df = pd.DataFrame(rows).sort_values("f1", ascending=False)
    df.to_csv("results/stack_passthrough_baggedknn_check.csv", index=False)
    print("\n=== Quick single-split comparison (needs full nested-CV verification if promising) ===")
    print(df.to_string(index=False))
    return df


if __name__ == "__main__":
    run()
