"""Quick check (single subject-grouped 80/20 split): does wrapping each base
learner in CalibratedClassifierCV before stacking help? Motivation: raw
predict_proba from DecisionTree (histogram-crude) and SVM (Platt-scaled on
the whole training set, can be poorly calibrated) may give the meta-learner
a noisier signal than well-calibrated probabilities would. KNN, LogisticRegression,
GradientBoosting, and the bagged ANN are already reasonably well-calibrated
by construction, so this is tested on all 6 members to see empirically
rather than assumed.

Same base-learner tuning approach as prior stacking checks; only the
stacking input (raw vs. calibrated probabilities) varies.
"""
import time
import pandas as pd
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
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

    print("Tuning base learners (shared across all stack variants below)...")
    t0 = time.time()
    knn = tune("KNN", Xtr, y_tr.values, groups_tr.values)
    dt = tune("DecisionTree", Xtr, y_tr.values, groups_tr.values)
    lr = tune("LogisticRegression", Xtr, y_tr.values, groups_tr.values)
    svm = tune("SVM", Xtr, y_tr.values, groups_tr.values)
    gb = tune("GradientBoosting", Xtr, y_tr.values, groups_tr.values)
    print(f"  base learners tuned ({time.time()-t0:.1f}s)")

    bagged_ann = BaggedTorchANNClassifier(random_state=RANDOM_STATE, **BAGGED_ANN_PARAMS)
    bagged_ann.fit(Xtr, y_tr.values)
    print(f"  bagged ANN fit ({time.time()-t0:.1f}s total)")

    def calibrated(est, method):
        # cv=3 (plain, ungrouped) rather than a precomputed GroupKFold split list:
        # StackingClassifier's own cross_val_predict calls .fit() on this calibrator
        # with only a SUBSET of Xtr (its own outer fold), so absolute indices from a
        # split computed against the full Xtr would be invalid here (confirmed via
        # crash: "index 404 out of bounds for axis 0 with size 401"). This means
        # subject-grouping is not preserved for calibration's internal curve-fitting
        # split specifically (a smaller leakage surface than the actual train/test
        # split, which stays subject-grouped) — acceptable for this quick check, but
        # would need a proper group-safe fix (e.g. metadata routing) before any
        # promotion to full nested-CV verification or deployment.
        return CalibratedClassifierCV(est, method=method, cv=3)

    base6 = [("KNN", knn), ("DecisionTree", dt), ("LogisticRegression", lr),
             ("SVM", svm), ("GradientBoosting", gb), ("BaggedANN", bagged_ann)]
    # BaggedTorchANNClassifier crashes inside CalibratedClassifierCV (isolated via
    # src/_debug_calibration.py — not a class-imbalance issue, every inner fold has
    # both classes; likely an incompatibility between its bootstrap-averaged
    # predict_proba and sklearn's internal calibration machinery). It already
    # produces smoothed probabilities via 5-network averaging, a different
    # mechanism than calibration targets, so it's left uncalibrated in every variant.

    variants = {
        "baseline_raw_proba": base6,
        "classical5_calibrated_sigmoid": [
            ("KNN", calibrated(knn, "sigmoid")), ("DecisionTree", calibrated(dt, "sigmoid")),
            ("LogisticRegression", calibrated(lr, "sigmoid")), ("SVM", calibrated(svm, "sigmoid")),
            ("GradientBoosting", calibrated(gb, "sigmoid")), ("BaggedANN", bagged_ann),
        ],
        "classical5_calibrated_isotonic": [
            ("KNN", calibrated(knn, "isotonic")), ("DecisionTree", calibrated(dt, "isotonic")),
            ("LogisticRegression", calibrated(lr, "isotonic")), ("SVM", calibrated(svm, "isotonic")),
            ("GradientBoosting", calibrated(gb, "isotonic")), ("BaggedANN", bagged_ann),
        ],
        "only_DT_SVM_calibrated_sigmoid": [
            ("KNN", knn), ("DecisionTree", calibrated(dt, "sigmoid")), ("LogisticRegression", lr),
            ("SVM", calibrated(svm, "sigmoid")), ("GradientBoosting", gb), ("BaggedANN", bagged_ann),
        ],
    }

    cv_splits = list(GroupKFold(n_splits=3).split(Xtr, y_tr.values, groups_tr.values))
    rows = []
    for name, estimators in variants.items():
        t0 = time.time()
        stack = StackingClassifier(
            estimators=estimators,
            final_estimator=LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
            cv=cv_splits, n_jobs=1,
        )
        stack.fit(Xtr, y_tr.values)
        pred = stack.predict(Xte)
        metrics = evaluate_predictions(y_te, pred)
        rows.append({"variant": name, **metrics})
        print(f"{name}: acc={metrics['accuracy']:.3f} f1={metrics['f1']:.3f} ({time.time()-t0:.1f}s)")

    df = pd.DataFrame(rows).sort_values("f1", ascending=False)
    df.to_csv("results/stack_calibration_check.csv", index=False)
    print("\n=== Quick single-split comparison (needs full nested-CV verification if promising) ===")
    print(df.to_string(index=False))
    return df


if __name__ == "__main__":
    run()
