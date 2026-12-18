"""Quick check (single subject-grouped 80/20 split): does bagging the ENTIRE
6-member stack (not just the ANN, which already showed this works) reduce
variance / improve accuracy?

Protocol: tune each base learner's hyperparameters ONCE on the full training
fold (cheap, reused across replicates -- same approach as
BaggedTorchANNClassifier, which doesn't retune per bootstrap draw either).
Then fit N independent stacks, each on a different SUBJECT-LEVEL bootstrap
resample of the training subjects (resampling subjects, then taking all
their recordings, to keep subject-grouping intact within each replicate).
Average the N stacks' predict_proba outputs; compare to the single
(non-bagged) stack on the same held-out test fold.
"""
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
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
N_STACK_REPLICATES = 3


def tune(name, X, y, groups):
    estimator = BASE_ESTIMATORS[name](RANDOM_STATE)
    grid = PARAM_GRIDS[name]
    cv = list(GroupKFold(n_splits=3).split(X, y, groups))
    search = RandomizedSearchCV(estimator, param_distributions=grid, n_iter=10, cv=cv,
                                 scoring="f1", random_state=RANDOM_STATE, n_jobs=1)
    search.fit(X, y)
    return search.best_params_


def fit_stack_on_indices(Xtr, y_tr, groups_tr, idx, best_params, seed):
    Xb, yb, gb = Xtr[idx], y_tr[idx], groups_tr[idx]
    cv_splits = list(GroupKFold(n_splits=3).split(Xb, yb, gb))

    knn = BASE_ESTIMATORS["KNN"](seed).set_params(**best_params["KNN"])
    dt = BASE_ESTIMATORS["DecisionTree"](seed).set_params(**best_params["DecisionTree"])
    lr = BASE_ESTIMATORS["LogisticRegression"](seed).set_params(**best_params["LogisticRegression"])
    svm = BASE_ESTIMATORS["SVM"](seed).set_params(**best_params["SVM"])
    gb_ = BASE_ESTIMATORS["GradientBoosting"](seed).set_params(**best_params["GradientBoosting"])
    bagged_ann = BaggedTorchANNClassifier(random_state=seed, **BAGGED_ANN_PARAMS)
    bagged_ann.fit(Xb, yb)

    stack = StackingClassifier(
        estimators=[("KNN", knn), ("DecisionTree", dt), ("LogisticRegression", lr),
                    ("SVM", svm), ("GradientBoosting", gb_), ("BaggedANN", bagged_ann)],
        final_estimator=LogisticRegression(max_iter=2000, random_state=seed),
        cv=cv_splits, n_jobs=1,
    )
    stack.fit(Xb, yb)
    return stack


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
    y_tr_v, groups_tr_v = y_tr.values, groups_tr.values

    print("Tuning base-learner hyperparameters once (reused across all bagged replicates)...")
    t0 = time.time()
    best_params = {name: tune(name, Xtr, y_tr_v, groups_tr_v)
                    for name in ["KNN", "DecisionTree", "LogisticRegression", "SVM", "GradientBoosting"]}
    print(f"  tuned ({time.time()-t0:.1f}s): {best_params}")

    # Single (non-bagged) stack -- the current deployed approach -- for comparison.
    t0 = time.time()
    all_idx = np.arange(len(Xtr))
    single_stack = fit_stack_on_indices(Xtr, y_tr_v, groups_tr_v, all_idx, best_params, RANDOM_STATE)
    proba_single = single_stack.predict_proba(Xte)[:, 1]
    pred_single = (proba_single >= 0.5).astype(int)
    m_single = evaluate_predictions(y_te, pred_single, y_proba=proba_single)
    print(f"single_stack: acc={m_single['accuracy']:.3f} f1={m_single['f1']:.3f} "
          f"roc_auc={m_single['roc_auc']:.3f} ({time.time()-t0:.1f}s)")

    # N bagged replicates: subject-level bootstrap resample of training subjects.
    unique_subjects = np.unique(groups_tr_v)
    rng = np.random.RandomState(RANDOM_STATE)
    probas = [proba_single]  # include the seed=RANDOM_STATE full-data fit as replicate 0
    for i in range(1, N_STACK_REPLICATES):
        boot_subjects = rng.choice(unique_subjects, size=len(unique_subjects), replace=True)
        boot_idx = np.concatenate([np.where(groups_tr_v == s)[0] for s in boot_subjects])
        t0 = time.time()
        rep_stack = fit_stack_on_indices(Xtr, y_tr_v, groups_tr_v, boot_idx, best_params, RANDOM_STATE + i)
        proba_rep = rep_stack.predict_proba(Xte)[:, 1]
        probas.append(proba_rep)
        print(f"  replicate {i}: fit on {len(boot_idx)} bootstrap rows ({time.time()-t0:.1f}s)")

    proba_bagged = np.mean(probas, axis=0)
    pred_bagged = (proba_bagged >= 0.5).astype(int)
    m_bagged = evaluate_predictions(y_te, pred_bagged, y_proba=proba_bagged)
    print(f"bagged_stack (N={N_STACK_REPLICATES}): acc={m_bagged['accuracy']:.3f} f1={m_bagged['f1']:.3f} "
          f"roc_auc={m_bagged['roc_auc']:.3f}")

    df = pd.DataFrame([
        {"variant": "single_stack", **m_single},
        {"variant": f"bagged_stack_N{N_STACK_REPLICATES}", **m_bagged},
    ])
    df.to_csv("results/check_stack_bagging.csv", index=False)
    print("\n=== Quick single-split comparison (needs full nested-CV verification if promising) ===")
    print(df.to_string(index=False))
    return df


if __name__ == "__main__":
    run()
