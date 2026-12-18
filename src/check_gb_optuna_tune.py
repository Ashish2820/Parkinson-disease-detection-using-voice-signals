"""Quick check (single subject-grouped 80/20 split): does Bayesian
optimization (Optuna, TPE sampler) over GradientBoosting's hyperparameters
find something that generalizes better than the current production setting,
where a much wider RandomizedSearchCV grid (src/check_gb_deep_tune.py,
3.1M combinations, 60 random draws) made things WORSE (86.3% vs. 86.9%
baseline) by overfitting the inner-CV score?

This is a methodologically different attempt, not just "try again harder":
  - TPE search over CONTINUOUS ranges, not a huge discrete grid -- explores
    the space more efficiently per trial than uniform random sampling.
  - A more conservative trial budget (30, not 60) specifically to control
    the "search overfits the inner-CV estimate" risk that sank the last
    attempt -- more trials is not strictly better once the search starts
    exploiting noise in a 3-fold estimate on ~500 training rows.
  - The objective is still the mean F1 across the same 3-fold inner
    GroupKFold used everywhere else in this project, for comparability.

Base learners (KNN, DecisionTree, LogisticRegression, SVM, BaggedANN) are
tuned once and reused; only GradientBoosting's hyperparameters vary.
Whatever comes out of this is still a hypothesis, not a result -- a
promising quick-check number still needs full 5-fold nested-CV
verification before being trusted or deployed, same as everything else in
this project.
"""
import time
import numpy as np
import pandas as pd
import optuna
from sklearn.ensemble import StackingClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, RandomizedSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler

from src.preprocessing import load_raw_Xyg
from src.feature_selection import get_ranking
from src.tuning import PARAM_GRIDS, BASE_ESTIMATORS
from src.torch_ann import BaggedTorchANNClassifier
from src.evaluate import evaluate_predictions

K = 150
RANDOM_STATE = 42
BAGGED_ANN_PARAMS = dict(hidden_sizes=(128, 64, 32), dropout=0.5, lr=0.0005, n_estimators=5)
N_TRIALS = 30

optuna.logging.set_verbosity(optuna.logging.WARNING)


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

    print("Tuning shared base learners...")
    t0 = time.time()
    knn = tune("KNN", Xtr, y_tr.values, groups_tr.values)
    dt = tune("DecisionTree", Xtr, y_tr.values, groups_tr.values)
    lr = tune("LogisticRegression", Xtr, y_tr.values, groups_tr.values)
    svm = tune("SVM", Xtr, y_tr.values, groups_tr.values)
    gb_light = tune("GradientBoosting", Xtr, y_tr.values, groups_tr.values)
    print(f"  5 existing base learners tuned ({time.time()-t0:.1f}s)")

    bagged_ann = BaggedTorchANNClassifier(random_state=RANDOM_STATE, **BAGGED_ANN_PARAMS)
    bagged_ann.fit(Xtr, y_tr.values)
    print(f"  bagged ANN fit ({time.time()-t0:.1f}s total)")

    inner_cv = list(GroupKFold(n_splits=3).split(Xtr, y_tr.values, groups_tr.values))

    def objective(trial):
        params = dict(
            learning_rate=trial.suggest_float("learning_rate", 0.005, 0.3, log=True),
            max_iter=trial.suggest_int("max_iter", 50, 500),
            max_depth=trial.suggest_int("max_depth", 2, 10),
            max_leaf_nodes=trial.suggest_int("max_leaf_nodes", 7, 127),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 5, 50),
            l2_regularization=trial.suggest_float("l2_regularization", 1e-3, 10.0, log=True),
            max_features=trial.suggest_float("max_features", 0.3, 1.0),
        )
        model = HistGradientBoostingClassifier(random_state=RANDOM_STATE, **params)
        scores = cross_val_score(model, Xtr, y_tr.values, cv=inner_cv, scoring="f1", n_jobs=1)
        return scores.mean()

    print(f"  Bayesian-optimizing GradientBoosting: {N_TRIALS} trials (TPE sampler)...")
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
    study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=False)
    gb_optuna = HistGradientBoostingClassifier(random_state=RANDOM_STATE, **study.best_params)
    gb_optuna.fit(Xtr, y_tr.values)
    print(f"  Optuna best params: {study.best_params}")
    print(f"  Optuna best inner-CV F1: {study.best_value:.4f} ({time.time()-t0:.1f}s total)")

    cv_splits = list(GroupKFold(n_splits=3).split(Xtr, y_tr.values, groups_tr.values))
    shared = [("KNN", knn), ("DecisionTree", dt), ("LogisticRegression", lr), ("SVM", svm), ("BaggedANN", bagged_ann)]

    rows = []
    t0v = time.time()
    stack = StackingClassifier(estimators=shared + [("GradientBoosting", gb_light)],
                                final_estimator=LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
                                cv=cv_splits, n_jobs=1)
    stack.fit(Xtr, y_tr.values)
    pred = stack.predict(Xte)
    metrics = evaluate_predictions(y_te, pred)
    rows.append({"variant": "baseline_GB_lighttuned", **metrics})
    print(f"baseline_GB_lighttuned: acc={metrics['accuracy']:.3f} f1={metrics['f1']:.3f} ({time.time()-t0v:.1f}s)")

    t0v = time.time()
    stack = StackingClassifier(estimators=shared + [("GradientBoosting", gb_optuna)],
                                final_estimator=LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
                                cv=cv_splits, n_jobs=1)
    stack.fit(Xtr, y_tr.values)
    pred = stack.predict(Xte)
    metrics = evaluate_predictions(y_te, pred)
    rows.append({"variant": "GB_optuna_tuned", **metrics})
    print(f"GB_optuna_tuned: acc={metrics['accuracy']:.3f} f1={metrics['f1']:.3f} ({time.time()-t0v:.1f}s)")

    pred_solo_light = gb_light.predict(Xte)
    rows.append({"variant": "standalone_GB_lighttuned", **evaluate_predictions(y_te, pred_solo_light)})
    pred_solo_optuna = gb_optuna.predict(Xte)
    rows.append({"variant": "standalone_GB_optuna", **evaluate_predictions(y_te, pred_solo_optuna)})

    df = pd.DataFrame(rows).sort_values("f1", ascending=False)
    df.to_csv("results/check_gb_optuna_tune.csv", index=False)
    print("\n=== Quick single-split comparison (needs full nested-CV verification if promising) ===")
    print(df.to_string(index=False))
    return df


if __name__ == "__main__":
    run()
