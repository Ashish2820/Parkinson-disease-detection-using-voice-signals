"""Same rigorous methodology as src/nested_cv.py, run on the combined
Sakar+Oxford dataset (950 recordings, 284 subjects, 16 harmonized common
features) — to honestly test whether more subjects at the cost of far fewer
features helps or hurts, compared to Sakar alone (756/252/150).
"""
import json
import time
from pathlib import Path

import pandas as pd
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler

from src.preprocessing import load_raw_Xyg
from src.feature_selection import get_ranking
from src.tuning import PARAM_GRIDS, BASE_ESTIMATORS
from src.torch_ann import TorchANNClassifier
from src.evaluate import evaluate_predictions

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

DATASET = "combined"
SELECTOR = "mrmr"
K_VALUES = [8, 12, 16]
OUTER_SPLITS = 5
INNER_SPLITS = 3
N_ITER = 10
N_ITER_OVERRIDES = {"TorchANN": 6}
RANDOM_STATE = 42
STACK_MEMBERS = ["KNN", "DecisionTree", "LogisticRegression", "SVM", "GradientBoosting"]


def tune_classifier(name, X, y, groups, random_state=RANDOM_STATE):
    estimator = BASE_ESTIMATORS[name](random_state) if name != "TorchANN" else TorchANNClassifier(random_state=random_state)
    grid = PARAM_GRIDS[name]
    n_iter = N_ITER_OVERRIDES.get(name, N_ITER)
    inner_cv = list(GroupKFold(n_splits=INNER_SPLITS).split(X, y, groups))
    search = RandomizedSearchCV(
        estimator, param_distributions=grid, n_iter=min(n_iter, _grid_size(grid)),
        cv=inner_cv, scoring="f1", random_state=random_state, n_jobs=1,
    )
    search.fit(X, y)
    return search.best_estimator_, search.best_params_


def _grid_size(grid):
    size = 1
    for v in grid.values():
        size *= len(v)
    return size


def run():
    X, y, groups = load_raw_Xyg(dataset=DATASET)
    print(f"Combined dataset: {X.shape[0]} recordings, {groups.nunique()} subjects, {X.shape[1]} features")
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

            tuned_models = {}
            for name in ["KNN", "DecisionTree", "LogisticRegression", "SVM", "GradientBoosting", "TorchANN"]:
                t0 = time.time()
                best_model, best_params = tune_classifier(name, Xtr_k.values, y_tr.values, groups_tr.values)
                y_pred = best_model.predict(Xte_k.values)
                metrics = evaluate_predictions(y_te, y_pred)
                rows.append({"fold": fold_num, "k": k, "model": name, **metrics,
                             "best_params": json.dumps(best_params, default=str)})
                tuned_models[name] = best_model
                print(f"fold {fold_num} k={k} {name}: f1={metrics['f1']:.3f} acc={metrics['accuracy']:.3f} "
                      f"({time.time() - t0:.1f}s)")

            t0 = time.time()
            cv_splits = list(GroupKFold(n_splits=INNER_SPLITS).split(Xtr_k.values, y_tr.values, groups_tr.values))
            stack = StackingClassifier(
                estimators=[(n, tuned_models[n]) for n in STACK_MEMBERS],
                final_estimator=LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
                cv=cv_splits, n_jobs=1,
            )
            stack.fit(Xtr_k.values, y_tr.values)
            y_pred = stack.predict(Xte_k.values)
            metrics = evaluate_predictions(y_te, y_pred)
            rows.append({"fold": fold_num, "k": k, "model": "StackingEnsemble", **metrics, "best_params": ""})
            print(f"fold {fold_num} k={k} StackingEnsemble: f1={metrics['f1']:.3f} acc={metrics['accuracy']:.3f} "
                  f"({time.time() - t0:.1f}s)")

    results_df = pd.DataFrame(rows)
    results_df.to_csv(RESULTS_DIR / "combined_nested_cv_results.csv", index=False)
    print(f"\nTotal time: {time.time() - t_start:.1f}s")

    summary = results_df.groupby(["k", "model"])[["accuracy", "precision", "recall", "f1"]].agg(["mean", "std"])
    print("\n=== Combined dataset nested CV summary ===")
    print(summary.round(4).sort_values(("accuracy", "mean"), ascending=False))

    return results_df


if __name__ == "__main__":
    run()
