"""Train the final, deployable models on the FULL dataset.

Both the feature count (k) and the model itself are chosen dynamically by
reading nested_cv_results.csv, independently for the primary model and for
the stacking ensemble — rather than assuming both should share one fixed
k=150. This matters because different models have different sweet spots:
testing found KNN specifically loses badly to the curse of dimensionality at
150+ features (84.3% accuracy at k=30 vs 79.1% at k=150 in a single-split
check) while boosted/linear models keep improving with more features. Fixing
one k for every model would hide that and hand KNN an artificially bad
score.

Important distinction: the nested-CV numbers are the honest estimate of how
a configuration generalizes to unseen subjects. The models saved here are
refit on ALL available data (standard practice for a final deployed model)
and won't have their own held-out score — their expected real-world
performance is the nested-CV estimate for their chosen (model, k), not a
number produced by this script.

Saves two models, each with its own independently-chosen k/feature list:
  - final_model_primary.pkl  (whichever single classifier + k had the best mean F1)
  - final_model_stacking.pkl (Stacking Ensemble at its own best k)
"""
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler

from src.preprocessing import load_raw_Xyg
from src.feature_selection import get_ranking
from src.tuning import PARAM_GRIDS, BASE_ESTIMATORS
from src.torch_ann import TorchANNClassifier, BaggedTorchANNClassifier

RESULTS_DIR = Path("results")
SELECTOR = "mrmr"
RANDOM_STATE = 42
N_ITER = 10
CV_SPLITS = 5

# Two candidate stack compositions. "StackingEnsemble6" (with a bagged,
# variance-reduced ANN as a 6th base learner) was verified via full nested
# CV to beat the original 5-member stack (85.8% vs 85.4% accuracy, and
# meaningfully tighter variance: +-3.8% vs +-4.8%) — see
# src/check_stacking_with_bagged_ann.py. Both are kept here so the winner is
# picked from data (pick_best_stacking_variant), not hardcoded.
STACK_VARIANTS = {
    "StackingEnsemble": ["KNN", "DecisionTree", "LogisticRegression", "SVM", "GradientBoosting"],
    "StackingEnsemble6": ["KNN", "DecisionTree", "LogisticRegression", "SVM", "GradientBoosting", "BaggedTorchANN"],
}
# Fixed at the values already established as best across 5/5 nested-CV folds
# for the base ANN, plus n_estimators=5 verified best among {5, 10} for
# bagging — not re-tuned here, to keep the (already expensive) bagged-ANN
# fit cost bounded. See src/check_bagged_ann.py.
BAGGED_ANN_PARAMS = dict(hidden_sizes=(128, 64, 32), dropout=0.5, lr=0.0005, n_estimators=5)


def tune(name, X, y, groups):
    if name == "BaggedTorchANN":
        model = BaggedTorchANNClassifier(random_state=RANDOM_STATE, **BAGGED_ANN_PARAMS)
        model.fit(X, y)
        print(f"  {name}: fixed params={BAGGED_ANN_PARAMS} (not re-tuned, see module docstring)")
        return model
    if name == "TorchANN":
        estimator = TorchANNClassifier(random_state=RANDOM_STATE)
    else:
        estimator = BASE_ESTIMATORS[name](RANDOM_STATE)
    grid = PARAM_GRIDS[name]
    cv = list(GroupKFold(n_splits=CV_SPLITS).split(X, y, groups))
    search = RandomizedSearchCV(
        estimator, param_distributions=grid,
        n_iter=min(N_ITER, _grid_size(grid)), cv=cv, scoring="f1",
        random_state=RANDOM_STATE, n_jobs=1,
    )
    search.fit(X, y)
    print(f"  {name}: best_params={search.best_params_} cv_f1={search.best_score_:.3f}")
    return search.best_estimator_


def _grid_size(grid):
    size = 1
    for v in grid.values():
        size *= len(v)
    return size


def _load_results(nested_results_path):
    df = pd.read_csv(nested_results_path)
    if "selector" not in df.columns:
        df["selector"] = "mrmr"  # older result files predate the selector column
    return df


def pick_best_single_model(nested_results_path=RESULTS_DIR / "nested_cv_results.csv"):
    """Best (model, selector, k) triple among single classifiers (excludes the
    ensemble), searched across every (selector, k) combination actually
    tested in nested CV — not fixed to one selector or one k. Different
    models can genuinely prefer different selectors (verified: SVM does
    measurably better with chi2 than mRMR; Logistic Regression does not)."""
    df = _load_results(nested_results_path)
    df = df[~df["model"].isin(STACK_VARIANTS.keys())]
    means = df.groupby(["model", "selector", "k"])["f1"].mean().sort_values(ascending=False)
    print("\nSingle-model ranking across all (selector, k) (mean F1, nested CV), top 8:")
    print(means.head(8).round(4))
    model_name, selector, k = means.index[0]
    return model_name, selector, int(k)


def pick_best_stacking_variant(nested_results_path=RESULTS_DIR / "nested_cv_results.csv"):
    """Best (variant, k) among the tested stack compositions (mRMR only —
    mixing selectors across the stack's base learners was tested separately
    and found to hurt, not help). Picked from data, not hardcoded — if a
    future stack variant is added and verified, it just needs a row here."""
    df = _load_results(nested_results_path)
    df = df[(df["model"].isin(STACK_VARIANTS.keys())) & (df["selector"] == "mrmr")]
    means = df.groupby(["model", "k"])["f1"].mean().sort_values(ascending=False)
    print("\nStacking variant ranking across all k (mean F1, nested CV):")
    print(means.round(4))
    variant_name, k = means.index[0]
    return variant_name, int(k)


def cv_stats(nested_summary, model_name, k, selector="mrmr"):
    sub = nested_summary[(nested_summary["model"] == model_name) & (nested_summary["k"] == k)
                          & (nested_summary["selector"] == selector)]
    return {m: {"mean": round(sub[m].mean(), 4), "std": round(sub[m].std(), 4)}
            for m in ["accuracy", "precision", "recall", "f1"]}


def build_model_at_k(model_names_to_tune, k, X_full_scaled, y, groups, selector=SELECTOR):
    """Rank features at this k using the given selector, tune every requested
    model on that feature subset, return {name: fitted_estimator} plus the
    feature list used."""
    ranking = get_ranking(selector, X_full_scaled, y, k=k)
    features = ranking[:k]
    X_k = X_full_scaled[features]
    tuned = {}
    for name in model_names_to_tune:
        tuned[name] = tune(name, X_k.values, y.values, groups.values)
    return tuned, features


def main():
    X, y, groups = load_raw_Xyg()
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns, index=X.index)

    winner_name, winner_selector, winner_k = pick_best_single_model()
    stack_variant, stack_k = pick_best_stacking_variant()
    stack_members = STACK_VARIANTS[stack_variant]
    print(f"\nPrimary model: {winner_name} ({winner_selector}) at k={winner_k}")
    print(f"Stacking variant: {stack_variant} ({len(stack_members)} members) at k={stack_k}")

    print(f"\nTuning primary model at k={winner_k} (5-fold subject-grouped CV)...")
    primary_tuned, primary_features = build_model_at_k(
        [winner_name], winner_k, X_scaled, y, groups, selector=winner_selector
    )
    final_primary = primary_tuned[winner_name]

    print(f"\nTuning Stacking Ensemble's base learners at k={stack_k}...")
    stack_tuned, stack_features = build_model_at_k(stack_members, stack_k, X_scaled, y, groups, selector="mrmr")
    X_stack_k = X_scaled[stack_features]
    cv_splits = list(GroupKFold(n_splits=CV_SPLITS).split(X_stack_k.values, y.values, groups.values))
    stack = StackingClassifier(
        estimators=[(n, stack_tuned[n]) for n in stack_members],
        final_estimator=LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
        cv=cv_splits, n_jobs=1,
    )
    stack.fit(X_stack_k.values, y.values)

    joblib.dump(final_primary, RESULTS_DIR / "final_model_primary.pkl")
    joblib.dump(stack, RESULTS_DIR / "final_model_stacking.pkl")
    joblib.dump(scaler, RESULTS_DIR / "final_scaler.pkl")

    # Honest, nested-CV-derived expected performance (NOT computed from this script).
    nested_summary = _load_results(RESULTS_DIR / "nested_cv_results.csv")

    config = {
        "models": {
            "primary": {
                "file": "final_model_primary.pkl",
                "selector": winner_selector,
                "k": winner_k,
                "features": primary_features,
                "description": f"Tuned {winner_name} (best mean F1 among single models in nested CV, "
                                f"{winner_selector} selector, k={winner_k})",
                "expected_performance_nested_cv": cv_stats(nested_summary, winner_name, winner_k, winner_selector),
            },
            "stacking": {
                "file": "final_model_stacking.pkl",
                "selector": "mrmr",
                "k": stack_k,
                "variant": stack_variant,
                "features": stack_features,
                "description": f"Stacking Ensemble ({'+'.join(stack_members)} -> LogReg meta-learner, k={stack_k})",
                "expected_performance_nested_cv": cv_stats(nested_summary, stack_variant, stack_k, "mrmr"),
            },
        },
        "note": "expected_performance_nested_cv is the 5-fold subject-grouped nested "
                "cross-validation estimate (honest generalization estimate). These "
                "specific model files are refit on 100% of the available data for "
                "deployment and do not have their own held-out test score. Both the "
                "model and its feature count (k) are chosen dynamically from nested CV "
                "results, independently for primary vs. stacking, not hardcoded.",
    }
    with open(RESULTS_DIR / "final_config.json", "w") as f:
        json.dump(config, f, indent=2)

    print("\nSaved results/final_model_primary.pkl, final_model_stacking.pkl, "
          "final_scaler.pkl, final_config.json")
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "features"}
                       for k, v in config["models"].items()}, indent=2))


if __name__ == "__main__":
    main()
