"""Train a model restricted to ONLY the 114 features that can be honestly
computed from a raw microphone recording (src/audio_features.py), for use in
the live-microphone demo mode. This is a separate, lower-ceiling model from
the main 150-tqwt-feature research model — see audio_features.py's docstring
for why the two are not comparable.

Uses the same nested, subject-grouped CV methodology as src/nested_cv.py
(fewer feature-count values and no TorchANN, to keep runtime reasonable,
since the restricted feature universe is much smaller).
"""
import json
import time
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
from src.evaluate import evaluate_predictions
from src.audio_features import EXTRACTABLE_FEATURES

RESULTS_DIR = Path("results")
SELECTOR = "mrmr"
OUTER_SPLITS = 5
INNER_SPLITS = 3
N_ITER = 10
RANDOM_STATE = 42
CLASSIFIERS = ["KNN", "DecisionTree", "LogisticRegression", "SVM", "GradientBoosting"]

# The 114-feature EXTRACTABLE_FEATURES set includes MFCCs and their deltas,
# whose exact scale depends on frame-rate/window parameters we can't verify
# against the original (proprietary, undocumented) extraction software —
# testing revealed severe scale mismatches there (see conversation/commit
# history). The 32 "safe" features below are classical Praat acoustic
# measures (jitter, shimmer, harmonicity, pulses, intensity, formants, DFA,
# RPDE) with unambiguous, standard formulas — much higher confidence that a
# live recording's values are comparable to the dataset's.
_RISKY_PREFIXES = ("mean_MFCC", "std_MFCC", "mean_", "std_")  # MFCC + all delta/delta-delta names
SAFE_FEATURES = [
    f for f in EXTRACTABLE_FEATURES
    if not (f.startswith(_RISKY_PREFIXES) or "delta" in f.lower() or "MFCC" in f)
]


def tune_classifier(name, X, y, groups):
    estimator = BASE_ESTIMATORS[name](RANDOM_STATE)
    grid = PARAM_GRIDS[name]
    inner_cv = list(GroupKFold(n_splits=INNER_SPLITS).split(X, y, groups))
    search = RandomizedSearchCV(
        estimator, param_distributions=grid, n_iter=min(N_ITER, _grid_size(grid)),
        cv=inner_cv, scoring="f1", random_state=RANDOM_STATE, n_jobs=1,
    )
    search.fit(X, y)
    return search.best_estimator_, search.best_params_


def _grid_size(grid):
    size = 1
    for v in grid.values():
        size *= len(v)
    return size


K_VALUES = [12, 22, 32]


def nested_cv_restricted(X_full, y, groups):
    X = X_full[SAFE_FEATURES]
    outer_cv = GroupKFold(n_splits=OUTER_SPLITS)
    rows = []
    fold_num = 0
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
            tuned = {}
            for name in CLASSIFIERS:
                t0 = time.time()
                model, params = tune_classifier(name, Xtr_k.values, y_tr.values, groups_tr.values)
                pred = model.predict(Xte_k.values)
                metrics = evaluate_predictions(y_te, pred)
                rows.append({"fold": fold_num, "k": k, "model": name, **metrics})
                tuned[name] = model
                print(f"[live-mic] fold {fold_num} k={k} {name}: f1={metrics['f1']:.3f} ({time.time()-t0:.1f}s)")

            cv_splits = list(GroupKFold(n_splits=INNER_SPLITS).split(Xtr_k.values, y_tr.values, groups_tr.values))
            stack = StackingClassifier(
                estimators=[(n, tuned[n]) for n in CLASSIFIERS],
                final_estimator=LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
                cv=cv_splits, n_jobs=1,
            )
            stack.fit(Xtr_k.values, y_tr.values)
            pred = stack.predict(Xte_k.values)
            metrics = evaluate_predictions(y_te, pred)
            rows.append({"fold": fold_num, "k": k, "model": "StackingEnsemble", **metrics})
            print(f"[live-mic] fold {fold_num} k={k} StackingEnsemble: f1={metrics['f1']:.3f}")

    return pd.DataFrame(rows)


def main():
    X, y, groups = load_raw_Xyg()
    results = nested_cv_restricted(X, y, groups)
    results.to_csv(RESULTS_DIR / "live_mic_nested_cv_results.csv", index=False)

    summary = results.groupby(["k", "model"])[["accuracy", "precision", "recall", "f1"]].mean().round(3)
    print("\n=== Live-mic restricted-feature nested CV summary ===")
    print(summary.sort_values("f1", ascending=False))

    best = summary["f1"].idxmax()
    best_k, best_model_name = best
    print(f"\nBest: k={best_k} model={best_model_name}")

    # Refit final model on 100% of data, restricted feature universe.
    X_ext = X[SAFE_FEATURES]
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X_ext), columns=X_ext.columns, index=X_ext.index)
    ranking = get_ranking(SELECTOR, X_scaled, y, k=best_k)
    features = ranking[:best_k]
    X_k = X_scaled[features]

    tuned = {}
    for name in CLASSIFIERS:
        model, params = tune_classifier(name, X_k.values, y.values, groups.values)
        tuned[name] = model
        print(f"final tune {name}: {params}")

    if best_model_name == "StackingEnsemble":
        cv_splits = list(GroupKFold(n_splits=INNER_SPLITS).split(X_k.values, y.values, groups.values))
        final_model = StackingClassifier(
            estimators=[(n, tuned[n]) for n in CLASSIFIERS],
            final_estimator=LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
            cv=cv_splits, n_jobs=1,
        )
        final_model.fit(X_k.values, y.values)
    else:
        final_model = tuned[best_model_name]

    joblib.dump(final_model, RESULTS_DIR / "live_mic_model.pkl")
    joblib.dump(scaler, RESULTS_DIR / "live_mic_scaler.pkl")

    cv_stats = {m: {"mean": round(results[(results.k == best_k) & (results.model == best_model_name)][m].mean(), 4),
                     "std": round(results[(results.k == best_k) & (results.model == best_model_name)][m].std(), 4)}
                for m in ["accuracy", "precision", "recall", "f1"]}
    config = {
        "selector": SELECTOR, "k": int(best_k), "model_name": best_model_name,
        "features": features,
        "expected_performance_nested_cv": cv_stats,
        "note": "Trained on the 32 classical Praat acoustic measures (jitter, shimmer, "
                "harmonicity, glottal pulses, intensity, formants, DFA, RPDE) that have "
                "unambiguous standard formulas and can be computed consistently from a "
                "live recording. Deliberately excludes MFCCs and their deltas (also "
                "extractable in principle) because testing showed their exact scale "
                "depends on frame-rate/window parameters that can't be verified against "
                "the original dataset's undocumented extraction software, and also "
                "excludes the wavelet-transform features used by the main 150-feature "
                "research model for the same reason. Lower ceiling, higher trustworthiness.",
    }
    with open(RESULTS_DIR / "live_mic_config.json", "w") as f:
        json.dump(config, f, indent=2)
    print("\nSaved results/live_mic_model.pkl, live_mic_scaler.pkl, live_mic_config.json")


if __name__ == "__main__":
    main()
