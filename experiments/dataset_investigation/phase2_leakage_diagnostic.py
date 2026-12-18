# -*- coding: utf-8 -*-
"""Phase 2 supplementary diagnostic: quantify subject-level leakage risk by
comparing a NAIVE (recording-level random, non-grouped) split against the
subject-grouped split already used in Phase 3. This is a risk-measurement
exercise, not an attempt to find a better-tuned model -- same purpose and
methodology as the existing NEUROVOICE project's own Oxford-dataset
leakage demonstration. One model (Logistic Regression, fixed, untuned) is
used for both conditions so the only thing that differs is the split
strategy itself.
"""
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

RAW_DIR = Path("data/sakar2013")
OUT_DIR = Path("experiments/dataset_investigation/baseline_results")
RANDOM_STATE = 42

FEATURE_COLS = [
    "jitter_local", "jitter_local_abs", "jitter_rap", "jitter_ppq5", "jitter_ddp",
    "shimmer_local", "shimmer_local_dB", "shimmer_apq3", "shimmer_apq5", "shimmer_apq11", "shimmer_dda",
    "AC_autocorrelation", "NTH_noise_to_harmonics", "HTN_harmonics_to_noise",
    "median_pitch", "mean_pitch", "std_pitch", "min_pitch", "max_pitch",
    "num_pulses", "num_periods", "mean_period", "std_period",
    "frac_unvoiced_frames", "num_voice_breaks", "degree_voice_breaks",
]
TRAIN_COLS = ["subject_id"] + FEATURE_COLS + ["UPDRS", "class"]


def run():
    train = pd.read_csv(RAW_DIR / "train_data.txt", header=None, names=TRAIN_COLS)
    X = train[FEATURE_COLS].values
    y = train["class"].values
    groups = train["subject_id"].values

    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, random_state=RANDOM_STATE))

    # Naive: recording-level stratified random split -- recordings from the
    # same subject can land on both sides of a fold.
    naive_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    naive_scores = cross_val_score(clf, X, y, cv=naive_cv, scoring="accuracy", n_jobs=1)

    # Honest: subject-grouped split -- identical model, identical data,
    # only the split strategy changes.
    grouped_cv = GroupKFold(n_splits=5)
    grouped_scores = cross_val_score(clf, X, y, cv=grouped_cv.split(X, y, groups), scoring="accuracy", n_jobs=1)

    result = {
        "naive_nongrouped_accuracy_mean": float(naive_scores.mean()),
        "naive_nongrouped_accuracy_std": float(naive_scores.std()),
        "naive_nongrouped_fold_scores": naive_scores.tolist(),
        "subject_grouped_accuracy_mean": float(grouped_scores.mean()),
        "subject_grouped_accuracy_std": float(grouped_scores.std()),
        "subject_grouped_fold_scores": grouped_scores.tolist(),
        "inflation_points": float((naive_scores.mean() - grouped_scores.mean()) * 100),
        "model": "LogisticRegression (fixed, untuned, same for both conditions)",
        "purpose": "Leakage-risk measurement only (Phase 2) -- not a tuning attempt.",
    }

    print("=== Naive (non-grouped) vs. subject-grouped split, same model, same data ===")
    print(f"Naive split accuracy:    {result['naive_nongrouped_accuracy_mean']:.4f} "
          f"+/- {result['naive_nongrouped_accuracy_std']:.4f}")
    print(f"Subject-grouped accuracy: {result['subject_grouped_accuracy_mean']:.4f} "
          f"+/- {result['subject_grouped_accuracy_std']:.4f}")
    print(f"Apparent inflation from skipping subject-grouping: {result['inflation_points']:.1f} points")

    import json
    with open(OUT_DIR / "leakage_diagnostic.json", "w") as f:
        json.dump(result, f, indent=2)
    return result


if __name__ == "__main__":
    run()
