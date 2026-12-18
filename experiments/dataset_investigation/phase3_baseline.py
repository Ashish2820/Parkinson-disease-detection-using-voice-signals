# -*- coding: utf-8 -*-
"""Phase 3: Independent baseline experiment on the Sakar et al. (2013)
dataset ONLY (train_data.txt: 1,040 recordings, 40 subjects, 20 PD + 20
Healthy). Completely separate pipeline from the existing NEUROVOICE code --
does not import src/, does not touch results/, does not retrain or
overwrite any existing model.

Validation: subject-wise GroupKFold (group = subject_id). Preprocessing
(StandardScaler) and hyperparameter search are refit inside every outer
training fold only, same discipline as the main project, so the outer test
fold is never touched before scoring.

test_data.txt is excluded from this experiment: every row in it is class=1
(PD), so it cannot support a healthy-vs-PD evaluation (see Phase 1 profile).

No feature selection step: only 26 features exist here (vs. 753 in the main
Sakar dataset), so curse-of-dimensionality is not a concern and selection
would add a tuning dimension without a clear justification for this
preliminary check.
"""
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import GroupKFold, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

RAW_DIR = Path("data/sakar2013")
OUT_DIR = Path("experiments/dataset_investigation/baseline_results")
FIG_DIR = Path("experiments/dataset_investigation/figures")
RANDOM_STATE = 42
OUTER_SPLITS = 5
INNER_SPLITS = 3

FEATURE_COLS = [
    "jitter_local", "jitter_local_abs", "jitter_rap", "jitter_ppq5", "jitter_ddp",
    "shimmer_local", "shimmer_local_dB", "shimmer_apq3", "shimmer_apq5", "shimmer_apq11", "shimmer_dda",
    "AC_autocorrelation", "NTH_noise_to_harmonics", "HTN_harmonics_to_noise",
    "median_pitch", "mean_pitch", "std_pitch", "min_pitch", "max_pitch",
    "num_pulses", "num_periods", "mean_period", "std_period",
    "frac_unvoiced_frames", "num_voice_breaks", "degree_voice_breaks",
]
TRAIN_COLS = ["subject_id"] + FEATURE_COLS + ["UPDRS", "class"]

PARAM_GRIDS = {
    "LogisticRegression": {
        "C": [0.001, 0.01, 0.1, 1, 10, 100],
        "class_weight": [None, "balanced"],
    },
    "SVM": {
        "C": [0.1, 1, 10, 100],
        "gamma": ["scale", "auto", 0.01, 0.001],
        "class_weight": [None, "balanced"],
    },
    "RandomForest": {
        "n_estimators": [100, 200, 400],
        "max_depth": [None, 5, 10, 20],
        "min_samples_leaf": [1, 2, 4],
        "class_weight": [None, "balanced"],
    },
    "GradientBoosting": {
        "max_iter": [100, 200, 300],
        "learning_rate": [0.01, 0.05, 0.1, 0.2],
        "max_depth": [3, 5, 8, None],
    },
}


def make_estimator(name):
    if name == "LogisticRegression":
        return LogisticRegression(max_iter=3000, random_state=RANDOM_STATE)
    if name == "SVM":
        return SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE)
    if name == "RandomForest":
        return RandomForestClassifier(random_state=RANDOM_STATE)
    if name == "GradientBoosting":
        return HistGradientBoostingClassifier(random_state=RANDOM_STATE)
    raise ValueError(name)


def evaluate(y_true, y_pred, y_proba):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    acc = (tp + tn) / (tp + tn + fp + fn)
    precision = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
    recall = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    specificity = tn / (tn + fp) if (tn + fp) > 0 else float("nan")
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else float("nan")
    try:
        roc_auc = roc_auc_score(y_true, y_proba)
    except ValueError:
        roc_auc = float("nan")
    return dict(accuracy=acc, precision=precision, recall=recall, specificity=specificity,
                f1=f1, roc_auc=roc_auc, tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))


def run():
    train = pd.read_csv(RAW_DIR / "train_data.txt", header=None, names=TRAIN_COLS)
    X_all = train[FEATURE_COLS]
    y_all = train["class"]
    groups_all = train["subject_id"]

    outer_cv = GroupKFold(n_splits=OUTER_SPLITS)
    models = ["LogisticRegression", "SVM", "RandomForest", "GradientBoosting"]
    all_rows = []
    fold_meta = []
    agg_cm = {m: np.zeros((2, 2), dtype=int) for m in models}
    t_start = time.time()

    for fold_num, (train_idx, test_idx) in enumerate(outer_cv.split(X_all, y_all, groups_all), start=1):
        X_tr_raw, X_te_raw = X_all.iloc[train_idx], X_all.iloc[test_idx]
        y_tr, y_te = y_all.iloc[train_idx], y_all.iloc[test_idx]
        g_tr = groups_all.iloc[train_idx]
        g_te = groups_all.iloc[test_idx]

        scaler = StandardScaler()
        Xtr = scaler.fit_transform(X_tr_raw)
        Xte = scaler.transform(X_te_raw)

        meta = {
            "fold": fold_num,
            "train_subjects": int(g_tr.nunique()), "train_recordings": int(len(train_idx)),
            "test_subjects": int(g_te.nunique()), "test_recordings": int(len(test_idx)),
            "train_class_balance": y_tr.value_counts().to_dict(),
            "test_class_balance": y_te.value_counts().to_dict(),
        }
        fold_meta.append(meta)
        print(f"fold {fold_num}: train {meta['train_subjects']} subj / {meta['train_recordings']} rec "
              f"(class {meta['train_class_balance']}); test {meta['test_subjects']} subj / "
              f"{meta['test_recordings']} rec (class {meta['test_class_balance']})")

        inner_cv = list(GroupKFold(n_splits=INNER_SPLITS).split(Xtr, y_tr.values, g_tr.values))
        for name in models:
            t0 = time.time()
            est = make_estimator(name)
            grid = PARAM_GRIDS[name]
            search = RandomizedSearchCV(est, grid, n_iter=min(10, np.prod([len(v) for v in grid.values()])),
                                         cv=inner_cv, scoring="f1", random_state=RANDOM_STATE, n_jobs=1)
            search.fit(Xtr, y_tr.values)
            best = search.best_estimator_
            pred = best.predict(Xte)
            proba = best.predict_proba(Xte)[:, 1] if hasattr(best, "predict_proba") else pred
            metrics = evaluate(y_te.values, pred, proba)
            agg_cm[name] += confusion_matrix(y_te.values, pred, labels=[0, 1])
            row = {"fold": fold_num, "model": name, "best_params": json.dumps(search.best_params_), **metrics}
            all_rows.append(row)
            print(f"  {name}: acc={metrics['accuracy']:.3f} f1={metrics['f1']:.3f} "
                  f"spec={metrics['specificity']:.3f} roc_auc={metrics['roc_auc']:.3f} ({time.time()-t0:.1f}s)")

    df = pd.DataFrame(all_rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_DIR / "fold_results.csv", index=False)
    with open(OUT_DIR / "fold_metadata.json", "w") as f:
        json.dump(fold_meta, f, indent=2)

    summary = df.groupby("model")[["accuracy", "precision", "recall", "specificity", "f1", "roc_auc"]].agg(["mean", "std"])
    summary.to_csv(OUT_DIR / "summary_mean_std.csv")

    print(f"\nTotal time: {time.time()-t_start:.1f}s")
    print("\n=== Sakar-2013 independent baseline: 5-fold subject-grouped CV ===")
    print(summary.round(4))

    # Confusion matrix figure (aggregate across folds, per model)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    for ax, name in zip(axes, models):
        cm = agg_cm[name]
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                         color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Healthy", "PD"])
        ax.set_yticks([0, 1]); ax.set_yticklabels(["Healthy", "PD"])
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        ax.set_title(name)
    plt.suptitle("Aggregate confusion matrices across 5 outer folds (Sakar-2013, independent baseline)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "baseline_confusion_matrices.png", dpi=150)
    plt.close()

    # Record exact config for reproducibility
    config = {
        "random_state": RANDOM_STATE,
        "outer_splits": OUTER_SPLITS,
        "inner_splits": INNER_SPLITS,
        "feature_columns": FEATURE_COLS,
        "validation_strategy": "GroupKFold(n_splits=5) grouped by subject_id, train_data.txt only",
        "models": models,
        "param_grids": PARAM_GRIDS,
        "excluded_file": "test_data.txt (all class=1, no Healthy controls, not usable for this task)",
    }
    with open(OUT_DIR / "experiment_config.json", "w") as f:
        json.dump(config, f, indent=2)

    return df, summary


if __name__ == "__main__":
    run()
