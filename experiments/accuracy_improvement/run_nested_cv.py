# -*- coding: utf-8 -*-
"""Genuinely nested 5-fold (outer) / 3-fold (inner) subject-grouped cross-
validation of PCA-SVM and SAE-SVM, testing whether either can beat the
existing single-recording baseline (85.82% accuracy / 90.92% F1).

Fully isolated: only reads via src.preprocessing (verified no write side
effects). Never imports src.train_final_model / src.nested_cv / src.tuning
in any way that writes results/*.pkl or results/final_config.json. All
outputs are written exclusively under experiments/accuracy_improvement/.

Pass --smoke to run only outer fold 0 (for a cheap correctness check before
the full 5-fold run).
"""
import argparse
import json
import os
import sys
import time

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _THIS_DIR)
import config  # noqa: E402

sys.path.insert(0, config.PROJECT_ROOT)
os.chdir(config.PROJECT_ROOT)

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GroupKFold, RandomizedSearchCV, ParameterSampler

from src.preprocessing import load_dataset, clean_dataset, split_features_target_groups
from src.evaluate import evaluate_predictions, get_confusion_matrix

from sae import StackedAutoencoderExtractor

RANDOM_STATE = config.RANDOM_STATE
METRIC_COLS = ["accuracy", "precision", "recall", "specificity", "f1", "roc_auc"]


def assert_no_subject_leak(groups_a, groups_b, context=""):
    overlap = set(np.asarray(groups_a)) & set(np.asarray(groups_b))
    assert len(overlap) == 0, f"SUBJECT LEAK detected ({context}): {len(overlap)} subjects in both partitions: {sorted(overlap)[:5]}..."


def run_pca_svm_outer_fold(X_tr_raw, X_te_raw, y_tr, y_te, groups_tr, fold_i):
    pipe = Pipeline([
        ("scaler", MinMaxScaler()),
        ("pca", PCA(random_state=RANDOM_STATE)),
        ("svm", SVC(probability=True, random_state=RANDOM_STATE)),
    ])
    inner_cv = list(GroupKFold(n_splits=config.INNER_SPLITS).split(X_tr_raw, y_tr, groups_tr))
    for inner_i, (itr, iva) in enumerate(inner_cv):
        assert_no_subject_leak(groups_tr.values[itr], groups_tr.values[iva],
                                context=f"outer fold {fold_i}, PCA-SVM inner fold {inner_i}")

    max_pca = min(X_tr_raw.shape[0], X_tr_raw.shape[1])
    grid = dict(config.PCA_SVM_PARAM_GRID)
    grid["pca__n_components"] = [c for c in grid["pca__n_components"] if c <= max_pca]

    search = RandomizedSearchCV(pipe, param_distributions=grid, n_iter=config.PCA_SVM_N_ITER,
                                 cv=inner_cv, scoring="f1", random_state=RANDOM_STATE, n_jobs=1)
    search.fit(X_tr_raw, y_tr)

    pred = search.predict(X_te_raw)
    proba = search.predict_proba(X_te_raw)[:, 1]
    metrics = evaluate_predictions(y_te, pred, y_proba=proba)
    metrics["confusion_matrix"] = get_confusion_matrix(y_te, pred).tolist()
    metrics["best_params"] = {k: v for k, v in search.best_params_.items()}
    return metrics


def _fit_sae_svm_on(X_tr_raw, y_tr, X_eval_raw, svm_params):
    """Fit MinMaxScaler + SAE (unsupervised) + SVC(**svm_params) on X_tr_raw/y_tr
    only, then transform+predict on X_eval_raw. Returns (pred, proba)."""
    scaler = MinMaxScaler()
    X_tr = scaler.fit_transform(X_tr_raw)
    X_eval = scaler.transform(X_eval_raw)

    sae = StackedAutoencoderExtractor(
        encoder_sizes=config.SAE_ENCODER_SIZES, activation=config.SAE_ACTIVATION,
        l1_coeff=config.SAE_L1_COEFF, lr=config.SAE_LEARNING_RATE,
        max_epochs=config.SAE_MAX_EPOCHS, patience=config.SAE_PATIENCE,
        batch_size=config.SAE_BATCH_SIZE, random_state=RANDOM_STATE, verbose=False,
    )
    sae.fit(X_tr)
    X_tr_latent = sae.transform(X_tr)
    X_eval_latent = sae.transform(X_eval)

    svm = SVC(probability=True, random_state=RANDOM_STATE, **svm_params)
    svm.fit(X_tr_latent, y_tr)
    pred = svm.predict(X_eval_latent)
    proba = svm.predict_proba(X_eval_latent)[:, 1]
    return pred, proba, sae.n_epochs_trained_


def run_sae_svm_outer_fold(X_tr_raw, X_te_raw, y_tr, y_te, groups_tr, fold_i, n_iter):
    inner_cv = list(GroupKFold(n_splits=config.INNER_SPLITS).split(X_tr_raw, y_tr, groups_tr))
    for inner_i, (itr, iva) in enumerate(inner_cv):
        assert_no_subject_leak(groups_tr.values[itr], groups_tr.values[iva],
                                context=f"outer fold {fold_i}, SAE-SVM inner fold {inner_i}")

    candidates = list(ParameterSampler(config.SAE_SVM_PARAM_GRID, n_iter=n_iter, random_state=RANDOM_STATE))
    candidate_scores = np.zeros(len(candidates))
    candidate_counts = np.zeros(len(candidates))

    for inner_i, (itr, iva) in enumerate(inner_cv):
        X_itr_raw = X_tr_raw.iloc[itr]
        X_iva_raw = X_tr_raw.iloc[iva]
        y_itr = y_tr.iloc[itr] if hasattr(y_tr, "iloc") else y_tr[itr]
        y_iva = y_tr.iloc[iva] if hasattr(y_tr, "iloc") else y_tr[iva]

        scaler = MinMaxScaler()
        X_itr = scaler.fit_transform(X_itr_raw)
        X_iva = scaler.transform(X_iva_raw)
        sae = StackedAutoencoderExtractor(
            encoder_sizes=config.SAE_ENCODER_SIZES, activation=config.SAE_ACTIVATION,
            l1_coeff=config.SAE_L1_COEFF, lr=config.SAE_LEARNING_RATE,
            max_epochs=config.SAE_MAX_EPOCHS, patience=config.SAE_PATIENCE,
            batch_size=config.SAE_BATCH_SIZE, random_state=RANDOM_STATE, verbose=False,
        )
        sae.fit(X_itr)
        X_itr_latent = sae.transform(X_itr)
        X_iva_latent = sae.transform(X_iva)

        for c_i, params in enumerate(candidates):
            svm = SVC(probability=False, random_state=RANDOM_STATE, **params)
            svm.fit(X_itr_latent, y_itr)
            pred = svm.predict(X_iva_latent)
            from sklearn.metrics import f1_score
            score = f1_score(y_iva, pred, zero_division=0)
            candidate_scores[c_i] += score
            candidate_counts[c_i] += 1

    mean_scores = candidate_scores / np.maximum(candidate_counts, 1)
    best_idx = int(np.argmax(mean_scores))
    best_params = candidates[best_idx]

    pred, proba, n_epochs = _fit_sae_svm_on(X_tr_raw, y_tr, X_te_raw, best_params)
    metrics = evaluate_predictions(y_te, pred, y_proba=proba)
    metrics["confusion_matrix"] = get_confusion_matrix(y_te, pred).tolist()
    metrics["best_params"] = best_params
    metrics["best_inner_f1"] = float(mean_scores[best_idx])
    metrics["final_sae_epochs_trained"] = n_epochs
    return metrics


def aggregate(fold_metrics_list):
    summary = {}
    for c in METRIC_COLS:
        vals = np.array([m[c] for m in fold_metrics_list], dtype=float)
        summary[f"{c}_mean"] = float(np.nanmean(vals))
        summary[f"{c}_std"] = float(np.nanstd(vals))
    return summary


def plot_confusion(cm, title, out_path):
    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=(4, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["Healthy (0)", "PD (1)"])
    ax.set_yticklabels(["Healthy (0)", "PD (1)"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title(title)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                     color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run(smoke=False):
    raw = clean_dataset(load_dataset())
    X_df, y, groups = split_features_target_groups(raw, dataset="sakar")
    print(f"Dataset: {X_df.shape[0]} recordings, {X_df.shape[1]} features, "
          f"{groups.nunique()} subjects, class balance={y.value_counts().to_dict()}")

    outer_cv = GroupKFold(n_splits=config.OUTER_SPLITS)
    splits = list(outer_cv.split(X_df, y, groups))
    if smoke:
        splits = splits[:1]
        print(f"[SMOKE TEST] running outer fold 0 only, reduced SAE-SVM n_iter")

    pca_fold_metrics, sae_fold_metrics = [], []

    for fold_i, (train_idx, test_idx) in enumerate(splits):
        t0 = time.time()
        groups_tr, groups_te = groups.iloc[train_idx], groups.iloc[test_idx]
        assert_no_subject_leak(groups_tr.values, groups_te.values, context=f"outer fold {fold_i}")

        y_tr, y_te = y.iloc[train_idx], y.iloc[test_idx]
        X_tr_raw, X_te_raw = X_df.iloc[train_idx], X_df.iloc[test_idx]

        pca_m = run_pca_svm_outer_fold(X_tr_raw, X_te_raw, y_tr.values, y_te.values, groups_tr, fold_i)
        pca_m["fold"] = fold_i
        pca_fold_metrics.append(pca_m)
        print(f"  fold {fold_i} PCA-SVM: acc={pca_m['accuracy']:.3f} f1={pca_m['f1']:.3f} "
              f"spec={pca_m['specificity']:.3f} best_params={pca_m['best_params']} ({time.time()-t0:.1f}s)")

        t1 = time.time()
        sae_n_iter = 3 if smoke else config.SAE_SVM_N_ITER
        sae_m = run_sae_svm_outer_fold(X_tr_raw, X_te_raw, y_tr, y_te.values, groups_tr, fold_i, sae_n_iter)
        sae_m["fold"] = fold_i
        sae_fold_metrics.append(sae_m)
        print(f"  fold {fold_i} SAE-SVM: acc={sae_m['accuracy']:.3f} f1={sae_m['f1']:.3f} "
              f"spec={sae_m['specificity']:.3f} best_params={sae_m['best_params']} ({time.time()-t1:.1f}s)")

        print(f"  fold {fold_i} total: {time.time()-t0:.1f}s")

    if smoke:
        print("\n[SMOKE TEST COMPLETE] -- no summary aggregation (single fold only)")
        return {"pca_svm_folds": pca_fold_metrics, "sae_svm_folds": sae_fold_metrics}

    pca_summary = aggregate(pca_fold_metrics)
    sae_summary = aggregate(sae_fold_metrics)

    print("\n=== PCA-SVM: mean +/- std across 5 outer folds ===")
    for c in METRIC_COLS:
        print(f"  {c}: {pca_summary[f'{c}_mean']:.4f} +/- {pca_summary[f'{c}_std']:.4f}")
    print("\n=== SAE-SVM: mean +/- std across 5 outer folds ===")
    for c in METRIC_COLS:
        print(f"  {c}: {sae_summary[f'{c}_mean']:.4f} +/- {sae_summary[f'{c}_std']:.4f}")
    print(f"\nReference only: {config.EXISTING_BASELINE_NOTE}")

    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    with open(os.path.join(config.RESULTS_DIR, "raw_results.json"), "w") as f:
        json.dump({
            "pca_svm_folds": pca_fold_metrics, "sae_svm_folds": sae_fold_metrics,
            "pca_svm_summary": pca_summary, "sae_svm_summary": sae_summary,
        }, f, indent=2, default=str)

    rows = []
    for model_name, summary in [("PCA-SVM", pca_summary), ("SAE-SVM", sae_summary)]:
        row = {"model": model_name}
        for c in METRIC_COLS:
            row[f"{c}_mean"] = summary[f"{c}_mean"]
            row[f"{c}_std"] = summary[f"{c}_std"]
        rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(config.RESULTS_DIR, "comparison_table.csv"), index=False)

    fold_rows = []
    for model_name, folds in [("PCA-SVM", pca_fold_metrics), ("SAE-SVM", sae_fold_metrics)]:
        for m in folds:
            fold_rows.append({"model": model_name, "fold": m["fold"],
                               **{c: m[c] for c in METRIC_COLS}})
    pd.DataFrame(fold_rows).to_csv(os.path.join(config.RESULTS_DIR, "fold_wise_results.csv"), index=False)

    os.makedirs(config.FIGURES_DIR, exist_ok=True)
    for model_name, folds in [("PCA-SVM", pca_fold_metrics), ("SAE-SVM", sae_fold_metrics)]:
        accs = [m["accuracy"] for m in folds]
        median_idx = int(np.argsort(accs)[len(accs) // 2])
        plot_confusion(folds[median_idx]["confusion_matrix"], f"{model_name} (fold {median_idx})",
                        os.path.join(config.FIGURES_DIR, f"confusion_matrix_{model_name.lower().replace('-', '_')}.png"))

    print(f"\nSaved: {config.RESULTS_DIR}/raw_results.json, comparison_table.csv, "
          f"fold_wise_results.csv, figures/confusion_matrix_*.png")
    return {"pca_svm_summary": pca_summary, "sae_svm_summary": sae_summary}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Run outer fold 0 only, reduced SAE-SVM budget")
    args = parser.parse_args()
    run(smoke=args.smoke)
