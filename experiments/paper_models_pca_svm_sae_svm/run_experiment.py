# -*- coding: utf-8 -*-
"""Independent test of two paper-inspired models (PCA-SVM, SAE-SVM) from
Hoq, Uddin & Park (2021), evaluated under strict subject-wise 5-fold
GroupKFold cross-validation on the existing Sakar Parkinson's voice dataset.

Fully isolated from the production NEUROVOICE pipeline:
  - Only reads data via src.preprocessing (load_dataset/clean_dataset/
    split_features_target_groups), which have no side effects (no writes).
  - Never imports src.train_final_model, src.nested_cv, src.tuning, or any
    module that loads/writes results/*.pkl or results/final_config.json.
  - All outputs are written exclusively under experiments/
    paper_models_pca_svm_sae_svm/results/.

Run from the project root:
    python experiments/paper_models_pca_svm_sae_svm/run_experiment.py
"""
import json
import os
import sys
import time

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _THIS_DIR)
import config  # noqa: E402  (must come after sys.path insert)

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
from sklearn.model_selection import GroupKFold

from src.preprocessing import load_dataset, clean_dataset, split_features_target_groups
from src.evaluate import evaluate_predictions, get_confusion_matrix
from src.balancing import balance_with_smote

from sae import StackedAutoencoderExtractor

RANDOM_STATE = config.RANDOM_STATE


def make_svm():
    return SVC(kernel=config.SVM_KERNEL, degree=config.SVM_DEGREE,
               gamma=config.SVM_GAMMA, C=config.SVM_C,
               probability=True, random_state=RANDOM_STATE)


def run_pca_svm_fold(X_tr_raw, X_te_raw, y_tr, y_te):
    scaler = MinMaxScaler()
    X_tr = scaler.fit_transform(X_tr_raw)
    X_te = scaler.transform(X_te_raw)

    n_comp = min(config.PCA_N_COMPONENTS, X_tr.shape[0], X_tr.shape[1])
    pca = PCA(n_components=n_comp, random_state=RANDOM_STATE)
    X_tr_p = pca.fit_transform(X_tr)
    X_te_p = pca.transform(X_te)

    svm = make_svm()
    svm.fit(X_tr_p, y_tr)
    pred = svm.predict(X_te_p)
    proba = svm.predict_proba(X_te_p)[:, 1]
    metrics = evaluate_predictions(y_te, pred, y_proba=proba)
    metrics["confusion_matrix"] = get_confusion_matrix(y_te, pred).tolist()
    metrics["n_pca_components_used"] = int(n_comp)
    metrics["explained_variance_ratio_sum"] = float(pca.explained_variance_ratio_.sum())
    return metrics


def run_sae_svm_fold(X_tr_raw, X_te_raw, y_tr, y_te, verbose=False):
    scaler = MinMaxScaler()
    X_tr = scaler.fit_transform(X_tr_raw)
    X_te = scaler.transform(X_te_raw)

    sae = StackedAutoencoderExtractor(
        encoder_sizes=config.SAE_ENCODER_SIZES, activation=config.SAE_ACTIVATION,
        l1_coeff=config.SAE_L1_COEFF, lr=config.SAE_LEARNING_RATE,
        weight_decay=config.SAE_WEIGHT_DECAY, max_epochs=config.SAE_MAX_EPOCHS,
        patience=config.SAE_PATIENCE, batch_size=config.SAE_BATCH_SIZE,
        random_state=RANDOM_STATE, verbose=verbose,
    )
    sae.fit(X_tr)  # unsupervised: y is never passed to the autoencoder
    X_tr_latent = sae.transform(X_tr)
    X_te_latent = sae.transform(X_te)

    svm = make_svm()
    svm.fit(X_tr_latent, y_tr)
    pred = svm.predict(X_te_latent)
    proba = svm.predict_proba(X_te_latent)[:, 1]
    metrics = evaluate_predictions(y_te, pred, y_proba=proba)
    metrics["confusion_matrix"] = get_confusion_matrix(y_te, pred).tolist()
    metrics["sae_epochs_trained"] = int(sae.n_epochs_trained_)
    metrics["sae_best_val_recon_loss"] = float(sae.best_val_loss_)
    return metrics


def aggregate(fold_metrics_list):
    cols = ["accuracy", "precision", "recall", "specificity", "f1", "roc_auc"]
    arr = {c: np.array([m[c] for m in fold_metrics_list], dtype=float) for c in cols}
    summary = {}
    for c in cols:
        summary[f"{c}_mean"] = float(np.nanmean(arr[c]))
        summary[f"{c}_std"] = float(np.nanstd(arr[c]))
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


def run_condition(X_df, y, groups, use_smote, verbose_sae=False):
    label = "smote" if use_smote else "no_smote"
    print(f"\n=== Condition: use_smote={use_smote} ===")
    gkf = GroupKFold(n_splits=config.OUTER_SPLITS)
    pca_svm_folds, sae_svm_folds = [], []

    for fold_i, (train_idx, test_idx) in enumerate(gkf.split(X_df, y, groups)):
        t0 = time.time()
        X_tr_raw, X_te_raw = X_df.iloc[train_idx], X_df.iloc[test_idx]
        y_tr, y_te = y.iloc[train_idx].values, y.iloc[test_idx].values

        if use_smote:
            X_tr_raw, y_tr = balance_with_smote(X_tr_raw, y_tr, random_state=RANDOM_STATE)

        pca_m = run_pca_svm_fold(X_tr_raw, X_te_raw, y_tr, y_te)
        pca_m["fold"] = fold_i
        pca_svm_folds.append(pca_m)

        sae_m = run_sae_svm_fold(X_tr_raw, X_te_raw, y_tr, y_te, verbose=verbose_sae)
        sae_m["fold"] = fold_i
        sae_svm_folds.append(sae_m)

        print(f"  fold {fold_i}: PCA-SVM acc={pca_m['accuracy']:.3f} f1={pca_m['f1']:.3f} | "
              f"SAE-SVM acc={sae_m['accuracy']:.3f} f1={sae_m['f1']:.3f} "
              f"({time.time()-t0:.1f}s)")

    return {
        "label": label,
        "pca_svm_folds": pca_svm_folds,
        "sae_svm_folds": sae_svm_folds,
        "pca_svm_summary": aggregate(pca_svm_folds),
        "sae_svm_summary": aggregate(sae_svm_folds),
    }


def run():
    raw = clean_dataset(load_dataset())
    X_df, y, groups = split_features_target_groups(raw, dataset="sakar")
    print(f"Dataset: {X_df.shape[0]} recordings, {X_df.shape[1]} features, "
          f"{groups.nunique()} subjects, class balance={y.value_counts().to_dict()}")

    conditions = [False]
    if config.RUN_SMOTE_VARIANT:
        conditions.append(True)

    all_results = {}
    for use_smote in conditions:
        all_results[("smote" if use_smote else "no_smote")] = run_condition(X_df, y, groups, use_smote)

    # --- Save raw results JSON ---
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    with open(os.path.join(config.RESULTS_DIR, "raw_results.json"), "w") as f:
        json.dump(all_results, f, indent=2, default=str)

    # --- Comparison table CSV ---
    rows = []
    for cond_label, cond in all_results.items():
        for model_name in ["pca_svm", "sae_svm"]:
            s = cond[f"{model_name}_summary"]
            rows.append({
                "model": "PCA-SVM" if model_name == "pca_svm" else "SAE-SVM",
                "condition": cond_label,
                "accuracy_mean": s["accuracy_mean"], "accuracy_std": s["accuracy_std"],
                "precision_mean": s["precision_mean"], "precision_std": s["precision_std"],
                "recall_mean": s["recall_mean"], "recall_std": s["recall_std"],
                "specificity_mean": s["specificity_mean"], "specificity_std": s["specificity_std"],
                "f1_mean": s["f1_mean"], "f1_std": s["f1_std"],
                "roc_auc_mean": s["roc_auc_mean"], "roc_auc_std": s["roc_auc_std"],
            })
    comp_df = pd.DataFrame(rows)
    comp_df.to_csv(os.path.join(config.RESULTS_DIR, "comparison_table.csv"), index=False)
    print("\n=== FINAL COMPARISON (mean +/- std across 5 subject-wise outer folds) ===")
    print(comp_df.round(4).to_string(index=False))

    # --- Per-fold CSV (for transparency on fold-wise variability) ---
    fold_rows = []
    for cond_label, cond in all_results.items():
        for model_name, key in [("PCA-SVM", "pca_svm_folds"), ("SAE-SVM", "sae_svm_folds")]:
            for m in cond[key]:
                fold_rows.append({
                    "model": model_name, "condition": cond_label, "fold": m["fold"],
                    "accuracy": m["accuracy"], "precision": m["precision"], "recall": m["recall"],
                    "specificity": m["specificity"], "f1": m["f1"], "roc_auc": m["roc_auc"],
                })
    pd.DataFrame(fold_rows).to_csv(os.path.join(config.RESULTS_DIR, "fold_wise_results.csv"), index=False)

    # --- Confusion matrix plots (primary no_smote condition, fold with median accuracy) ---
    os.makedirs(config.FIGURES_DIR, exist_ok=True)
    for model_name, key in [("PCA-SVM", "pca_svm_folds"), ("SAE-SVM", "sae_svm_folds")]:
        folds = all_results["no_smote"][key]
        accs = [m["accuracy"] for m in folds]
        median_idx = int(np.argsort(accs)[len(accs) // 2])
        cm = folds[median_idx]["confusion_matrix"]
        plot_confusion(cm, f"{model_name} (fold {median_idx}, no SMOTE)",
                        os.path.join(config.FIGURES_DIR, f"confusion_matrix_{model_name.lower().replace('-', '_')}.png"))

    print(f"\nSaved: {config.RESULTS_DIR}/raw_results.json, comparison_table.csv, "
          f"fold_wise_results.csv, figures/confusion_matrix_*.png")
    print(f"\nReference only (existing baseline, different protocol, not retrained/loaded here):\n"
          f"  {config.EXISTING_BASELINE_NOTE}")
    return all_results


if __name__ == "__main__":
    run()
