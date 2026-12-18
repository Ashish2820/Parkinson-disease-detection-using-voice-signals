# -*- coding: utf-8 -*-
"""Configuration for the genuinely-nested PCA-SVM / SAE-SVM accuracy-
improvement experiment. Goal: can either model beat the existing
single-recording baseline (85.82% accuracy / 90.92% F1, verified against
results/final_config.json) under real nested cross-validation with inner-
fold hyperparameter tuning -- not the fixed paper-reported hyperparameters
used in the earlier experiments/paper_models_pca_svm_sae_svm/ run.
"""
import os

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(_THIS_DIR, "..", ".."))
RESULTS_DIR = os.path.join(_THIS_DIR, "results")
FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")

RANDOM_STATE = 42

# Outer/inner fold structure matches production's own convention
# (src/nested_cv.py: OUTER_SPLITS=5, INNER_SPLITS=3).
OUTER_SPLITS = 5
INNER_SPLITS = 3

SCALER = "minmax"  # matches the paper; main pipeline uses StandardScaler elsewhere

# --- PCA-SVM search space (inner-fold RandomizedSearchCV) -------------------
PCA_N_COMPONENTS_CHOICES = [100, 150, 180, 200, 230]  # paper's own swept range
PCA_SVM_PARAM_GRID = {
    "pca__n_components": PCA_N_COMPONENTS_CHOICES,
    "svm__C": [0.01, 0.1, 0.5, 1, 5, 10, 50, 100, 500, 1000],
    "svm__gamma": ["scale", "auto", 0.1, 0.01, 0.005, 0.001, 0.0001],
    "svm__kernel": ["rbf", "poly", "sigmoid"],
    "svm__degree": [2, 3],
    "svm__class_weight": [None, "balanced"],
}
PCA_SVM_N_ITER = 30

# --- SAE-SVM -----------------------------------------------------------------
# Autoencoder architecture is FIXED (not searched) -- same verified design as
# experiments/paper_models_pca_svm_sae_svm/ (5-layer funnel, 180-dim
# bottleneck, tanh, L1 sparsity). Refitting the SAE per hyperparameter
# candidate would be prohibitively expensive, and the paper doesn't report
# an architecture search either. What IS genuinely nested: a fresh SAE is
# trained per inner fold (on that inner fold's training subjects only), and
# the downstream SVM's hyperparameters are selected using that inner fold's
# held-out subjects.
SAE_ENCODER_SIZES = [512, 384, 300, 230, 180]
SAE_ACTIVATION = "tanh"
SAE_L1_COEFF = 1e-5
SAE_LEARNING_RATE = 1e-3
SAE_MAX_EPOCHS = 300
SAE_PATIENCE = 20
SAE_BATCH_SIZE = 32

SAE_SVM_PARAM_GRID = {
    "C": [0.01, 0.1, 0.5, 1, 5, 10, 50, 100, 500, 1000],
    "gamma": ["scale", "auto", 0.1, 0.01, 0.005, 0.001, 0.0001],
    "kernel": ["rbf", "poly", "sigmoid"],
    "degree": [2, 3],
    "class_weight": [None, "balanced"],
}
SAE_SVM_N_ITER = 20  # smaller budget than PCA-SVM since each inner fold's SAE fit already costs ~30-40s

# --- Reference only (verified against artifacts, not reloaded/retrained) ---
EXISTING_BASELINE_NOTE = (
    "Existing NEUROVOICE stacking ensemble (results/final_config.json, "
    "'stacking' entry): 85.82% +/- 3.79 accuracy, 90.92% +/- 2.49 F1 "
    "(recording-level, 5-fold subject-grouped nested CV). Also "
    "independently re-verified via src/nested_cv_subject_aggregation_verify.py: "
    "85.82% +/- 3.39 accuracy, 90.92% +/- 2.23 F1 (same mean, minor std "
    "difference attributable to that script fixing k=150 rather than "
    "sweeping k like production's nested_cv.py). Both candidate models in "
    "this experiment are compared against these numbers for reference only "
    "-- the existing model/artifacts are never reloaded or retrained here."
)
