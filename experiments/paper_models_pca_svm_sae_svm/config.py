# -*- coding: utf-8 -*-
"""Configuration for the PCA-SVM / SAE-SVM paper-replication experiment.

Source paper: Hoq, Uddin & Park (2021), "Vocal Feature Extraction-Based
Artificial Intelligent Model for Parkinson's Disease Detection", Diagnostics
11(6):1076. https://pmc.ncbi.nlm.nih.gov/articles/PMC8231105/

Every value below is tagged VERIFIED (confirmed in the paper's text/tables)
or ASSUMED (not stated in the paper; a documented, reasonable choice made to
make the model runnable). See README.md "Differences from the published
paper" section for the full discussion.
"""
import os

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(_THIS_DIR, "..", ".."))
RESULTS_DIR = os.path.join(_THIS_DIR, "results")
FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")

RANDOM_STATE = 42

# --- Outer evaluation protocol --------------------------------------------
# VERIFIED: paper uses a single 70/30 subject-wise split ("no subject
# occurring in the test or train data simultaneously") plus separate 10-fold
# CV for hyperparameter selection, with no statement that those 10 folds
# were themselves subject-grouped.
# DELIBERATE DEVIATION (per user instruction, stricter than the paper):
# a single subject-wise GroupKFold with 5 outer folds, consistent with the
# existing NEUROVOICE project's own evaluation convention
# (src/nested_cv.py: OUTER_SPLITS = 5, RANDOM_STATE = 42). No inner-fold
# hyperparameter search is performed here because both models use fixed,
# paper-reported hyperparameters rather than tuned ones -- so there is
# nothing to tune inside an inner fold.
OUTER_SPLITS = 5

# --- Shared preprocessing --------------------------------------------------
# VERIFIED: paper performs min-max normalization to [0, 1] (differs from the
# main NEUROVOICE pipeline's StandardScaler -- deliberately kept as MinMax
# here to stay faithful to the paper being replicated).
SCALER = "minmax"

# --- PCA-SVM ----------------------------------------------------------------
# VERIFIED: Table 4 sweeps {100, 150, 180, 200, 230} components; 200 performs
# best and is used for the paper's headline PCA-SVM number (acc 0.889).
PCA_N_COMPONENTS = 200

# --- SVM (shared config, applied to both PCA-SVM and SAE-SVM) -------------
# VERIFIED (stated explicitly in the paper's methodology/discussion):
# degree-2 polynomial kernel, gamma=10, C=1, hyperparameters chosen via
# 10-fold CV.
# ASSUMPTION: the paper states the polynomial kernel/gamma/C triple once and
# the Discussion explicitly reuses "polynomial SVM" for the SAE features;
# it is not independently re-stated for PCA-SVM. We apply the same fixed
# triple to both models, as the paper's own text implies, rather than
# re-tuning per model (which the paper's own CV-based selection logically
# would have produced the same fixed values for, since both are reported as
# using "a polynomial SVM").
SVM_KERNEL = "poly"
SVM_DEGREE = 2
SVM_GAMMA = 10
SVM_C = 1

# --- Stacked Autoencoder (SAE) ---------------------------------------------
# VERIFIED: five dense encoding layers, tanh activation, L1 regularization,
# latent/bottleneck size of 180 (best of {out of several tested in Table 5}).
# Adam optimizer, MSE reconstruction loss, batch size 32. Trained
# unsupervised (reconstruction only) -- the paper mentions label-based
# fine-tuning as an available *option* but does not confirm it was used for
# the headline numbers, so we do NOT perform supervised fine-tuning here.
SAE_LATENT_DIM = 180
SAE_ACTIVATION = "tanh"
SAE_OPTIMIZER = "adam"
SAE_LOSS = "mse"
SAE_BATCH_SIZE = 32

# ASSUMPTION: per-layer neuron counts, number of epochs, learning rate, and
# the L1 sparsity coefficient are NOT reported in the paper. Chosen as a
# smooth 5-layer funnel from the ~753 raw features down to the 180-dim
# bottleneck, with early stopping on a held-out slice of the training fold
# (carved from training data only, consistent with the rest of this
# project's early-stopping convention in src/torch_ann.py).
SAE_ENCODER_SIZES = [512, 384, 300, 230, 180]  # last entry IS the latent layer
SAE_L1_COEFF = 1e-5
SAE_LEARNING_RATE = 1e-3
SAE_MAX_EPOCHS = 300
SAE_PATIENCE = 20
SAE_WEIGHT_DECAY = 0.0

# --- Optional secondary condition: SMOTE -----------------------------------
# VERIFIED: paper reports a separate SMOTE-balanced variant for both models
# (PCA-SVM 0.894 / SAE-SVM 0.944). Per user instruction, SMOTE -- if used --
# must be fit only on the training partition, only after the subject-wise
# split. Both the no-SMOTE (primary, directly matches the paper's headline
# table) and SMOTE (secondary) conditions are run; results are reported and
# labeled separately.
RUN_SMOTE_VARIANT = True

# --- Reference only (NOT used in any computation) --------------------------
# Existing deployed NEUROVOICE stacking ensemble, read from
# results/final_config.json at report time (never loaded/retrained here).
# Different validation protocol (5-fold nested CV with inner hyperparameter
# tuning) -- shown purely as a labeled, non-comparable reference point.
EXISTING_BASELINE_NOTE = (
    "Existing NEUROVOICE stacking ensemble: 85.82% accuracy / 90.92% F1 "
    "(5-fold subject-grouped NESTED cross-validation, i.e. with inner-fold "
    "hyperparameter tuning). Not directly comparable to the numbers in this "
    "experiment, which use a single level of 5-fold subject-grouped "
    "cross-validation with fixed, paper-reported hyperparameters (no "
    "tuning). Shown for reference only."
)
