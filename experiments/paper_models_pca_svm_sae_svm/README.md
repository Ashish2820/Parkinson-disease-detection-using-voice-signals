# PCA-SVM / SAE-SVM — independent replication test

Isolated experiment. Does **not** modify, retrain, or read/write anything in
the main NEUROVOICE pipeline (`src/`, `results/*.pkl`, `results/final_config.json`,
`webapp/`). All outputs live under this folder only.

Source paper: Hoq, Uddin & Park (2021), *"Vocal Feature Extraction-Based
Artificial Intelligent Model for Parkinson's Disease Detection"*, Diagnostics
11(6):1076. https://pmc.ncbi.nlm.nih.gov/articles/PMC8231105/

## Files

| File | Purpose |
|---|---|
| `config.py` | All hyperparameters, each tagged VERIFIED (confirmed in the paper) or ASSUMED (not reported — documented choice). |
| `sae.py` | `StackedAutoencoderExtractor` — a real, trained PyTorch autoencoder (encoder→decoder, MSE reconstruction + L1 sparsity penalty on the latent activations). `transform()` returns the 180-dim bottleneck. |
| `run_experiment.py` | Main script: loads data read-only via `src.preprocessing`, runs subject-wise `GroupKFold(5)`, trains/evaluates PCA-SVM and SAE-SVM per fold, saves all results here. |
| `results/raw_results.json` | Full per-fold metrics + confusion matrices, both conditions. |
| `results/comparison_table.csv` | Mean ± std across folds, PCA-SVM vs SAE-SVM, no-SMOTE vs SMOTE. |
| `results/fold_wise_results.csv` | Every fold's individual metrics (fold-wise variability). |
| `results/figures/confusion_matrix_*.png` | Confusion matrix for the median-accuracy fold (no-SMOTE condition), per model. |
| `results/run_log.txt` | Full console output of the run. |

## How to run

```
python experiments/paper_models_pca_svm_sae_svm/run_experiment.py
```
Run from the project root (`E:\Review 2 project`). Takes roughly 7-8 minutes
(SAE training dominates; PCA-SVM folds are near-instant).

## Methodology

**Dataset**: the project's existing Sakar dataset (`data/pd_speech_features.csv`),
loaded via `src.preprocessing.load_dataset`/`clean_dataset`/
`split_features_target_groups` — the same read-only helpers the main
pipeline uses, not reinvented. Verified: 756 recordings, 252 subjects, 3
recordings/subject, 753 features, class balance 564 PD-recordings (188
subjects) / 192 healthy-recordings (64 subjects) — matches the paper's
Table 1 subject counts exactly.

**Validation protocol (deliberately stricter than the paper)**:
subject-wise `GroupKFold(n_splits=5)` — no recording from the same subject
ever appears in both the train and test side of a fold. This mirrors the
main NEUROVOICE project's own outer-fold convention
(`src/nested_cv.py`, `OUTER_SPLITS = 5`). No inner-fold hyperparameter
search is run, because both models use fixed, paper-reported
hyperparameters rather than tuned ones.

**Preprocessing**: `MinMaxScaler` fit on the training fold only, applied to
both train and test (matches the paper's reported min-max normalization;
deliberately different from the main pipeline's `StandardScaler`, to stay
faithful to the paper being replicated). PCA and the SAE are likewise fit on
the training fold only.

**SMOTE**: run as a secondary condition only (`config.RUN_SMOTE_VARIANT`),
fit strictly on the training partition *after* the subject-wise split, never
touching the test fold.

### Model 1: PCA-SVM
- `MinMaxScaler` → `PCA(n_components=200)` → `SVC(kernel="poly", degree=2, gamma=10, C=1, probability=True)`.
- 200 components, degree-2 poly kernel, gamma=10, C=1 are all stated
  explicitly in the paper (Table 4 for PCA components; methodology text for
  the SVM triple).
- In every fold, 200 components explain ~98.7–98.9% of variance — consistent
  with the paper's claimed 98.8–99%, i.e. this implementation is behaving
  the way the paper describes, not just using the same number by coincidence.

### Model 2: SAE-SVM
- `MinMaxScaler` → `StackedAutoencoderExtractor` (5 dense encoder layers,
  tanh activation, L1 penalty on latent activations, 180-dim bottleneck,
  Adam/MSE, batch size 32, trained **unsupervised** — `y` is never passed to
  the autoencoder) → the 180 latent features → the same
  `SVC(kernel="poly", degree=2, gamma=10, C=1)`.
- This is a genuinely trained autoencoder: it minimizes reconstruction loss
  on the training fold, and the SVM sees only its bottleneck activations,
  never the raw 753 features. It is not a relabeled plain SVM.
- Early stopping on a validation slice carved out of the training fold only
  (15% holdout), same convention as `src/torch_ann.py`.

## Differences from the published paper (do not assume exact reproduction)

| Aspect | Paper | This experiment | Why |
|---|---|---|---|
| Outer validation | Single 70/30 subject-wise split | Subject-wise `GroupKFold(5)` | Stricter, matches this project's own standard, avoids relying on one lucky/unlucky split |
| Hyperparameter selection | 10-fold CV (not confirmed subject-grouped) | None — fixed values taken directly from the paper | We are *testing* the paper's reported configuration, not re-deriving it |
| Scaling | Min-max [0,1] | Min-max [0,1] (fit per fold, train only) | Matches paper |
| PCA components | 200 (swept 100–230, Table 4) | 200 (fixed) | Matches paper's best-reported setting |
| SVM kernel/params | poly, degree 2, gamma 10, C 1 | identical | Matches paper; applied to both models since the paper's own Discussion reuses "polynomial SVM" for the SAE features without re-stating separate params |
| SAE depth / latent size | 5 encoding layers, 180-dim bottleneck, tanh, L1 | identical | Matches paper |
| SAE per-layer widths | **not reported** | 753→512→384→300→230→180 funnel | Assumption — paper gives no layer sizes |
| SAE epochs / LR / L1 coefficient | **not reported** | early-stopped (max 300, patience 20), lr=1e-3, L1=1e-5 | Assumption — paper gives no training schedule |
| SAE supervised fine-tuning | mentioned as an *optional* step, not confirmed used for headline numbers | **not performed** (reconstruction-only, unsupervised) | Paper doesn't confirm it was used; we don't claim a capability we can't verify |
| Precision/recall | not reported separately | reported | This experiment reports the full metric set the project's own evaluation discipline requires |

**Conclusion on reproducibility**: the paper's own validation procedure is
less strict than what is used here (a single split vs. subject-wise 5-fold
grouped CV; tuning procedure not clearly grouped), and several SAE training
details are not published. This experiment therefore does **not** claim to
be an exact reproduction — it is an independent, honest test of the paper's
*described approach*, under a validation protocol consistent with this
project's own standards. Results obtained here are not directly comparable
to the paper's reported numbers, and are also not directly comparable to the
existing NEUROVOICE stacking ensemble's 85.82% (nested CV with inner-fold
tuning) — see `config.EXISTING_BASELINE_NOTE`. All three numbers are
produced under different protocols and are shown side-by-side for context
only, never as a like-for-like ranking.

## Results (actual, from the completed run)

Mean ± std across 5 subject-wise outer `GroupKFold` folds. 755 recordings
(after the project's standard `clean_dataset` dedup/NaN-drop), 252 subjects,
753 raw features.

| Model | Condition | Accuracy | Precision | Recall/Sens. | Specificity | F1 | ROC-AUC |
|---|---|---|---|---|---|---|---|
| PCA-SVM | no SMOTE | 77.77% ± 4.79 | 82.69% ± 6.35 | 89.24% ± 2.37 | 46.01% ± 15.66 | 85.67% ± 3.16 | 0.773 ± 0.085 |
| SAE-SVM | no SMOTE | 76.81% ± 3.53 | 84.25% ± 6.57 | 85.61% ± 4.08 | 53.62% ± 17.12 | 84.62% ± 2.13 | 0.787 ± 0.069 |
| PCA-SVM | SMOTE | 77.12% ± 4.96 | 83.30% ± 6.72 | 87.34% ± 3.83 | 49.23% ± 17.05 | 85.03% ± 3.30 | 0.749 ± 0.101 |
| SAE-SVM | SMOTE | 77.20% ± 6.63 | 84.33% ± 6.65 | 85.41% ± 5.12 | 55.08% ± 14.03 | 84.71% ± 4.74 | 0.791 ± 0.098 |

Per-fold numbers (fold-wise variability) are in `results/fold_wise_results.csv`;
full detail including confusion matrices per fold in `results/raw_results.json`.

**Paper's reported numbers, for context only (single 70/30 split, not
subject-grouped `GroupKFold`, not directly comparable)**: PCA-SVM 88.9%
accuracy / 92.8% F1, 89.4% / 91.0% F1 with SMOTE; SAE-SVM 93.5% accuracy /
95.1% F1, 94.4% / 96.4% F1 with SMOTE.

### Reading these results honestly

- Neither model comes close to the paper's reported numbers once evaluated
  under strict subject-wise 5-fold cross-validation. The ~11-16 point gap is
  consistent with this project's own repeated finding (see the main
  project's Oxford-dataset and Sakar-dataset leakage demonstrations) that a
  single non-grouped or loosely-grouped split tends to substantially inflate
  apparent accuracy relative to honest subject-wise CV.
- SAE-SVM does **not** clearly beat PCA-SVM here — accuracy is a toss-up
  (slightly lower for SAE-SVM without SMOTE, roughly tied with SMOTE), while
  SAE-SVM is consistently a few points better on specificity and ROC-AUC.
  This is the opposite of the paper's own finding (SAE-SVM clearly ahead of
  PCA-SVM by ~4-5 points there).
- Both models are well below the existing NEUROVOICE stacking ensemble's
  85.82% nested-CV accuracy — though again, different protocol (no inner
  hyperparameter tuning here; both paper models use fixed hyperparameters by
  design, since the point was to test the paper's reported configuration,
  not to re-optimize it).
- SMOTE made close to no difference to either model under this stricter
  validation — unlike the paper, where SMOTE improved both.
- Specificity remains the weak point for both models (46-55%), echoing the
  main project's own long-standing specificity weakness.

### Verdict

No credible improvement. Both paper-inspired models underperform the
existing deployed model by a wide margin once subject leakage is properly
controlled for, and neither reproduces the paper's own internal ranking
(SAE-SVM > PCA-SVM). This is a negative, informative result, not a
reproduction failure on our end — the PCA-SVM component is behaving exactly
as the paper describes (200 components still explain ~98.7-98.9% of
variance, matching the paper's own claim), so the gap is attributable to
validation protocol strictness and/or to SAE details the paper does not
report, not to an implementation bug.

Recommendation: **stop here**. Do not integrate. This result does not
justify further investment in either architecture for this project.
