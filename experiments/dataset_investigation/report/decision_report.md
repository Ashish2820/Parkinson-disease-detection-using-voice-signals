# Dataset Investigation Report

**Dataset investigated:** Parkinson Speech Dataset with Multiple Types of Sound Recordings (Sakar et al., 2013) — UCI ID 301
**Investigation scope:** Isolated preliminary assessment only. No existing NEUROVOICE code, model, or production file was modified, retrained, or overwritten. This report and all supporting artifacts live under `experiments/dataset_investigation/`.
**Date:** 2026-10-18
**Status:** Investigation complete. Awaiting decision before any integration work.

---

## 1. Dataset Profile

| Property | Value |
|---|---|
| Name | Parkinson Speech Dataset with Multiple Types of Sound Recordings |
| Source | Sakar, B.E., Isenkul, M.E., Sakar, C.O., Sertbas, A., Gurgen, F., Delil, S., Apaydin, H., Kursun, O. (2013). UCI ML Repository, ID 301 |
| Already referenced in project | **Yes** — Reference #9 in the existing Review-2 bibliography. This is the earlier, smaller companion dataset from the same research group as the main 756-recording Sakar dataset already in use. |
| File format | Plain-text CSV, no header row, **no raw audio** — pre-extracted numerical features only |
| Files | `train_data.txt` (1,040 rows × 29 cols), `test_data.txt` (168 rows × 28 cols) |
| Raw audio present? | No |

**Train set:** 1,040 recordings from **40 subjects** (20 PD + 20 Healthy), **26 recordings per subject**. Perfectly balanced at both the recording level (520/520) and subject level (20/20).

**Test set:** 168 recordings from **28 subjects**, **6 recordings per subject**. **Every single row is class = PD (1).** There are no Healthy controls in this file — the original paper used it for a separate sound-type-consistency analysis, not a healthy-vs-PD holdout. **It cannot be used for classification evaluation and was excluded from the baseline experiment.**

Subject IDs 1–40 (train) and 1–28 (test) numerically overlap but are **separate local ID schemes for two different cohorts** — there is no reliable way to recover a shared global identity linking the two files, and none was assumed.

### Columns

| Column(s) | Meaning |
|---|---|
| `subject_id` | Participant identifier, local to each file |
| 26 feature columns | Jitter (5 measures), Shimmer (6 measures), AC/NTH/HTN harmonicity (3), pitch (5: median/mean/std/min/max), pulse (4: count, periods, mean/std period), voicing (3: unvoiced-frame fraction, voice breaks, degree of voice breaks) |
| `UPDRS` | Unified Parkinson's Disease Rating Scale motor score (train only — severity metadata, not used as a classification target here) |
| `class` | Target label: 0 = Healthy, 1 = PD |

Column names/order are not shipped in a separate `.names` file in the UCI download (the archive contains only the two data files); the above layout is the standard, well-documented structure from the original paper and is consistent with every value range observed in the data.

Full machine-readable profile: `experiments/dataset_investigation/profile/dataset_profile.json`

---

## 2. Data Quality Findings

| Check | Train | Test |
|---|---|---|
| Missing values | 0 | 0 |
| Duplicate rows | 0 | 1 |
| Negative values in feature columns | 0 | 0 |
| Zero-variance columns | 0 | 0 |
| Infinite values | 0 | 0 |
| Label consistent within each subject | **Yes** (verified directly, not assumed) | — |

No material data-quality issues. The one duplicate row in `test_data.txt` is irrelevant since that file isn't used in the baseline (see §1).

**Class distribution figure:** `experiments/dataset_investigation/figures/class_distribution.png`
**Recordings-per-subject figure:** `experiments/dataset_investigation/figures/recordings_per_subject.png`

---

## 3. Leakage Risk Assessment (Phase 2)

- **26 recordings per subject** in the train set — a *much* higher repetition rate than the main NEUROVOICE dataset (3/subject) or Oxford (6–7/subject). This makes subject-grouped splitting even more critical here than elsewhere in the project; it was used throughout.
- Labels are assigned at the **subject level** and are perfectly consistent across every recording for that subject (verified, not assumed) — confirming labels reflect diagnosis, not a per-recording artifact.
- No column directly reveals the label or identity to the model (feature columns are genuine acoustic measures).
- 20 PD + 20 Healthy subjects is enough for 5-fold GroupKFold (4 subjects/class/fold on average), though this is a small subject count — fold-to-fold variance in the baseline results below is correspondingly wide (±7–14 points).

**Quantified leakage risk** (diagnostic only — same fixed, untuned Logistic Regression model used for both conditions, only the split strategy differs):

| Split strategy | Accuracy |
|---|---|
| Naive (recording-level random, subject leakage allowed) | 62.1% ± 3.0% |
| Subject-grouped (honest) | 56.7% ± 7.4% |
| **Apparent inflation from skipping subject-grouping** | **+5.4 points** |

This confirms the same leakage mechanism documented elsewhere in this project (Oxford dataset: ~16-point inflation; this dataset: ~5-point inflation) — smaller in magnitude here, but measurable and in the same direction. Full numbers: `experiments/dataset_investigation/baseline_results/leakage_diagnostic.json`.

**Conclusion: the dataset is structurally appropriate for healthy-vs-PD classification** (balanced classes, consistent labels, enough subjects for grouped CV), **provided test_data.txt is excluded** and subject-grouping is always used.

---

## 4. Independent Baseline Experiment (Phase 3)

**Pipeline:** Completely separate from NEUROVOICE's production code (no `src/` imports). StandardScaler and RandomizedSearchCV hyperparameter search refit inside every outer training fold only. 5-fold outer GroupKFold (grouped by `subject_id`), 3-fold inner GroupKFold for tuning. Models: Logistic Regression, SVM, Random Forest, GradientBoosting — simple baselines, no stacking, no optimization beyond a modest in-fold search. `test_data.txt` excluded (§1).

### Fold-by-fold composition (every fold, every model)

| Fold | Train subjects / recordings | Test subjects / recordings | Test class balance |
|---|---|---|---|
| 1 | 32 / 832 | 8 / 208 | 104 PD / 104 Healthy |
| 2 | 32 / 832 | 8 / 208 | 104 PD / 104 Healthy |
| 3 | 32 / 832 | 8 / 208 | 104 PD / 104 Healthy |
| 4 | 32 / 832 | 8 / 208 | 104 PD / 104 Healthy |
| 5 | 32 / 832 | 8 / 208 | 104 PD / 104 Healthy |

(GroupKFold with exactly 40 single-recording-count-matched subjects split very evenly here — a convenient property of this specific dataset's balanced design.)

### Mean ± std across 5 outer folds

| Model | Accuracy | Precision | Recall | Specificity | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| Logistic Regression | 57.0% ± 7.4% | 57.8% ± 7.7% | 55.4% ± 14.0% | 58.7% ± 16.3% | 55.8% ± 8.9% | 61.2% ± 11.4% |
| SVM | 57.1% ± 7.1% | 57.4% ± 7.2% | 61.5% ± 13.1% | 52.7% ± 18.9% | 58.6% ± 7.3% | 61.1% ± 8.3% |
| Random Forest | 55.1% ± 7.3% | 55.7% ± 7.4% | 53.1% ± 7.6% | 57.1% ± 12.2% | 54.2% ± 6.7% | 55.6% ± 12.6% |
| GradientBoosting | 52.2% ± 7.9% | 52.5% ± 8.4% | 46.0% ± 9.7% | 58.5% ± 9.3% | 48.9% ± 8.8% | 56.0% ± 11.3% |

Full per-fold results: `experiments/dataset_investigation/baseline_results/fold_results.csv`
Summary table: `experiments/dataset_investigation/baseline_results/summary_mean_std.csv`
Confusion matrices (all 4 models, aggregated across folds): `experiments/dataset_investigation/figures/baseline_confusion_matrices.png`
Exact config (seeds, feature columns, grids, validation strategy): `experiments/dataset_investigation/baseline_results/experiment_config.json`

**This is a measured result, not an assumption, and it was not optimized toward a higher number** (per the task instructions). The honest signal here is weak — the best model (SVM/Logistic Regression, statistically tied) reaches only ~57% accuracy, ROC-AUC ~0.61, against a 50% chance baseline for this perfectly balanced task. This should be read at face value, not explained away.

---

## 5. Comparison with the Main NEUROVOICE (Sakar) Dataset

| Property | Main Sakar dataset (in production) | Sakar-2013 (this investigation) |
|---|---|---|
| Recordings | 756 | 1,040 (train only; test unusable) |
| Subjects | 252 | 40 |
| Class balance | 188 PD / 64 Healthy (74.6%/25.4%, imbalanced) | 20 PD / 20 Healthy (50%/50%, balanced) |
| Recordings/subject | 3 | 26 |
| Features | 753 (MFCCs, TQWT wavelet decompositions, jitter, shimmer, harmonicity, RPDE, DFA, PPE) | 26 (jitter, shimmer, harmonicity, pitch, pulse, voicing only — no MFCC/wavelet features) |
| Feature-space compatible with existing model? | — | **No.** No meaningful overlap to align on beyond a handful of jitter/shimmer/HNR concepts; the existing stacking model's mRMR-selected top features are almost entirely MFCC/TQWT-derived, which don't exist in this dataset at all. |
| Honest subject-grouped accuracy | 85.8% ± 3.79% (stacking ensemble) | 57.1% ± 7.1% (best single model, no ensembling attempted) |
| Leakage inflation if ungrouped | Established via Oxford comparison: ~16 points | Measured directly here: ~5 points |
| Recording protocol | Studio-style, multiple sound types | Multiple sound types, different population/equipment, per original paper |

**Research value:** Genuinely useful as a *third* independent demonstration that this project's subject-grouped, nested-CV methodology surfaces honest (sometimes uncomfortable) numbers rather than flattering ones — directly reinforcing the project's existing "report honestly" narrative, using a dataset already cited in the bibliography. It is not a source of additional training signal for the existing model.

**Limitation on interpretation:** With only 40 subjects, fold-to-fold variance is wide (±7–14 points on most metrics). The weak baseline signal could reflect (a) a genuinely harder population/protocol, (b) the small subject count limiting what any model can learn, or (c) the deliberately minimal feature set (26 classic measures only, no feature selection or engineering attempted, per the instruction not to optimize for a better number). This report does not claim to distinguish between these explanations — only that the measured, honest number is ~57%, not higher.

---

## 6. Risks, Limitations, and Reproducibility

**Risks if integrated carelessly:**
- Merging this dataset's 26 features with the main dataset's 753 is not mechanically meaningful without discarding almost all of the main dataset's feature richness.
- The existing project already has direct evidence that combining a second dataset for "more subjects" hurts accuracy (85.8% → 77.1%, per the existing rigor table, Oxford case) — the same risk applies here, likely more severely given the near-chance standalone signal.

**Limitations of this investigation:**
- `test_data.txt` could not be used for its originally-stated purpose (no Healthy controls); only `train_data.txt` supports classification.
- No feature selection, feature engineering, or deep hyperparameter search was attempted, per the instruction to avoid optimizing toward a flattering number. A more exhaustive search might move these numbers, but is out of scope for this preliminary check.
- 40 subjects is a small base for 5-fold GroupKFold; per-fold estimates carry real uncertainty (see std columns throughout).

**Reproducibility — exact configuration:**
- Random seed: 42 (all splits, all models)
- Outer CV: `GroupKFold(n_splits=5)`, grouped by `subject_id`, `train_data.txt` only
- Inner CV: `GroupKFold(n_splits=3)`, hyperparameter search confined to outer-training partition
- Scaler: `StandardScaler`, fit on training fold only
- Models/grids: see `experiment_config.json`
- No data from `test_data.txt` or the main NEUROVOICE Sakar dataset was used anywhere in this experiment

---

## 7. Final Recommendation

**Suitable for independent validation / methodology demonstration. NOT suitable for direct integration into the main training pipeline.**

Specifically:
- ✅ Use as a **third independent dataset** (alongside Oxford) to demonstrate that this project's leakage-safe methodology produces honest numbers across genuinely different data — this is real, usable research value, and the measured 5.4-point naive-vs-grouped gap is a legitimate, citable finding.
- ❌ Do **not** merge it into the main 753-feature training pipeline — feature schemas are incompatible, and the project already has direct evidence (Oxford case) that this kind of merge hurts accuracy rather than helping it.
- ❌ Do **not** use it to tune or validate the deployed stacking model — the standalone honest signal here (~57%) is far below the main model's 85.8%, and conflating the two would misrepresent both.
- ⚠️ If used in the report at all, present the ~57% figure as-is, with the sample-size caveat (§6) stated plainly — consistent with how every other honest-but-unflattering number in this project has been handled so far.

**No files outside `experiments/dataset_investigation/` were created, modified, or deleted during this investigation.** Awaiting your decision on whether/how to proceed.
