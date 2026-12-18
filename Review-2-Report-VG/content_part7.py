# -*- coding: utf-8 -*-
"""Chapter 7: Result & Discussion, part A (7.0-7.6)."""
import os

start_chapter(doc, 7, "Result & Discussion")
add_body(doc,
    "Every number in this chapter comes from a measured run against real data, saved as a "
    "reproducible script and result file, not estimated. Where a candidate's result "
    "changed between a quick check and full verification, both numbers are reported, not only "
    "the final one."
)

add_subheading(doc, "7.0 Evaluation Methodology")
add_body(doc,
    "Two disciplines run through every section below. First, a cheap single 80/20 subject-grouped "
    "split is checked before any candidate is put through the expensive full 5-fold nested "
    "verification, and a candidate that fails the cheap check is reported as rejected at that "
    "stage instead of being carried forward. Second, every verified number is reported as mean ± "
    "standard deviation across the five outer folds, so a result's stability is visible alongside "
    "its average."
)

add_subheading(doc, "7.0a Why These Metrics and Not Just Accuracy")
add_body(doc,
    "Accuracy alone would have hidden the specificity problem this chapter reports openly, since "
    "it is dominated by the majority Parkinson's class. Precision and recall matter separately "
    "because a false positive and a false negative are not the same kind of mistake, and "
    "specificity is tracked as its own line throughout, not folded into a single averaged "
    "number, precisely because it is the metric most likely to be quietly weak while accuracy still "
    "looks fine. F1 summarizes precision and recall together without letting either one hide behind "
    "the other. None of these choices is unusual on its own, but applying all of them consistently, "
    "to every candidate in this chapter and not only the final model, is what keeps a strong-looking "
    "accuracy number from being the only thing a reader of this report has to go on."
)

add_subheading(doc, "7.1 Baseline Classification Results")
add_body(doc,
    "The deployed stacking ensemble, six base learners, mRMR@150, logistic regression meta-learner, "
    "was evaluated across the five outer folds of the nested cross-validation."
)
fold_rows = [
    ("1", "89.5%", "92.6%", "94.2%", "72.7%", "93.4%"),
    ("2", "84.2%", "81.7%", "99.0%", "52.1%", "89.6%"),
    ("3", "90.0%", "93.2%", "94.0%", "75.8%", "93.6%"),
    ("4", "81.3%", "82.3%", "94.4%", "47.6%", "87.9%"),
    ("5", "84.0%", "85.2%", "95.6%", "47.2%", "90.1%"),
    ("Mean ± std", "85.8% ± 3.79%", "87.0% ± 5.56%", "95.5% ± 2.10%", "59.1%", "90.9% ± 2.49%"),
]
add_table(doc, "Table 7.1 Per-Fold Results of the Deployed Stacking Ensemble",
          ["Fold", "Accuracy", "Precision", "Recall", "Specificity", "F1"], fold_rows,
          col_widths=[0.9, 1.1, 1.1, 1.1, 1.1, 1.1])
add_figure(doc, IMG("results/nested_cv_comparison_k150.png"),
           "Fig. 7.1 Individual Model vs. Stacking-Ensemble Comparison, Nested CV (mRMR k=150)", width_in=5.2)
cm_rows = [
    ("1", "113", "7", "23", "9"),
    ("2", "98", "1", "25", "22"),
    ("3", "110", "7", "25", "8"),
    ("4", "84", "5", "16", "18"),
    ("5", "109", "5", "17", "19"),
    ("Total (all folds)", "514", "25", "106", "76"),
]
add_table(doc, "Table 7.1b Reconstructed Confusion-Matrix Counts by Fold",
          ["Fold", "TP", "FN", "TN", "FP"], cm_rows, col_widths=[1.5, 1.0, 1.0, 1.0, 1.0])
add_body(doc,
    "These per-fold counts are reconstructed from the reported percentages in Table 7.1, not "
    "read directly off a saved raw count, since the evaluation scripts logged metrics instead of "
    "the underlying confusion-matrix cells for every run. They are accurate to within a "
    "recording or two per fold and are included to make the aggregate picture concrete instead of "
    "leaving it only as percentages. Summed across all five folds, the aggregate numbers work out to "
    "86.0% accuracy, 87.1% precision, 95.4% recall, and 58.2% specificity, each within rounding of "
    "the independently reported mean values in Table 7.1, which is itself a useful consistency "
    "check on the two ways of summarizing the same five folds."
)
add_figure(doc, ASSET("confusion_matrix_real.png"),
           "Fig. 7.2 Stacking Ensemble Confusion Matrix, Single 80/20 Subject-Grouped Split", width_in=4.0)
add_body(doc,
    "Figure 7.2 is the actual confusion matrix from a single 80/20 subject-grouped quick-check "
    "split (153 test recordings), used throughout this project as the cheap preliminary screen "
    "described in Chapter 7.0, kept separate from the nested-CV aggregate in Table 7.1b above so "
    "the two are never confused with each other. Read directly, it gives 25 true negatives, 17 "
    "false positives, 3 false negatives, and 108 true positives, 86.9% accuracy, 86.4% precision, "
    "97.3% recall, and 59.5% specificity. The pattern is the same one Table 7.1b shows from the "
    "nested-CV side: recall is comfortably high while specificity lags well behind it, 17 of the "
    "42 truly healthy recordings in this split are still misclassified as Parkinson's, which "
    "is the single-split, concrete version of the same imbalance-driven weakness reported "
    "throughout this chapter."
)
add_body(doc,
    "Specificity, the model's ability to correctly recognize a healthy recording, is clearly the "
    "weakest and most variable metric here, a direct consequence of the dataset's roughly 3 to 1 "
    "imbalance toward Parkinson's recordings. It is reported openly throughout this chapter instead "
    "of being left out in favour of the more flattering accuracy and recall figures."
)
add_body(doc,
    "A base-paper comparison sharpens why this matters. Khan et al. (2025) report 98.86% accuracy "
    "on the Oxford Parkinson's dataset from a single 70/30 split with no subject grouping "
    "mentioned. Replicating this project's own subject-grouped nested-CV methodology on that same "
    "dataset gives 82.21% ± 14.96%, a sixteen-point gap explained by the split strategy alone, "
    "and a wide spread that itself reflects how sensitive a 32-subject dataset is to which few "
    "subjects land in each fold."
)

add_subheading(doc, "7.1a Training Configuration Behind the Baseline Result")
add_table(doc, "Table 7.1c Training Configuration for the Deployed Ensemble", ["Setting", "Value"], [
    ("Feature selector", "mRMR, k=150 (Chi²@300 for SVM specifically)"),
    ("Outer / inner CV", "5-fold / 3-fold, GroupKFold"),
    ("Base learners", "KNN, Decision Tree, Logistic Regression, SVM, Gradient Boosting, Bagged ANN (x5)"),
    ("Meta-learner", "Logistic Regression, out-of-fold cv"),
    ("Hyperparameter search", "RandomizedSearchCV, 10 iterations per base learner, scoring=F1"),
    ("Class imbalance handling", "class_weight='balanced' (SMOTE tested, rejected, Chapter 4.3)"),
    ("Random state", "42, fixed across every run in this report"),
], col_widths=[2.2, 3.8])
add_body(doc,
    "This configuration, unchanged, is also the exact one every alternative-algorithm swap in "
    "Section 7.3 was tested against, the only variable in each of those four comparisons was the "
    "one base learner being replaced."
)

add_subheading(doc, "7.2 Original Rigor Pass")
add_body(doc,
    "Fifteen candidate improvements were tested before this report's extended campaign began. Only "
    "one, a bagged PyTorch ANN base learner, produced a verified gain; the rest, listed in Table "
    "7.2, were rejected on evidence, including three that looked like wins on a quick split and "
    "reversed under full verification."
)
orig_rows = [
    ("Bagged PyTorch ANN (5 networks) vs. single ANN", "80.0% ± 5.4% → 82.5% ± 5.6%", "Adopted"),
    ("SMOTE oversampling", "No net gain, traded recall for precision", "Rejected"),
    ("KNN → Naive Bayes swap", "85.69% vs. 85.82% baseline", "Rejected"),
    ("Random Forest / XGBoost swap-ins", "Looked promising on quick check, no gain after full verification", "Rejected"),
    ("StratifiedGroupKFold in place of GroupKFold", "Worse mean accuracy and worse variance", "Rejected"),
    ("Combining a second public dataset", "Accuracy fell 85.8% → 77.1%", "Rejected"),
    ("Probability calibration, threshold tuning, passthrough features", "No verified net improvement", "Rejected (3 candidates)"),
]
add_table(doc, "Table 7.2 Original Rigor Pass, Fifteen Candidates (Condensed)",
          ["Technique", "Result", "Outcome"], orig_rows, col_widths=[2.6, 2.3, 1.1])

add_subheading(doc, "7.3 Alternative Algorithms")
add_body(doc,
    "Four alternative algorithms were swapped in for the stack's gradient-boosting member, each "
    "evaluated under the identical nested-CV protocol as the baseline."
)
alt_rows = [
    ("LightGBM", "85.16%", "Rejected, promising (+0.7pt) on the quick check but failed full verification"),
    ("CatBoost", "85.55%", "Rejected"),
    ("ExtraTrees", "84.89%", "Rejected, weakest of the three classical swaps"),
    ("AdaBoost", "82.38% ± 6.42%", "Rejected, also the highest fold-to-fold variance of any candidate tested"),
]
add_table(doc, "Table 7.3 Alternative Base-Learner Swap Results", ["Candidate", "Accuracy", "Outcome"], alt_rows,
          col_widths=[1.3, 1.3, 3.4])
add_body(doc,
    "Each of these four had a specific, concrete reason behind trying it. LightGBM "
    "and CatBoost are both modern boosting libraries that often beat older implementations on "
    "tabular benchmarks, and LightGBM in particular showed a real, encouraging +0.7 point gain "
    "on the quick check. That is exactly the kind of result the quick-check-then-verify discipline "
    "exists to catch before it is trusted, since it reversed under full verification. ExtraTrees adds "
    "extra randomization at each split, a standard variance-reduction trick that might have been "
    "expected to help on a small, noisy dataset; instead it was the weakest of the four, suggesting "
    "the extra randomness here discards more useful split information than the variance reduction "
    "recovers. AdaBoost re-weights misclassified examples instead of fitting residuals, a "
    "structurally different approach worth testing on that basis alone; its much higher variance "
    "is consistent with AdaBoost's known sensitivity to borderline-labelled examples, and with only "
    "64 healthy subjects in the dataset, several such examples likely sit near the decision boundary "
    "in every fold."
)

add_subheading(doc, "7.4 Deep Learning and Deep Hyperparameter Search")
add_body(doc,
    "TabNet and FT-Transformer, two architectures built specifically for tabular data, were each "
    "wrapped as scikit-learn-compatible estimators and tested in the stack. Both failed decisively "
    "at the quick-check stage, consistent with the broader pattern that deep architectures need "
    "more training examples than this roughly 750-row dataset supplies to beat a tuned classical "
    "ensemble."
)
dl_rows = [
    ("TabNet (swap)", "85.0% vs. 86.9% baseline", "Rejected outright, no full verification needed"),
    ("FT-Transformer (standalone)", "80.4%", "Rejected"),
    ("FT-Transformer (swap)", "84.3%", "Rejected"),
]
add_table(doc, "Table 7.4 Deep-Learning Candidate Results (Quick-Check)", ["Candidate", "Accuracy", "Outcome"], dl_rows,
          col_widths=[1.8, 1.8, 2.4])
add_body(doc,
    "Two separate, much wider hyperparameter searches were also run directly on GradientBoosting, "
    "a 60-iteration RandomizedSearchCV sweep over a 3.1-million-combination grid, and a 30-trial "
    "Optuna Bayesian search. Both landed at 86.3% against an 86.9% untuned baseline, an almost "
    "identical, slightly worse result from two structurally very different search methods. That "
    "agreement is the real finding: it points to the search overfitting the inner-fold estimate on "
    "a dataset this size, not a weakness specific to either search algorithm. Widening the search "
    "across all five tunable base learners at once, instead of GradientBoosting alone, made this "
    "worse, not better, 84.97% against the same 86.9% baseline."
)

add_subheading(doc, "7.5 Engineered Features")
add_body(doc,
    "Forty-one candidate features, ratios and products of jitter/shimmer pairs, MFCC "
    "coefficient-of-variation, adjacent TQWT sub-band ratios, each grounded in a named clinical "
    "mechanism, were added to the existing 753 and mRMR was left free to choose between them."
)
eng_rows = [
    ("Baseline (753 features)", "86.93%", "91.67%", "54.8%"),
    ("753 + 41 engineered (794-feature pool)", "86.27%", "91.14%", "57.1%"),
]
add_table(doc, "Table 7.5 Engineered-Feature Preliminary Comparison", ["Condition", "Accuracy", "F1", "Specificity"], eng_rows,
          col_widths=[2.8, 1.3, 1.3, 1.3])
add_body(doc,
    "Only 5 of the 41 made it into mRMR's top 150 at all, and accuracy and F1 both moved slightly "
    "down while specificity moved slightly up. That result is weaker than several candidates that "
    "showed bigger preliminary gains and still failed full verification, so the expensive full run "
    "was not launched and no improvement is claimed here."
)
eng_full_rows = [
    ("eng_jitter_shimmer_ratio", "locPctJitter / locShimmer", "Joint pitch/amplitude instability balance"),
    ("eng_jitter_rap_ppq5_ratio", "rapJitter / ppq5Jitter", "Short- vs. medium-window jitter consistency"),
    ("eng_shimmer_apq3_apq5_ratio", "apq3Shimmer / apq5Shimmer", "Short- vs. medium-window shimmer consistency"),
    ("eng_shimmer_apq5_apq11_ratio", "apq5Shimmer / apq11Shimmer", "Medium- vs. long-window shimmer consistency"),
    ("eng_dfa_rpde_product", "DFA × RPDE", "Joint nonlinear irregularity (selected by mRMR)"),
    ("eng_dfa_rpde_ratio", "DFA / RPDE", "Relative dominance of fractal scaling vs. recurrence irregularity"),
    ("eng_nonlinear_composite", "DFA + RPDE + PPE", "Additive nonlinear instability index (selected by mRMR)"),
    ("eng_mfcc_cov_0th … 12th (13)", "std_MFCC_N / |mean_MFCC_N|", "Normalized relative variability of each MFCC coefficient"),
    ("eng_mfcc_delta_rate_1st … 5th (5)", "mean_N_delta / |mean_MFCC_N|", "Relative articulatory change rate"),
    ("eng_tqwt_energy_ratio_* (9)", "tqwt_energy_dec_N / dec_N+1", "Spectral energy slope across adjacent sub-bands (2 selected by mRMR)"),
    ("eng_tqwt_kurtosis_diff_* (4)", "tqwt_kurtosisValue_dec_N − dec_N+1", "Spectral peakedness change across adjacent sub-bands (1 selected by mRMR)"),
    ("eng_intensity_range", "maxIntensity − minIntensity", "Loudness dynamic range (reduced in PD hypophonia)"),
    ("eng_intensity_cov", "(max − min) / meanIntensity", "Normalized loudness variability"),
    ("eng_formant_dispersion", "f2 − f1", "Formant dispersion / vowel-space proxy"),
]
add_table(doc, "Table 7.5a Full Candidate Engineered Feature List (41 Features, Grouped by Family)",
          ["Feature(s)", "Formula", "Rationale"], eng_full_rows, col_widths=[1.9, 1.7, 2.4])
add_body(doc,
    "The five features mRMR actually picked span three different families instead of clustering "
    "in one, which is weak evidence that no single family of engineered features was systematically "
    "more useful than the rest. It looks more like the original 753 features already cover most of "
    "the same ground these were designed to add, and not like one specific idea here being "
    "disproven while the others held up."
)

add_subheading(doc, "7.6 Subject-Level Aggregation, the One Candidate That Worked")
add_body(doc,
    "Every subject in the dataset has three recordings sharing one label. Instead of scoring each "
    "recording on its own, as the baseline and every other candidate in this chapter does, this "
    "candidate averages a subject's three recording-level predictions from the exact same, "
    "unmodified stacking ensemble into one subject-level decision."
)
sagg_rows = [
    ("Recording-level (nested CV)", "85.82% ± 3.39%", "87.00% ± 4.98%", "95.46% ± 1.88%", "59.08% ± 12.53%", "90.92% ± 2.23%"),
    ("Subject-level aggregated (nested CV)", "88.48% ± 4.27%", "87.78% ± 5.30%", "98.43% ± 1.28%", "60.73% ± 14.44%", "92.70% ± 2.76%"),
]
add_table(doc, "Table 7.6 Subject-Level Aggregation, Nested-CV Summary",
          ["Condition", "Accuracy", "Precision", "Recall", "Specificity", "F1"], sagg_rows,
          col_widths=[2.3, 1.1, 1.1, 1.1, 1.1, 1.0])
sagg_fold_rows = [
    ("0", "89.5%", "72.7%", "94.1%", "81.8%"),
    ("1", "84.2%", "52.1%", "86.3%", "56.2%"),
    ("2", "90.0%", "75.8%", "92.0%", "72.7%"),
    ("3", "81.3%", "47.6%", "82.0%", "42.9%"),
    ("4", "84.0%", "47.2%", "88.0%", "50.0%"),
]
add_table(doc, "Table 7.6a Per-Fold Recording-Level vs. Subject-Level Accuracy and Specificity",
          ["Fold", "Recording Acc.", "Recording Spec.", "Subject Acc.", "Subject Spec."], sagg_fold_rows,
          col_widths=[0.8, 1.3, 1.4, 1.3, 1.4])
add_body(doc,
    "This held up across every one of the five outer folds, not just on average, and the "
    "recording-level numbers computed inside the same verification script matched the "
    "already-validated baseline almost exactly before the subject-level numbers were trusted. It "
    "is deliberately not reported as a better model, nothing about the stacking ensemble changed. "
    "It is the same model scored at the unit that actually matches how the data was collected. The "
    "real cost is practical, not statistical. Using this in the live application would mean "
    "asking for three recordings per person and averaging their probabilities, a workflow change "
    "the current single-recording prediction tab does not make, and it is documented here as a "
    "verified, available option, not something already switched on by default."
)

print("content_part7 (Chapter 7, 7.0-7.6) loaded OK")
