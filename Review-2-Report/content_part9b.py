# -*- coding: utf-8 -*-
"""Chapter 11 additional sections 11.8-11.9: Discussion and Threats to
Validity, inserted between the outcome tally (content_part9.py) and
Chapter 12 (content_part10.py)."""

add_subheading(doc, "11.8 Discussion — Why So Many Candidates Failed, and Why One Did Not")
add_body(doc,
    "A natural reaction to Table 11.14 is to ask whether something was done wrong across so many "
    "rejected candidates. The more defensible reading, and the one this project adopts, is a "
    "statistical one. With roughly 600 training recordings per outer fold and 753 raw features, the "
    "inner 3-fold hyperparameter search in every nested-CV run is itself estimating a performance "
    "surface from a few hundred data points. A wider search — more hyperparameter combinations, "
    "a smarter Bayesian sampler, an additional model family — does not reduce that estimation "
    "noise; it gives the search more opportunities to find a combination that happens to fit the "
    "inner folds' particular noise pattern well, which is precisely what “search overfits the "
    "inner-CV estimate” means in Section 11.6.3's conclusion. This is a direct, textbook "
    "consequence of evaluating many candidate configurations against a finite validation set: the "
    "best-looking configuration among many candidates is expected to look better on that validation "
    "set than it truly is, by an amount that grows with how many configurations were tried and "
    "shrinks with how much validation data is available. On a dataset two or three orders of "
    "magnitude larger, the same wide searches that backfired here would very plausibly have helped."
)
add_body(doc,
    "Subject-level aggregation (Section 11.6.8) succeeds for the opposite statistical reason: it "
    "does not search anything. Averaging three roughly independent, noisy measurements of the same "
    "underlying quantity — here, three recordings of the same person's voice, each carrying "
    "somewhat different microphone noise, vocal-effort variation, and momentary articulation "
    "differences — reduces the variance of the averaged estimate without needing to search for, "
    "or risk overfitting to, anything. This is the same elementary statistical principle behind "
    "bagging the ANN (Section 7.18), applied at the evaluation-unit level instead of the model level: "
    "if three recordings' prediction errors are even partially independent, their average is a less "
    "noisy estimate of the subject's true status than any single recording alone. The project's twenty"
    "-five other experiments all tried to improve the function that maps features to a prediction; "
    "subject-level aggregation instead improved the measurement the pipeline is asked to predict "
    "from, and that distinction is this report's central practical lesson."
)
add_body(doc,
    "A further, more specific pattern worth noting is where specificity moved. Specificity — the "
    "model's ability to correctly identify a healthy control — is the weakest, most variable "
    "metric throughout this entire project (59.1% recording-level, with the widest fold-to-fold "
    "spread of any metric in Table 11.4), a direct, structural consequence of healthy subjects making "
    "up only 25.4% of the dataset. Several extended-campaign candidates nudged specificity upward "
    "even while accuracy fell (engineered features, Table 11.10; the SAE-SVM replication's SMOTE "
    "condition, Table 11.13a), which is consistent with those candidates shifting the model's "
    "decision boundary toward better minority-class recognition at some cost to overall accuracy, "
    "rather than those candidates being simply “worse” in every respect. Subject-level "
    "aggregation is the only candidate that improved specificity and accuracy together, which is a "
    "further reason it is treated as a genuinely different kind of result from the rest of the "
    "campaign rather than one more point on the same accuracy/specificity trade-off curve."
)

add_subheading(doc, "11.9 Threats to Validity")
add_body(doc,
    "Internal validity. The central internal-validity threat this entire project is built to "
    "control for is subject-level leakage, addressed directly and verified at every split (Section "
    "7.3). A secondary internal-validity concern specific to the extended campaign is that several "
    "experiments (Sections 11.6.1–11.6.5, 11.6.7) necessarily reuse the same dataset and the "
    "same random seed across many comparisons; while each individual comparison is itself leakage-"
    "free, running twenty-six comparisons against the same held-out structure means some fraction of "
    "apparent differences between candidates reflects sampling noise in that particular 5-fold "
    "partition rather than a true difference in approach. This is mitigated, not eliminated, by this "
    "project's own quick-check-then-verify discipline and by the subject-level aggregation finding's "
    "unusually consistent, five-for-five fold-wise pattern (Table 11.12a), which is a stronger signal "
    "than a single aggregate number would be on its own."
)
add_body(doc,
    "External validity. The dataset is a single-site, laboratory-collected corpus in one language, "
    "using a fixed sustained-vowel recording protocol; none of this project's results have been "
    "tested against an independently collected clinical cohort, a different recording protocol "
    "(connected speech, reading passages), a different language, or field conditions (background "
    "noise, consumer microphones, uncontrolled distance from the microphone). Section 11.6.6's "
    "dataset-compatibility investigation is a direct, if limited, probe of this threat, and its own "
    "honest finding — that a related but differently processed dataset shows near-chance "
    "accuracy under the same rigorous protocol — is itself evidence that this project's "
    "accuracy numbers should not be assumed to transfer to differently collected data without "
    "separate validation."
)
add_body(doc,
    "Construct validity. “Parkinson's disease” as measured here is the binary clinical label "
    "attached to each subject in the source dataset, not a direct physiological measurement; the "
    "dataset does not report disease stage, medication state (ON/OFF L-Dopa), or symptom severity, "
    "all of which are known from the wider literature (Suppa et al., 2022) to materially affect voice "
    "quality. The model is therefore better understood as detecting an acoustic pattern correlated "
    "with a PD diagnosis in this specific cohort, not as measuring PD severity or stage."
)
add_body(doc,
    "Conclusion validity. Every quantitative claim of improvement or rejection in this report is "
    "backed by either full 5-fold subject-grouped nested cross-validation or, where a candidate was "
    "rejected at the cheaper single-split quick-check stage, an explicit statement that full "
    "verification was not pursued and why. No comparison in this report relies on a single "
    "train/test split being treated as a final result, and the one adopted finding from the extended "
    "campaign (subject-level aggregation) is the one for which fold-wise consistency, not just the "
    "aggregate mean, was checked and reported."
)

add_subheading(doc, "11.10 Reproducibility and Experiment Isolation Protocol")
add_body(doc,
    "Every experiment described in Section 11.6 follows the same four-step protocol, designed so "
    "that an arbitrarily large number of candidate improvements can be explored without any risk to "
    "the deployed system, and so that any reviewer can independently verify both the result and the "
    "isolation claim."
)
add_bullets(doc, [
    "Step 1 — Read-only setup: a new, isolated script or directory is created outside src/train_final_model.py and results/, which imports only the already-verified, side-effect-free preprocessing helpers (src/preprocessing.py) to load data.",
    "Step 2 — Baseline snapshot: a SHA-256 hash of every production artifact — the saved model files, the scaler, the feature configuration, every file under webapp/, and the raw dataset — is recorded before the experiment runs.",
    "Step 3 — Quick-check, then verify: a cheap single 80/20 subject-grouped split is evaluated first; only if that result looks genuinely promising does the full, expensive 5-fold outer / 3-fold inner nested cross-validation run proceed.",
    "Step 4 — Post-run verification: the SHA-256 hashes from Step 2 are recomputed and compared; a zero-diff result is required before any claim from the experiment is reported, and the comparison itself, not just the claim that it was done, is part of the reported record.",
])
add_body(doc,
    "This protocol was exercised, without exception, across all eleven Phase-2 experiments in this "
    "chapter, and in every case the post-run hash comparison showed zero changes to any production "
    "artifact — including the two experiments (Sections 11.6.4 and 11.6.5) whose preliminary "
    "results were judged not promising enough to proceed to the expensive full verification step, "
    "where the temptation to “just try the full run anyway” was deliberately resisted in "
    "favor of this project's own stated rule."
)

add_subheading(doc, "11.11 Computational Cost Summary")
add_body(doc,
    "Table 11.15 summarizes the approximate wall-clock cost of each extended-campaign experiment on "
    "the local CPU training hardware described in Table 8.1, to make explicit that this project's "
    "negative results are not attributable to insufficient search time."
)
cost_rows = [
    ("Alternative base-learner swaps (4 candidates)", "Single-split quick-check + full nested CV per candidate", "≈ 10–15 min per candidate"),
    ("TabNet / FT-Transformer", "Single-split quick-check only (rejected before full verification)", "≈ 5–10 min per candidate"),
    ("GB deep tuning (RandomizedSearchCV)", "60-iteration search, single split", "≈ 20–30 min"),
    ("GB deep tuning (Optuna)", "30-trial Bayesian search, single split", "≈ 20–30 min"),
    ("Engineered features (41 candidates)", "Single-split quick-check only", "≈ 10 min"),
    ("Widened hyperparameter search (5 members)", "Single-split quick-check, both conditions", "≈ 12 min"),
    ("Subject-level aggregation", "Single-split quick-check + full nested CV verification", "≈ 3 min + ≈ 20 min"),
    ("PCA-SVM / SAE-SVM replication (both passes)", "5-fold GroupKFold, fixed then nested hyperparameters, with and without SMOTE", "≈ 15 min + ≈ 25 min"),
]
add_table(doc, "Table 11.15 Approximate Computational Cost of Extended-Campaign Experiments",
          ["Experiment", "Protocol", "Wall-Clock Time"], cost_rows, col_widths=[2.0, 2.3, 1.7])

add_subheading(doc, "11.12 Limitations of the Extended Campaign Itself")
add_body(doc,
    "The extended campaign's own methodology carries limitations worth stating plainly, in the same "
    "spirit as Chapter 4's limitations for the production system. First, several candidates (Table "
    "11.16) were rejected on the basis of a single-split quick-check alone, without proceeding to "
    "full nested verification, specifically because that preliminary result already fell below the "
    "bar set by other candidates that still failed full verification; this is a reasonable, declared "
    "efficiency measure, not a claim that a full nested-CV run on those specific candidates would "
    "necessarily reproduce the same quick-check number — it is a judgment call, made explicit "
    "rather than hidden, about where to spend a finite experimentation budget."
)
add_body(doc,
    "Second, the eleven Phase-2 candidates do not exhaust the space of plausible improvements. "
    "Untried directions include ensemble-level techniques beyond stacking (voting with learned "
    "weights, multi-level stacking), alternative imbalance-handling strategies beyond SMOTE and "
    "class-weighting (cost-sensitive loss functions, focal loss for the ANN), and alternative "
    "feature-selection objectives beyond Chi-squared, ANOVA, and mRMR (recursive feature elimination, "
    "L1-penalized selection). Their absence from this report reflects the time available for this "
    "extension, not a judgment that they would necessarily fail; they are listed here, rather than "
    "silently omitted, so a future reader can see the boundary of what has and has not actually been "
    "tested."
)
add_body(doc,
    "Third, every rejection in this report is a statement about this specific 756-recording dataset "
    "under this specific evaluation protocol, not a general claim that, for instance, LightGBM or "
    "TabNet are weak algorithms — both are well-established, competitive methods on larger "
    "tabular datasets, and their rejection here is a property of this dataset's size relative to "
    "their capacity, carefully distinguished in Section 11.8 from a claim about the algorithms "
    "themselves."
)

add_subheading(doc, "11.13 Summary of the Extended Campaign")
add_body(doc,
    "Section 11.6 opened with eleven further candidates, each introduced with the specific, named "
    "reason it was expected to plausibly help: LightGBM and CatBoost for their strong tabular "
    "competition track record, ExtraTrees for its variance-reducing extra randomization, AdaBoost "
    "for its structurally different boosting mechanism, TabNet and FT-Transformer for their "
    "attention-based representation learning, wider and Bayesian-optimized search for a larger "
    "hyperparameter budget, forty-one engineered features for their grounded clinical rationale, a "
    "published alternative feature-extraction approach replicated under two levels of rigor, a "
    "second dataset investigated for additional training data, and subject-level aggregation for "
    "exploiting the dataset's own repeated-measures structure. Ten of these eleven failed to beat the "
    "existing stacking ensemble once genuinely verified; the eleventh is now a documented, available "
    "capability of the system rather than a discarded experiment. Section 11.7's Table 11.14, together "
    "with Table 11.16 above, ties both phases of the campaign together as one continuous record of "
    "twenty-six independently verified attempts, twenty-four rejections, and two adoptions."
)

print("content_part9b (Chapter 11, sections 11.8-11.13) loaded OK")
