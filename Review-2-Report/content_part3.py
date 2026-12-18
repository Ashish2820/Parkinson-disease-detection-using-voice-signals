# -*- coding: utf-8 -*-
"""Chapters 1-4. Imported by build_main.py after content_part2.py.
Opens the Arabic-numbered body section (restart at page 1)."""

sec2 = new_section(doc)
set_page_number_format(sec2, "decimal", start=1)
add_page_number_footer(sec2)

# ======================================================= CHAPTER 1
start_chapter(doc, 1, "Introduction")
add_body(doc,
    "Parkinson's disease (PD) is a progressive neurodegenerative disorder caused by the gradual "
    "loss of dopamine-producing neurons in the substantia nigra. Its hallmark motor symptoms — "
    "resting tremor, bradykinesia, rigidity, and postural instability — are well known, but PD "
    "also produces a characteristic set of non-motor changes, among which hypokinetic dysarthria is "
    "one of the earliest and most measurable. Up to 90% of people with PD eventually develop some "
    "form of voice or speech impairment: reduced loudness (hypophonia), monotone pitch, breathy or "
    "harsh voice quality, imprecise articulation, and increased irregularity in the timing and "
    "amplitude of successive vocal-fold vibrations. These changes are not merely anecdotal; they are "
    "measurable as quantitative acoustic features — jitter (cycle-to-cycle frequency "
    "perturbation), shimmer (cycle-to-cycle amplitude perturbation), harmonics-to-noise ratio, and "
    "nonlinear dynamical measures of vocal-fold irregularity such as Detrended Fluctuation Analysis "
    "(DFA), Recurrence Period Density Entropy (RPDE), and Pitch Period Entropy (PPE)."
)
add_body(doc,
    "Because these acoustic changes can appear before a formal motor diagnosis is made, and because "
    "voice can be recorded quickly, cheaply, and non-invasively — unlike gait analysis, imaging, "
    "or invasive biomarker testing — voice-based screening has become one of the most actively "
    "researched applications of machine learning in neurological disease detection. A sustained "
    "phonation of the vowel /a/, held for a few seconds, already contains hundreds of measurable "
    "features once processed through standard voice-analysis pipelines (MDVP-style perturbation "
    "measures, Mel-Frequency Cepstral Coefficients, wavelet-domain decompositions, and nonlinear "
    "dynamics measures). The appeal is obvious: a five-second recording, captured on an ordinary "
    "microphone, could in principle flag a risk that would otherwise require a clinical visit to "
    "notice."
)
add_body(doc,
    "That appeal, however, is exactly what makes rigor essential rather than optional. A model that "
    "appears highly accurate but was never tested the way it will actually be used — on a "
    "person it has never heard before — is not a screening tool; it is a demonstration that "
    "looks like one. This is the central tension this project is built around: published work in "
    "this exact application area frequently reports accuracies in the high 90s on datasets with "
    "repeated recordings per subject, evaluated with splits that do not account for that repetition. "
    "NEUROVOICE was designed from the outset to measure, rather than assume, how much of that "
    "reported accuracy survives once every recording from the same person is forced to stay on one "
    "side of every split."
)
add_body(doc,
    "Traditional Parkinson's disease detection mainly involves clinical examination and medical "
    "assessment by a neurologist, often using rating scales such as the Unified Parkinson's Disease "
    "Rating Scale (UPDRS). Although clinically authoritative, this approach requires specialized "
    "expertise, dedicated appointments, and considerable time, and is not well suited to large-scale "
    "or repeated screening. This project develops, validates, and deploys an automated, non-invasive "
    "voice-based detection pipeline, and this document reports the completed implementation, the "
    "honestly measured results, and the deployed system — extending the proposal presented at "
    "Review-1 to a working, tested, and explainable end-to-end system, and further extending the "
    "Review-2 submission with an additional, independently verified campaign of experimentation "
    "completed afterward."
)

add_body(doc,
    "Globally, Parkinson's disease is the fastest-growing neurological disorder by prevalence, and "
    "its incidence rises sharply with age; as life expectancy increases worldwide, the absolute "
    "number of people living with PD is projected to continue rising for decades. Early detection "
    "matters clinically because dopaminergic and physical-therapy interventions are most effective "
    "when started early, and because an objective, repeatable measure of symptom severity can help "
    "track disease progression and treatment response over time, not just provide a single "
    "yes/no screening verdict. Voice is an unusually attractive channel for this because the speech "
    "production system — respiration, phonation at the larynx, and articulation in the vocal "
    "tract — depends on exactly the fine, rapid, coordinated motor control that basal ganglia "
    "dysfunction in PD disrupts first and most visibly. A healthy speaker can hold a vowel at a "
    "near-constant pitch and loudness for several seconds; a person with PD-related dysarthria "
    "typically cannot, and the resulting instabilities are small enough to be imperceptible to a "
    "casual listener but large enough to be reliably measured by signal-processing algorithms "
    "operating on the recorded waveform."
)
add_body(doc,
    "The research landscape surveyed in Chapter 6 reflects a field that has moved quickly from "
    "classical hand-crafted acoustic features and classical classifiers (SVM, decision forests, "
    "logistic regression) toward deep learning and transfer learning on spectrogram representations, "
    "and more recently toward transformer-based speech foundation models. NeuroVoice deliberately "
    "stays with the classical, hand-crafted-feature family of approaches — not because the "
    "newer architectures are without merit, but because this project's central finding, repeated "
    "across more than two dozen independently verified experiments (Chapter 11), is that on a "
    "dataset this size (756 recordings, 252 subjects), additional model capacity and additional "
    "search budget do not translate into additional genuine accuracy; what does is a disciplined, "
    "leakage-free evaluation protocol and an evaluation unit (subject-level aggregation, Section "
    "11.6.8) that matches the way the dataset was actually collected."
)
add_body(doc,
    "This report's specific, stated contribution is therefore not a claim of a novel architecture "
    "or a new state-of-the-art accuracy number. It is a demonstration, backed by twenty-six "
    "independently verified experiments, of how much of the accuracy commonly reported in this "
    "research area is attributable to evaluation methodology rather than to genuine model or "
    "feature quality — and a working, deployed system built to the higher standard that "
    "demonstration implies."
)

# ======================================================= CHAPTER 2
start_chapter(doc, 2, "Problem Statement")
add_body(doc,
    "Parkinson's disease detection from voice is a challenging machine-learning problem for several "
    "concrete, measurable reasons, not merely a general statement that “symptoms vary.” "
    "First, the feature space is both wide and redundant: the Sakar et al. dataset used here "
    "contributes 753 acoustic features per recording, drawn from several overlapping families (13 "
    "MFCC coefficients and their delta/delta-delta derivatives, 6 shimmer variants, 5 jitter "
    "variants, 182 tunable-Q wavelet transform sub-band statistics, and nonlinear dynamics measures). "
    "Many of these features are highly correlated with one another, so naively using all of them not "
    "only slows training but actively degrades several classifiers through the curse of "
    "dimensionality — a concrete, measured effect in this project (Section 11.3) rather than a "
    "textbook warning."
)
add_body(doc,
    "Second, the dataset is moderately imbalanced: 188 of 252 subjects (74.6%) are Parkinson's "
    "patients and 64 (25.4%) are healthy controls. Left unaddressed, this imbalance biases "
    "classifiers toward the majority class, inflating recall at the expense of specificity — the "
    "model's ability to correctly recognize a healthy person as healthy. This project treats "
    "specificity as a first-class, disclosed metric throughout, not an afterthought computed only "
    "when convenient."
)
add_body(doc,
    "Third, and most critically from a methodological standpoint, each subject in the dataset "
    "contributes three near-identical recordings of the same sustained vowel. A naive, recording-"
    "level random train/test split can — and typically will — place two recordings from the "
    "same person on the training side and the third on the test side. A model evaluated this way can "
    "partly learn to recognize that specific person's voice rather than the pathology the project "
    "aims to detect, which inflates the reported accuracy by a measurable amount that has nothing to "
    "do with how well the model would perform on a genuinely new patient. This project measured this "
    "effect directly rather than assuming it: a naive, non-grouped split on a related Sakar dataset "
    "showed 62.1% accuracy against 56.7% for an honest, subject-grouped split on the same model and "
    "the same data — a 5.4-point inflation purely from the choice of split strategy (Chapter 11, "
    "Section 11.6.6)."
)
add_body(doc,
    "These three challenges are not independent of one another, and addressing them in the wrong "
    "order can make the problem worse rather than better. For instance, applying SMOTE oversampling "
    "before splitting, or selecting features on the full dataset before cross-validating, would each "
    "independently reintroduce a form of leakage on top of the subject-grouping leak already "
    "described — synthetic minority-class examples generated from a healthy subject's "
    "recordings could draw on information from recordings of that same subject that later end up in "
    "a test fold, and a feature selector fit on the full dataset has already “seen” every test "
    "fold's labels by the time any classifier is cross-validated. NeuroVoice's pipeline ordering — "
    "split first, then fit every subsequent step (scaling, selection, balancing, tuning) inside each "
    "resulting fold — is designed specifically to prevent this compounding."
)
add_body(doc,
    "A fourth, subtler problem specific to this dataset is the sheer number of plausible pipeline "
    "variations it admits — three feature-selection methods, a range of k values, six base "
    "learners each with their own hyperparameter space, several class-imbalance strategies, and "
    "several ways to combine the base learners — which together make it easy to search until a "
    "configuration is found that looks good on whatever validation data is used to search, whether "
    "or not that configuration is genuinely better. This is a problem of degree rather than kind "
    "beyond subject-grouping leakage, but it is severe enough on a 756-row dataset that this project "
    "treats it as a fourth, co-equal problem statement: every experiment described later in this "
    "report (Chapter 11) is designed as much to detect this kind of search-induced overfitting as it "
    "is to find genuine improvements."
)
add_body(doc,
    "The NEUROVOICE framework addresses these three challenges together: comparative feature "
    "selection to manage the redundant, high-dimensional feature space; explicit, measured handling "
    "of class imbalance rather than an unverified default; and — the project's central "
    "methodological discipline — subject-grouped splitting at every stage, train/test and every "
    "cross-validation fold, verified directly as zero subject-ID overlap rather than merely assumed "
    "from the splitting function's intent."
)

# ======================================================= CHAPTER 3
start_chapter(doc, 3, "Objectives")
add_subheading(doc, "Main Objective")
add_body(doc,
    "To develop, rigorously validate, and deploy an AI-powered intelligent framework for Parkinson's "
    "disease detection using voice signals, in which the headline accuracy is one that a "
    "subject-grouped, nested cross-validation has actually earned rather than one a leaky single "
    "split happens to report."
)
add_subheading(doc, "Specific Objectives (Review-2 Status)")
add_bullets(doc, [
    "To develop an AI-powered intelligent framework for Parkinson's disease detection using voice signals. (Completed)",
    "To guarantee subject-level leakage safety by grouping every split — train/test and every CV fold — by subject, never by individual recording. (Completed — verified as zero subject-ID overlap in every fold)",
    "To apply Chi-squared (χ²), Minimum Redundancy Maximum Relevance (mRMR), and ANOVA feature-selection techniques and compare them empirically rather than assuming a winner. (Completed — mRMR@150 wins for 5/6 models; Chi²@300 verified better for SVM)",
    "To build and justify a stacking ensemble that combines six tuned base learners through an out-of-fold meta-learner. (Completed — 85.8% accuracy, beats every individual base model)",
    "To evaluate every model and every candidate improvement under full nested cross-validation, and report the fold-to-fold variance, not just a single headline number. (Completed)",
    "To explain every prediction using SHAP-based feature attribution, in plain language, not just a bare probability. (Completed)",
    "To deploy the final model as a working, explainable web application. (Completed)",
])
add_subheading(doc, "Extended Objectives (Post Review-2 Campaign)")
add_body(doc,
    "Following the Review-2 submission, this project's rigor discipline was deliberately applied "
    "further, to directly test whether any additional, legitimate lever could beat the validated "
    "85.8% baseline — rather than treating that number as final simply because the review "
    "deadline had passed. These extended objectives, detailed fully in Chapter 11, Section 11.6, "
    "were added and completed:"
)
add_bullets(doc, [
    "To test whether stronger or different base-learner algorithms (LightGBM, CatBoost, ExtraTrees, AdaBoost, TabNet, FT-Transformer) improve on the existing stacking ensemble, under the same nested-CV discipline. (Completed — all six rejected on evidence)",
    "To test whether deeper, wider hyperparameter search — both randomized and Bayesian — improves the existing Gradient Boosting member or the ensemble's other five tunable members. (Completed — both rejected; a documented, reproducible example of search overfitting the inner-CV estimate on a dataset this size)",
    "To test whether scientifically justified engineered acoustic features, added to (not replacing) the existing 753 raw features and selected competitively via mRMR, improve accuracy. (Completed — not promising at the preliminary stage; stopped before expensive full verification, as instructed)",
    "To test whether an independently published PCA-SVM / SAE-SVM approach, reproduced as faithfully as the source paper allows and then evaluated under this project's own stricter validation protocol, can beat the existing ensemble. (Completed — rejected, in two separate replication attempts)",
    "To test whether combining the existing dataset with other published Parkinson's voice datasets is feasible and beneficial. (Completed — investigated two UCI datasets; neither was compatible or beneficial, and neither was integrated)",
    "To test whether aggregating a subject's three recordings into a single prediction — a strategy that works with the dataset's known repeated-measures structure rather than searching for a better model — improves on recording-level evaluation. (Completed — the one genuine, nested-CV-verified improvement found: 88.5% accuracy / 92.7% F1, up from 85.8% / 90.9%)",
])

# ======================================================= CHAPTER 4
start_chapter(doc, 4, "Scope of the Project")
add_body(doc,
    "The scope of the NEUROVOICE project is to develop, validate, and deploy an AI-based framework "
    "for detecting Parkinson's disease using voice signals. The system extracts and analyzes "
    "acoustic characteristics from voice data — MFCCs, Tunable-Q Wavelet Transform "
    "decompositions, jitter, shimmer, harmonicity, RPDE, DFA, and PPE — and uses them for "
    "machine-learning-based classification."
)
add_body(doc,
    "The project covers data preprocessing, leakage-safe subject-grouped splitting, feature "
    "selection, base-learner training and tuning, stacking-ensemble construction, nested "
    "cross-validation, explainability, and deployment. Three feature-selection techniques — "
    "Chi-squared, mRMR, and ANOVA — are compared across k = 5–400 inside every CV fold. Six "
    "classifiers — KNN, Decision Tree, Logistic Regression, SVM, Gradient Boosting, and a bagged "
    "PyTorch ANN — are trained, tuned, and combined via stacking."
)
add_body(doc,
    "The primary scope is Parkinson's disease detection based on voice signals; the system is "
    "intended as an AI-based screening and decision-support framework and is not intended to "
    "replace professional clinical diagnosis. Across the full project lifetime, twenty-six distinct "
    "candidate improvements were tested under full nested-CV verification or an equivalently rigorous "
    "protocol — the original fifteen reported at Review-2 (SMOTE oversampling, dataset "
    "combination, alternative CV strategies, probability calibration, threshold tuning, member swaps, "
    "bagging, and more) plus eleven additional candidates completed afterward (alternative "
    "algorithms, deep hyperparameter tuning, engineered features, an independent paper replication, "
    "a second dataset-compatibility investigation, and subject-level aggregation). Of these "
    "twenty-six, two produced a verified genuine gain — the bagged PyTorch ANN base learner "
    "(adopted into the deployed model) and subject-level prediction aggregation (verified and "
    "documented as an optional, higher-confidence prediction mode, not yet integrated into the "
    "default single-recording live workflow) — and the remaining twenty-four were rejected with "
    "evidence."
)
add_subheading(doc, "4.1 Explicit Scope Boundaries")
add_body(doc,
    "To keep the project's claims matched to what was actually tested, the following are explicitly "
    "out of scope and are not claimed anywhere in this report: clinical deployment or regulatory "
    "certification as a diagnostic medical device; validation against a neurologist's independent "
    "clinical assessment of the same subjects (the dataset's ground truth is the diagnosis already "
    "recorded by the original data collectors, not a label this project independently verified); "
    "disease staging, severity scoring, or progression tracking (the dataset provides only a binary "
    "PD/Healthy label, not a UPDRS or similar severity score); and generalization claims beyond the "
    "specific dataset, language, and recording protocol used throughout — each of which Section "
    "11.6.6's dataset-compatibility investigation and Section 11.9's threats-to-validity discussion "
    "address directly rather than leaving implicit."
)

add_subheading(doc, "Limitations")
add_bullets(doc, [
    "The dataset (Sakar et al.) is a public, laboratory-style voice corpus; performance on smartphone or field recordings, other languages, or other demographic groups has not been measured.",
    "The dataset is moderately imbalanced (188 PD vs. 64 Healthy subjects); specificity (59.1%, recording-level) is the model's disclosed weak point, a direct, honestly reported consequence of this imbalance.",
    "SHAP for non-tree base learners uses KernelExplainer, which approximates Shapley values from a background sample rather than computing them exactly.",
    "The web application's live-microphone mode uses a separately trained, smaller model and is a secondary mode; the primary, fully validated model operates on dataset-derived acoustic features, not raw audio end-to-end.",
    "Subject-level aggregation requires three recordings per person at prediction time and has not been wired into the live single-recording workflow; it is reported and verified as an independent finding, not a deployed feature.",
    "No dataset was found that shares the primary dataset's exact 754-feature extraction pipeline, so no external dataset could be directly concatenated to increase sample size without re-implementing that extraction from raw audio — a limitation investigated directly and reported honestly in Section 11.6.6.",
    "Only one Parkinson's voice dataset is used for the primary model; generalization to an independently collected clinical cohort remains future work.",
])

print("content_part3 (Chapters 1-4) loaded OK")
