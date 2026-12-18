# -*- coding: utf-8 -*-
"""Chapters 5-6: Proposed System, Literature Survey."""

# ======================================================= CHAPTER 5
start_chapter(doc, 5, "Proposed System")
add_body(doc,
    "The implemented system, NEUROVOICE, detects Parkinson's disease by analyzing voice-signal "
    "features through a leakage-safe machine-learning pipeline, culminating in a stacking ensemble "
    "and a deployed, explainable web application. The pipeline consists of nine completed stages, "
    "described below in the order data actually flows through the implemented code."
)
stages = [
    ("Voice Signal Dataset Collection", "The Sakar et al. (2018/2019) voice dataset is used: 756 "
     "recordings from 252 subjects (188 PD / 64 Healthy), 753 acoustic features per recording, 3 "
     "recordings per subject. The dataset's own documented recording protocol — a 44.1 kHz "
     "microphone capturing sustained phonation of the vowel /a/, repeated three times per subject — "
     "is the reason the subject-grouping discipline in Stage 2 is non-negotiable: three recordings "
     "of the same person's voice are acoustically far more similar to each other than to any other "
     "subject's recordings, PD or healthy. This stage also performs the dataset's integrity check: "
     "confirming the row count, subject count, feature count, and class balance against their "
     "documented values before any further processing proceeds, so a corrupted or partial download "
     "fails loudly at the first step rather than silently producing misleading downstream numbers."),
    ("Leakage-Safe Preprocessing", "Missing-value checks, de-duplication, standardization "
     "(StandardScaler, fit on the training fold only), and — critically — subject-grouped "
     "train/test and cross-validation splitting (GroupKFold / GroupShuffleSplit) so a subject's "
     "recordings always move together, verified directly as zero subject-ID overlap in every fold. "
     "This stage is implemented as a small set of pure, reusable functions (src/preprocessing.py) "
     "rather than inline code repeated in every script, specifically so that every later stage — "
     "including every extended-campaign experiment in Chapter 11, Section 11.6 — calls the exact "
     "same, already-verified splitting logic instead of each independently re-deriving its own."),
    ("Feature Selection", "Chi-squared (χ²), mRMR, and ANOVA rankers are swept across "
     "k = 5–400 inside every CV fold. mRMR@150 is the best subset for most models; Chi²@300 "
     "is a documented, verified exception for SVM. Because this stage runs separately inside every "
     "outer training fold, the actual set of 150 selected feature names can and does differ slightly "
     "from fold to fold — a property that is expected and correct, not a bug, since it reflects "
     "genuine sampling variation in which 602-ish training recordings happen to be available in a "
     "given fold, and freezing the feature set globally instead would itself be a form of leakage."),
    ("Class Imbalance Handling", "SMOTE oversampling was implemented and tested, but under full "
     "nested cross-validation it produced no net verified gain — it traded recall for precision "
     "on a single-split check (92.3% → 83.1% recall) — so the final pipeline does not use "
     "it; class_weight='balanced' is used instead where applicable. This stage, like feature "
     "selection, is fit exclusively on the training fold: SMOTE's synthetic minority-class examples "
     "are interpolated only between genuine training-fold healthy-subject recordings, never between a "
     "training recording and a test-fold recording, which would otherwise leak test-fold acoustic "
     "information into the synthetic examples a classifier is then trained on."),
    ("Base Learner Training", "Six tuned base learners: KNN, Decision Tree, Logistic Regression, "
     "SVM (RBF kernel), Gradient Boosting (HistGradientBoostingClassifier), and a bagged PyTorch ANN "
     "(5 networks, verified to outperform a single ANN by nested-CV comparison: 80.0%±5.4% "
     "single vs. 82.5%±5.6% bagged-5). These six were deliberately chosen to span distinct "
     "inductive biases — instance-based (KNN), a single interpretable decision boundary (Decision "
     "Tree), a linear decision boundary (Logistic Regression), a kernel-based nonlinear boundary "
     "(SVM), an additive ensemble of weak learners (Gradient Boosting), and a differentiable, "
     "gradient-trained nonlinear function (the bagged ANN) — on the reasoning that a stacking "
     "ensemble benefits most when its members make different kinds of errors, not the same kind of "
     "error slightly more or less often."),
    ("Stacking Ensemble", "A scikit-learn StackingClassifier combines all six base learners through "
     "a Logistic Regression meta-learner, trained only on out-of-fold predictions via an explicit "
     "GroupKFold passed to its own cv parameter — avoiding the leak stacking ensembles are "
     "notorious for, by construction, not by accident. A linear meta-learner was deliberately chosen "
     "over a more flexible one: with only six input signals (the base learners' probabilities) and a "
     "few hundred training rows per fold, a simple, low-variance meta-learner is less likely to "
     "overfit its own small training signal than a more expressive one would be — the same "
     "small-sample-size reasoning that, generalized across the whole pipeline, motivates this "
     "project's broader skepticism of added model capacity (Section 11.8)."),
    ("Nested Cross-Validation", "5-fold outer GroupKFold for an honest, unbiased performance "
     "estimate (reported as mean ± standard deviation); 3-fold inner GroupKFold for "
     "RandomizedSearchCV hyperparameter tuning, confined strictly to the outer training partition. "
     "This stage is also the pipeline's single most computationally expensive one: a full nested-CV "
     "run refits six base learners' hyperparameter searches, the bagged ANN, and the stacking "
     "ensemble itself five separate times — once per outer fold — which is precisely why "
     "this project's own discipline insists on a cheap single-split quick check before committing to "
     "a full run for every new candidate."),
    ("Explainable AI (SHAP)", "SHAP explains every prediction — TreeExplainer for tree-based "
     "models, KernelExplainer otherwise — ranked by contribution strength and translated into a "
     "plain-language narrative. This stage operates on the already-trained, deployed model only; it "
     "never retrains anything, and the background sample used by KernelExplainer is drawn once from "
     "the training data at deployment time, not recomputed per prediction, so that explanation "
     "latency stays low enough for interactive use in the web application."),
    ("Deployment", "The final pipeline is served through a FastAPI-based web application: "
     "dataset-sample, manual-entry, or recorded-voice prediction, with SHAP explanation and a "
     "prediction history. The deployed model, scaler, and selected feature list are serialized once "
     "(results/final_model_stacking.pkl, results/final_config.json) by refitting on 100% of the "
     "available data — a standard, final step after nested cross-validation has already produced "
     "the honest generalization estimate reported throughout this document, since that refit model "
     "has no held-out test score of its own and must never be used to re-derive or re-report an "
     "accuracy figure."),
]
for i, (title, text) in enumerate(stages, start=1):
    add_subheading(doc, f"5.{i} {title}")
    add_body(doc, text)

add_subheading(doc, "5.10 Work Completed After Review-1")
add_bullets(doc, [
    "Implemented leakage-safe preprocessing and subject-grouped splitting, verified as zero subject-ID overlap between train and test in every fold (src/preprocessing.py).",
    "Implemented and compared three feature-selection rankers — Chi-squared, ANOVA, mRMR — swept across k = 5–400 inside every CV fold (src/feature_selection.py).",
    "Implemented and tuned six base learners via RandomizedSearchCV, including a hand-built, bagged PyTorch ANN (src/models.py, src/torch_ann.py, src/tuning.py).",
    "Implemented the stacking ensemble with an out-of-fold Logistic Regression meta-learner, fed explicit GroupKFold splits via its own cv parameter (src/nested_cv_full_metrics.py).",
    "Wrote the full 5-fold outer / 3-fold inner nested cross-validation harness and ran it for every model, every k, and every candidate improvement (src/nested_cv.py, src/nested_cv_full_metrics.py).",
    "Ran and logged fifteen distinct improvement experiments with full nested-CV verification, not single-split checks (src/check_*.py, results/).",
    "Replicated the pipeline on the original Oxford 22-feature dataset and on a 16-feature Sakar control subset to directly test the base paper's claimed accuracy against this project's own honest methodology.",
    "Implemented SHAP explainability with per-model-type explainer dispatch and auto-generated plain-language narratives (src/explain.py).",
    "Trained and saved the final production pipeline, scaler, and feature selector (src/train_final_model.py, results/final_model_stacking.pkl).",
    "Built and deployed a FastAPI backend (webapp/backend/main.py) and a browser dashboard (webapp/frontend/) with three tabs — Prediction, Explainability, History.",
])

add_subheading(doc, "5.11 Design Updates from Review-1 to Review-2")
rows = [
    ("Feature selection", "mRMR assumed as the method",
     "Chi², ANOVA, and mRMR compared empirically across k=5–400; mRMR@150 wins for 5/6 models, Chi²@300 verified better for SVM",
     "An assumed winner is not the same as a verified one"),
    ("Base learners", "KNN, DT, ANN, LR, SVM (5 models)",
     "Same 5 plus Gradient Boosting (6 models); single ANN became a bagged PyTorch ANN (5 networks)",
     "Gradient Boosting is a strong tabular baseline; bagging was a tested, verified +2.5pt improvement"),
    ("Model combination", "Not specified as a stacking ensemble",
     "scikit-learn StackingClassifier with out-of-fold Logistic Regression meta-learner",
     "A verified stacking ensemble genuinely outperforms every individual base model"),
    ("Class imbalance", "SMOTE planned",
     "SMOTE tested and rejected (no net verified gain); class_weight='balanced' used instead",
     "Nested-CV verification showed SMOTE did not actually help this dataset"),
    ("Validation", "Train/test split (implicit)",
     "5-fold outer / 3-fold inner nested GroupKFold, subject-grouped",
     "A naive split lets a model partly learn to recognize the speaker rather than the pathology"),
    ("Explainability", "SHAP mentioned generally",
     "SHAP with per-model-type explainer dispatch plus an auto-generated plain-language narrative",
     "Raw SHAP values are not readable by a non-technical user"),
    ("Deployment", "Not planned",
     "FastAPI REST backend + browser dashboard (Prediction, Explainability, History tabs)",
     "Makes the validated model usable by an end user, not just runnable from a script"),
]
add_table(doc, "", ["Item", "Review-1 Plan", "Implemented (Review-2)", "Reason"], rows,
          col_widths=[0.9, 1.5, 2.5, 1.6])

# ======================================================= CHAPTER 6
start_chapter(doc, 6, "Literature Survey")
add_body(doc,
    "Fifteen papers directly relevant to voice-based Parkinson's disease detection were reviewed at "
    "Review-2; this section retains that survey and adds further discussion grounding the "
    "extended-campaign work completed afterward (Chapter 11, Section 11.6), including the paper "
    "whose PCA-SVM and SAE-SVM models were independently reproduced and tested against this "
    "project's own stricter validation protocol."
)
lit_rows = [
    ("Khan et al. (2025) — An FPGA Prototype for Parkinson's Disease Detection Using Machine Learning on Voice Signal",
     "Non-invasive detection combined with FPGA implementation for efficient, portable processing.",
     "Limited dataset collected under controlled conditions restricts generalization."),
    ("Khedimi et al. (2025) — A Unified Deep Learning Ensemble Framework for Voice-Based PD Detection and Motor Severity Prediction",
     "Deep multimodal fusion with attention and multitask branches; Borderline-SMOTE for imbalance; stacking for detection and severity.",
     "Multi-branch, attention-based architecture is computationally heavy and harder to deploy on lightweight platforms."),
    ("Sedigh Malekroodi et al. (2025) — Voice-Based Detection of PD Using Machine and Deep Learning: A Systematic Review",
     "Proposes Explainable balanced Recursive Feature Importance with Logistic Regression (XRFILR), combining RFE with explainable AI.",
     "Class imbalance, feature selection, and interpretable predictive analysis remain open challenges per the authors."),
    ("Pramanik et al. (2021) — Machine Learning Methods With Decision Forests for Parkinson's Detection",
     "Non-invasive detection with high accuracy and interpretable feature-importance rankings.",
     "Accuracy lower than SVM/ensemble approaches; no statistical feature-redundancy reduction used."),
    ("Moradi et al. (2022) — Identification of Novel Noninvasive Diagnostic Biomarkers in PD Using SVM",
     "Explores genetic/biomarker data with SVM, extending beyond voice-only biomarkers.",
     "SVM achieved only 88.9% accuracy; DBSCAN component showed weak specificity (38.89%)."),
    ("Maskeliūnas et al. (2022) — A Hybrid U-Lossian Deep Learning Network for Screening and Evaluating PD",
     "Hybrid deep architecture for both screening and severity evaluation.",
     "Requires more training data/compute than lightweight ML pipelines."),
    ("Saravanan et al. (2022) — A Systematic Review of AI-Based Approaches for the Diagnosis of PD",
     "Surveys AI approaches across imaging, gait, and voice modalities.",
     "Broad multi-modality scope means voice-specific detail is shallower than a dedicated voice study."),
    ("Quan, Ren, & Luo (2021) — A Deep Learning Based Method for PD Detection Using Dynamic Features of Speech",
     "Dynamic (not just static) speech features notably improve accuracy over static-feature ML models.",
     "Dynamic feature extraction is more complex than the standard static features used in NeuroVoice."),
    ("Suppa et al. (2022) — Voice in Parkinson's Disease: A Machine Learning Study",
     "Large clinical cohort (115 PD, 108 healthy) across disease stages and L-Dopa state, using SVM.",
     "Larger, more clinically detailed cohort than the UCI-style dataset used here; not directly comparable."),
    ("Er, Işık, & Işık (2021) — PD Detection Based on Combined CNN and LSTM With Enhanced Speech Signals",
     "CNN (spatial) + LSTM (temporal) with signal-decomposition preprocessing.",
     "Requires an additional decomposition stage plus a deep hybrid model — more resource-intensive."),
    ("Tougui, Jilbab, & El Mhamdi (2022) — Machine Learning Smart System for PD Classification Using the Voice as a Biomarker",
     "Deployed, accessible “PD Predict” system on smartphone-recorded voice, validated with nested subject-wise CV.",
     "Moderate performance (65–75%), reflecting harder real-world recording conditions than UCI-style data."),
    ("Hossain & Amenta (2024) — Machine Learning-Based Classification of PD Patients Using Speech Biomarkers",
     "Focuses specifically on speech biomarkers, aligning closely with NeuroVoice's core approach.",
     "Reported gains depend heavily on dataset-specific biomarker selection."),
    ("Xu et al. (2025) — Non-Invasive Detection of PD Based on Speech Analysis and Interpretable ML",
     "Acoustic features (F0, jitter, shimmer, NHR, nonlinear measures) with an emphasis on interpretability.",
     "Relies mainly on conventional features; external validation on larger clinical datasets still required."),
    ("Hireš et al. (2023) — On the Inter-Dataset Generalization of ML Approaches to PD Detection From Voice",
     "Evaluates models across four datasets, demonstrating the importance of external validation.",
     "Models trained on one dataset can perform poorly on unseen datasets — a limitation it documents but does not solve."),
    ("Pinto Neto (2024) — Harnessing Voice Analysis and ML for Early Diagnosis of PD: A Comparative Study Across Three Datasets",
     "Examines how performance and conclusions shift across three distinct recording protocols.",
     "Uses conventional ML rather than end-to-end models; differing conditions limit a single unified conclusion."),
]
add_table(doc, "Table 6.1 Literature Survey", ["Title", "Merits", "Demerits"], lit_rows,
          col_widths=[2.1, 2.0, 1.9])

add_subheading(doc, "6.1 Discussion of the Surveyed Literature")
add_body(doc,
    "Read together rather than row by row, the fifteen surveyed papers cluster into three broad "
    "methodological families, and NeuroVoice's own design choices can be located against each."
)
add_body(doc,
    "The first family — Khan et al. (2025), Moradi et al. (2022), Pramanik et al. (2021), and "
    "Pah et al. (2023) — uses classical feature-engineering-plus-classifier pipelines similar in "
    "spirit to this project's own stacking ensemble, typically reporting a single accuracy number "
    "from an SVM or decision-forest model. None of these four papers reports whether their "
    "train/test split was grouped by subject, which is precisely the gap this project's own Oxford "
    "and Sakar-16-feature replications (Section 11.5, Table 11.6) were designed to probe directly: "
    "where the base paper's own protocol is reproducible, this project's honest replication settles "
    "roughly 16 points below the paper's claim on identical data, strongly suggesting the same "
    "ungrouped-split inflation may be present, unverified, across this entire family of papers."
)
add_body(doc,
    "The second family — Khedimi et al. (2025), Maskeliūnas et al. (2022), Er, Işık, "
    "& Işık (2021), and Quan, Ren, & Luo (2021) — uses deep, often multi-branch "
    "architectures (CNN-LSTM hybrids, attention-based multitask fusion networks, variational-mode "
    "decomposition front ends) that can, in principle, model dynamic and nonlinear structure in "
    "speech that a fixed, hand-crafted feature table cannot. This project tested exactly this "
    "hypothesis directly rather than taking it on faith, using two different deep architectures "
    "(TabNet, FT-Transformer; Section 11.6.2) built as drop-in replacements for the same stack "
    "position, under the identical evaluation protocol as every classical candidate — both "
    "failed decisively at the preliminary stage, consistent with the broader finding in this report "
    "that deep architectures need more training examples than this 756-recording dataset supplies to "
    "outperform tuned classical ensembles."
)
add_body(doc,
    "The third family — Suppa et al. (2022), Tougui, Jilbab, & El Mhamdi (2022), and Pinto Neto "
    "(2024) — is distinguished by what it reports as much as by what it proposes: Tougui et al. "
    "explicitly validate with nested, subject-wise cross-validation and candidly report only "
    "65–75% accuracy, markedly lower than most UCI-dataset papers, which the authors themselves "
    "attribute to harder, more realistic smartphone-recorded conditions rather than a weaker model. "
    "Hireš et al. (2023) make the same point from a different angle, showing that models trained "
    "on one dataset generalize poorly to another. NeuroVoice is methodologically closest to this "
    "third family: the project's own headline number (85.8%) sits inside the same honest range this "
    "family reports once leakage is controlled for, and Section 11.6.6's two-dataset compatibility "
    "investigation is a direct, first-hand test of the cross-dataset generalization problem these "
    "papers describe, rather than a citation of it."
)

add_subheading(doc, "6.2 Extended Literature — the Replicated PCA-SVM / SAE-SVM Paper")
add_body(doc,
    "Hoq, Uddin, and Park (2021), “Vocal Feature Extraction-Based Artificial Intelligent Model "
    "for Parkinson's Disease Detection,” Diagnostics 11(6), proposes two models on the same "
    "underlying Sakar-family dataset family used by this project: a PCA-SVM pipeline (200 principal "
    "components, degree-2 polynomial SVM kernel, gamma=10, C=1) and a stacked-autoencoder-SVM "
    "(SAE-SVM) pipeline (five dense tanh-activated encoding layers with L1 sparsity regularization, "
    "a 180-dimensional latent bottleneck, the same polynomial SVM downstream). The paper reports a "
    "single 70/30 subject-wise split (with the stated intent that no subject occurs in both "
    "partitions) plus separate 10-fold cross-validation for hyperparameter selection, reporting 88.9% "
    "accuracy / 92.8% F1 for PCA-SVM and 93.5% accuracy / 95.1% F1 for SAE-SVM. These numbers made "
    "the paper an attractive external candidate to test directly against this project's own stacking "
    "ensemble. Section 11.6.7 reports the full, independently reproduced results under this "
    "project's own 5-fold subject-grouped GroupKFold protocol, in two separate replication attempts "
    "— one using the paper's exact reported hyperparameters, and one with a genuinely nested "
    "inner-fold hyperparameter search — and explains honestly why neither matches the paper's "
    "claimed numbers nor beats this project's own ensemble."
)

add_subheading(doc, "6.3 Findings in Literature Survey")
add_bullets(doc, [
    "Voice signals are effective biomarkers for Parkinson's disease because changes in pitch, jitter, shimmer, and speech patterns can indicate neurological abnormalities.",
    "Machine learning and deep learning techniques such as SVM, Random Forest, CNN, LSTM, and CNN-LSTM have shown promising results for automated detection.",
    "Spectrogram-based approaches (Mel spectrogram, STFT, CQT) can effectively represent speech signals and help deep-learning models identify Parkinsonian voice patterns.",
    "Transfer-learning and transformer-based models (ResNet, InceptionV3, Audio Spectrogram Transformer, Wav2Vec 2.0) improve feature extraction, especially when datasets are small — a finding directly echoed by this project's own negative result for TabNet and FT-Transformer on a 756-row dataset (Section 11.6.2).",
    "Existing systems have limitations in generalization and reliability, particularly from small datasets, different recording devices, background noise, languages, and demographic variations — which is exactly why this project treats subject-grouped splitting and nested cross-validation as non-negotiable rather than optional refinements.",
])
add_body(doc,
    "This confirms the need for an integrated, explainable, and rigorously validated framework such "
    "as NeuroVoice — one that combines leakage-safe preprocessing, comparative feature "
    "selection, a verified ensemble, and explainable AI to provide reliable, non-invasive Parkinson's "
    "disease screening, and one that is willing to report a negative result on a promising-looking "
    "candidate rather than quietly dropping it from the record."
)
add_body(doc,
    "Taken together, these five findings describe a field whose published accuracy numbers are "
    "frequently a function of evaluation methodology as much as of model or feature quality — a "
    "pattern this project set out specifically to measure on its own data rather than take on faith "
    "from the literature. Every one of the twenty-six candidate improvements catalogued in Chapter 11 "
    "can be read as a direct, empirical test of one piece of this survey's own findings: whether "
    "transfer-learning-style deep architectures help on a small dataset (Section 11.6.2, they did "
    "not), whether a wider search finds a genuinely better model or merely a better-looking one "
    "(Sections 11.6.3 and 11.6.5, the latter), and whether this project's own dataset generalizes to "
    "a differently collected one (Section 11.6.6, not without re-engineering the feature pipeline). "
    "The literature survey is therefore not treated here as a separate, preliminary chapter whose job "
    "ends once Chapter 7 begins; its open questions are the ones Chapter 11's experiments were "
    "designed to answer with this project's own data."
)

print("content_part4 (Chapters 5-6) loaded OK")
