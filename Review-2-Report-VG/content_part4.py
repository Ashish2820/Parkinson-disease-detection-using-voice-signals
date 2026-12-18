# -*- coding: utf-8 -*-
"""Chapter 3: Technical Specification."""
import os

start_chapter(doc, 3, "Technical Specification")
add_body(doc,
    "This chapter specifies the dataset, the requirements the system is built to meet, and the "
    "technology stack actually used in the deployed pipeline. Every tool named here is the one "
    "running in the final system, not an aspirational choice."
)

add_subheading(doc, "3.1 Dataset")
add_body(doc,
    "The Sakar et al. (2018) Parkinson's voice dataset is used throughout: 756 recordings from "
    "252 subjects, 188 with Parkinson's and 64 healthy controls, three recordings per subject, "
    "and 753 acoustic features per recording spanning MFCCs, tunable-Q wavelet transform "
    "sub-bands, jitter and shimmer variants, and nonlinear dynamics measures (DFA, RPDE, PPE). "
    "The dataset's own subject-ID column is verified before any modelling step. That is a direct "
    "integrity check, not an assumption that the download matched its documentation."
)
add_table(doc, "Table 3.1 Dataset Summary", ["Property", "Value"], [
    ("Subjects", "252 (188 PD / 64 Healthy)"),
    ("Recordings", "756 (3 per subject)"),
    ("Raw features", "753 acoustic features per recording"),
    ("Class balance", "74.6% PD / 25.4% Healthy"),
    ("Validation strategy", "5-fold outer / 3-fold inner subject-grouped nested CV"),
], col_widths=[2.2, 3.8])
add_body(doc,
    "The class imbalance (nearly 3 to 1 in favour of Parkinson's recordings) is handled through "
    "class-weighted loss where applicable instead of SMOTE. That choice is backed by a measured "
    "comparison in Chapter 4.5, not a default setting left unexamined."
)

add_subheading(doc, "3.2 Functional Requirements")
fr_rows = [
    ("FR-1", "Accept a dataset sample, manual feature entry, or recorded audio and return a PD/Healthy prediction with probability", "High"),
    ("FR-2", "Select features via a comparative, fold-safe ranking (Chi², ANOVA, mRMR), not a single fixed method", "High"),
    ("FR-3", "Combine six independently tuned base learners through an out-of-fold stacking ensemble", "High"),
    ("FR-4", "Validate every model and every candidate improvement under subject-grouped nested cross-validation", "High"),
    ("FR-5", "Explain every prediction with SHAP and a generated plain-language narrative", "High"),
    ("FR-6", "Log a session-local prediction history", "Medium"),
    ("FR-7", "Guarantee that any exploratory or experimental script cannot modify the deployed model, scaler, or feature list", "High"),
]
add_table(doc, "Table 3.2 Functional Requirements", ["ID", "Requirement", "Priority"], fr_rows,
          col_widths=[0.7, 4.3, 1.0])

add_subheading(doc, "3.3 Non-Functional Requirements")
nfr_rows = [
    ("NFR-1", "A reported accuracy figure must always be accompanied by its fold-to-fold standard deviation", "85.8% ± 3.79% (Chapter 7.1)"),
    ("NFR-2", "No candidate improvement may be claimed without full nested-CV verification or an explicit note that only a preliminary check was run", "Followed for all 26 candidates (Chapter 7)"),
    ("NFR-3", "Prediction and explanation must return within a few seconds for interactive use", "Sub-second for a single stacked prediction"),
    ("NFR-4", "An isolated experiment must be provably unable to alter production artifacts", "SHA-256 hash check before/after every experiment; zero changes detected in every run"),
]
add_table(doc, "Table 3.3 Non-Functional Requirements", ["ID", "Requirement", "Measured Result"], nfr_rows,
          col_widths=[0.7, 3.0, 2.3])

add_subheading(doc, "3.4 Technology Stack")
add_body(doc,
    "Model training and evaluation are built on scikit-learn for the classical base learners and "
    "the stacking framework, and PyTorch for the bagged neural network and, in the extended "
    "campaign, the TabNet, FT-Transformer, and stacked-autoencoder candidates. mRMR, Chi-squared, "
    "and ANOVA feature rankers are swept across k = 5 to 400 inside every fold. SHAP supplies "
    "explainability, with TreeExplainer for tree-based models and KernelExplainer for the "
    "remaining base learners. The backend is a FastAPI service; the frontend is a browser "
    "dashboard in HTML, CSS, and vanilla JavaScript with three tabs, Prediction, Explainability, "
    "History."
)
add_table(doc, "Table 3.4 Core Dependency Versions (requirements.txt)", ["Package", "Version", "Role"], [
    ("pandas", "2.2.3", "Tabular data handling"),
    ("numpy", "2.1.3", "Array operations"),
    ("scikit-learn", "1.9.1", "Base learners, stacking framework, feature selection, metrics"),
    ("imbalanced-learn", "0.14.2", "SMOTE, tested and rejected (Chapter 4.3)"),
    ("mrmr-selection", "0.2.8", "mRMR feature ranking"),
    ("shap", "0.52.0", "Per-prediction explainability"),
    ("matplotlib", "3.9.2", "Figures and comparison charts"),
    ("torch", "2.14.0", "Bagged ANN; extended-campaign deep candidates"),
    ("praat-parselmouth", "unpinned", "Acoustic feature extraction for the live-microphone mode"),
    ("nolds", "unpinned", "Nonlinear dynamics measures (DFA, RPDE)"),
    ("PyWavelets", "unpinned", "Wavelet-domain feature support"),
    ("soundfile", "unpinned", "Audio file I/O"),
    ("fastapi", "unpinned", "REST backend"),
    ("uvicorn", "unpinned", "ASGI server"),
], col_widths=[1.6, 1.3, 3.1])
add_body(doc,
    "scikit-learn, in particular, is pinned at a version substantially newer than when the project "
    "began, since several base-learner and metric APIs changed across minor releases during the "
    "project's lifetime. The pin is kept in requirements.txt instead of left floating, so a fresh "
    "install of this project cannot silently drift to a version whose behaviour no longer matches "
    "the saved nested-CV results."
)

add_subheading(doc, "3.5 System Data Flow")
add_figure(doc, IMG("doc_build/architecture_clean.png"), "Fig. 3.1 System Architecture of NeuroVoice", width_in=5.5)
add_body(doc,
    "A prediction request moves through the system in a fixed order: leakage-safe preprocessing "
    "(StandardScaler fit on training data only), comparative feature selection, the six tuned "
    "base learners, the stacking ensemble's meta-learner, and finally SHAP explainability computed "
    "on the same fitted model. Every candidate improvement tested in Chapter 7 branches off the "
    "same preprocessing stage through its own isolated script and writes only to its own results "
    "folder, never touching the production model shown in this diagram."
)

add_subheading(doc, "3.6 Hardware and Deployment Environment")
add_body(doc,
    "All training and evaluation in this report ran on a local Windows machine, CPU-bound for the "
    "classical base learners and the stacking ensemble, with GPU acceleration used only for the "
    "PyTorch-based candidates when available. A single nested-CV run typically completes in a few "
    "minutes to under an hour depending on how many base learners are being tuned, well within "
    "reach for the quick-check-then-verify workflow used throughout the extended campaign. The web "
    "application runs as a local FastAPI process; no cloud deployment is claimed."
)

add_subheading(doc, "3.7 Error Handling and Edge Cases")
add_bullets(doc, [
    "A malformed or incomplete manual-entry request is rejected with a clear validation error before reaching the model.",
    "An unrecognized model_key in a request returns a 404 instead of silently falling back to a default model.",
    "Live-microphone audio that fails to decode (unsupported codec, empty recording) is rejected with an explicit error; it is never passed to the model as zeros.",
    "A sample index outside the dataset's row range returns a 404, not a silent wraparound.",
])

add_subheading(doc, "3.8 Data Handling Considerations")
add_body(doc,
    "No patient-identifying information beyond the dataset's own anonymized subject IDs is stored "
    "or logged anywhere in the system. Live-microphone recordings are processed in memory for the "
    "duration of a single prediction and are not written to disk. The prediction history is session "
    "-local and is not persisted server-side in the current deployment."
)

add_subheading(doc, "3.9 Use Case Description")
add_body(doc,
    "Figure 3.2 shows the two broad roles the system serves: a clinician or end user running "
    "predictions and reading explanations, and a researcher or developer building, tuning, and "
    "evaluating models."
)
add_figure(doc, IMG("doc_build/usecase_clean.png"), "Fig. 3.2 Use Case Diagram", width_in=5.8)
add_table(doc, "Table 3.5 Primary Use Cases", ["Use Case", "Actor", "Related Requirement"], [
    ("Run a prediction from a dataset sample, manual entry, or recording", "End User", "FR-1"),
    ("View SHAP explanation and plain-language narrative", "End User", "FR-5"),
    ("Review session prediction history", "End User", "FR-6"),
    ("Build, tune, and evaluate a base learner or the stacking ensemble", "Researcher / Developer", "FR-2, FR-3"),
    ("Run an isolated candidate-improvement experiment", "Researcher / Developer", "FR-4, FR-7"),
], col_widths=[2.9, 1.5, 1.6])

add_subheading(doc, "3.9a Detailed Use Case Narrative")
add_body(doc,
    "Run a Prediction from a Dataset Sample. Precondition: the user has the Prediction tab open "
    "and selects a sample row. Main flow: the frontend requests the sample's prediction; the "
    "backend applies the saved scaler and the mRMR-selected 150 features, runs the stacking "
    "ensemble, and computes SHAP values on the same fitted model; the response carries the "
    "prediction, probability, SHAP contributions, and a generated narrative in one call. "
    "Postcondition: the result is shown with its explanation and logged to the session history."
)
add_body(doc,
    "Run a Prediction from a Live Recording. Precondition: the user has granted microphone access "
    "and the Live Microphone tab is open. Main flow: the browser records a short sample and sends "
    "it to the backend; the backend decodes the audio, extracts the smaller feature subset the "
    "live pathway supports, and runs the same stacking pipeline on it. Postcondition: the result "
    "is shown exactly as a dataset-sample result would be, but the UI marks it as experimental, "
    "per the non-goal stated in Chapter 2.2a, so a user cannot mistake it for the validated "
    "753-feature result."
)
add_body(doc,
    "View the Explainability Dashboard. Precondition: a trained model is loaded in the backend. "
    "Main flow: the user opens the Explainability tab; the backend computes SHAP values across a "
    "sample of recordings and returns a global feature-importance ranking and an impact-"
    "distribution view. Postcondition: the user sees which features matter across many "
    "predictions, not only the one currently on screen, which is what makes the dashboard useful "
    "for sanity-checking the model's overall behaviour instead of just one result."
)

add_subheading(doc, "3.9b Class Diagram")
add_body(doc,
    "Figure 3.3 reflects the actual module boundaries in src/: preprocessing, feature selection, "
    "model construction, and explainability each live in their own file and are composed by the "
    "training and prediction pipelines that call them."
)
add_figure(doc, IMG("doc_build/classdiagram_clean.png"), "Fig. 3.3 Class Diagram", width_in=5.8)

add_subheading(doc, "3.9c Sequence Diagram")
add_figure(doc, IMG("doc_build/sequence_clean.png"), "Fig. 3.4 Sequence Diagram of a Prediction Request", width_in=5.8)
add_body(doc,
    "The same scaler, selector, and stacking model objects serve every input mode, dataset sample, "
    "manual entry, and live microphone, so a change to the pipeline cannot accidentally leave one "
    "mode behind the others."
)

add_subheading(doc, "3.10 Traceability from Report to Repository")
add_table(doc, "Table 3.6 Report Section to Repository Location", ["Report Section", "Repository Location"], [
    ("4.1 Preprocessing and splitting", "src/preprocessing.py"),
    ("4.2 Feature selection", "src/feature_selection.py"),
    ("4.3 Base learners and tuning", "src/tuning.py, src/models.py, src/torch_ann.py"),
    ("4.4 Stacking ensemble, nested CV", "src/nested_cv.py, src/nested_cv_full_metrics.py"),
    ("4.6 Explainability", "src/explain.py"),
    ("7.3 Alternative algorithms", "src/check_stack_lightgbm.py, nested_cv_catboost_swap.py, nested_cv_extratrees_swap.py, nested_cv_adaboost_standalone.py"),
    ("7.4 Deep hyperparameter tuning", "src/check_gb_deep_tune.py, src/check_gb_optuna_tune.py"),
    ("7.5 Engineered features", "experiments/feature_engineering/"),
    ("7.6 Subject-level aggregation", "src/check_subject_level_aggregation.py, src/nested_cv_subject_aggregation_verify.py"),
    ("7.9 Paper replication", "experiments/paper_models_pca_svm_sae_svm/, experiments/accuracy_improvement/"),
], col_widths=[2.6, 3.4])

add_subheading(doc, "3.10a Acceptance Test Criteria")
add_table(doc, "Table 3.8 Acceptance Test Criteria", ["Req.", "Pass Condition", "Outcome"], [
    ("FR-1", "Returns prediction + probability for a valid sample, entry, or recording", "Pass, sub-second response"),
    ("FR-2", "Feature subset chosen by a documented comparison, not a default", "Pass, Chapter 4.2"),
    ("FR-3", "Stacking ensemble beats every individual base learner under nested CV", "Pass, Figure 7.1"),
    ("FR-4", "Every model and every candidate improvement nested-CV verified", "Pass, Chapter 7"),
    ("FR-5", "SHAP explanation and narrative present for every prediction", "Pass, Chapter 6"),
    ("FR-6", "Prediction history available within a session", "Pass, Figure 6.3"),
    ("FR-7", "Hash check confirms zero production-file changes after any experiment", "Pass, every experiment this report covers"),
], col_widths=[0.7, 3.3, 2.0])

add_subheading(doc, "3.10b Risk Classification of Each Input Path")
add_body(doc,
    "Table 3.9 sets out how the system treats each category of input it can receive, pulling "
    "together behaviour described across Chapters 4 and 7 into one place instead of leaving a "
    "reader to assemble it from separate sections."
)
add_table(doc, "Table 3.9 Risk Classification of Each Input Path", ["Input", "System Behaviour", "Evidence"], [
    ("Dataset sample (held-out test row)", "Scored by the validated 753-feature pipeline, full SHAP explanation", "Chapter 7.1"),
    ("Manual feature entry", "Same pipeline as a dataset sample; values outside the training range are not separately flagged", "Chapter 3.7"),
    ("Live-microphone recording", "Smaller, separately computed feature subset; marked experimental in the UI", "Chapter 6.4"),
    ("Malformed manual-entry request", "Rejected with a validation error before reaching the model", "Chapter 3.7"),
    ("Unrecognized model_key", "Rejected with 404, not silently defaulted", "Chapter 3.7"),
], col_widths=[1.9, 2.8, 1.3])

add_subheading(doc, "3.11 Comparison with Related Approaches")
add_table(doc, "Table 3.7 Capability Comparison", ["Capability", "Typical Published Work", "NeuroVoice"], [
    ("Subject-grouped validation", "Rarely confirmed", "Verified at every split, every fold"),
    ("Multiple feature selectors compared", "Usually one assumed", "Three compared empirically, per model"),
    ("Explainability", "Rare or unverified", "SHAP on every prediction, plain-language narrative"),
    ("Candidate improvements disclosed when they fail", "Rare", "Twenty-four of twenty-six rejections reported in full"),
    ("Working deployed system", "Rare", "FastAPI + browser dashboard, live-microphone mode"),
    ("Independent replication of a competing published model", "Rare", "Hoq, Uddin & Park (2021) reproduced at two levels of rigor, Chapter 7.9"),
    ("Evaluation-unit experiment (not just model search)", "Not seen in the surveyed literature", "Subject-level aggregation, the one candidate that produced a verified gain"),
], col_widths=[2.1, 2.1, 2.3])

add_subheading(doc, "3.12 Glossary of Project-Specific Terms")
add_body(doc,
    "A short glossary is included here, beyond the formal abbreviation list at the front of this "
    "report, for terms whose meaning is specific to this project and not universally standard."
)
gloss_rows = [
    ("Byte-plot / acoustic feature set", "The 753 pre-extracted acoustic measures per recording (MFCC, TQWT, jitter, shimmer, nonlinear dynamics) supplied by the Sakar et al. dataset"),
    ("Subject-grouped split", "Any train/test or cross-validation split that keeps every recording from one subject on the same side"),
    ("Quick-check", "A single 80/20 subject-grouped split used as a cheap preliminary test before committing to full nested verification"),
    ("Nested cross-validation", "5-fold outer GroupKFold for the honest estimate, 3-fold inner GroupKFold for hyperparameter search, confined to the outer-training partition"),
    ("Recording-level vs. subject-level", "Scoring each of a subject's three recordings separately, versus averaging them into one prediction per subject"),
    ("Verified vs. rejected", "A candidate is verified only after passing full nested-CV evaluation; a candidate that fails a quick check or full verification is rejected and reported as such"),
    ("Near-duplicate leakage", "The inflation in apparent accuracy caused by near-identical recordings of the same subject appearing on both sides of a non-grouped split"),
]
t_gloss = doc.add_table(rows=0, cols=2)
t_gloss.style = "Table Grid"
for a, b in gloss_rows:
    row = t_gloss.add_row().cells
    row[0].text = a; row[1].text = b
    for c in row:
        _set_run(c.paragraphs[0].runs[0], size=Pt(11))
doc.add_paragraph().paragraph_format.space_after = Pt(6)

add_subheading(doc, "3.13 Ethical and Privacy Considerations")
add_body(doc,
    "The Sakar et al. dataset used throughout this project is a publicly released, de-identified "
    "research dataset, each subject is referenced only by an anonymous identifier, with no name, "
    "contact detail, or other directly identifying field in any of the 753 acoustic measures. The "
    "original data collection followed its own institutional consent process before the dataset was "
    "released for research use, and this project neither collects nor stores any identifying "
    "information beyond what a user chooses to submit through the live-microphone or manual-entry "
    "modes described in Chapter 6, both of which run locally and are not persisted beyond the "
    "session's own prediction-history view."
)
add_body(doc,
    "A tool like NeuroVoice sits close enough to a clinical question that its limits need to be "
    "stated plainly, not left implicit. The system is a screening aid built and evaluated on "
    "a single, fairly homogeneous research dataset. It is not a diagnostic instrument, has not been "
    "validated against a clinician's assessment, and a Parkinson's diagnosis in practice depends on "
    "far more than a short voice recording. The dashboard built in Chapter 6 reflects this directly. "
    "Every prediction is shown with its probability and a SHAP-based explanation instead of a bare "
    "label, so a user sees the basis for a result instead of a single authoritative-looking output. "
    "Whether such a tool is used by a clinician for an initial screen or by a researcher comparing "
    "methods, that framing, as a decision-support signal and not a verdict, is the right way to "
    "read every number in this report, including the strongest ones in Chapter 7."
)

add_subheading(doc, "3.14 Scalability and Operational Considerations")
add_body(doc,
    "The deployed ensemble answers a single prediction request in under a second on ordinary CPU "
    "hardware, as shown in the Chapter 6 walkthrough, which is small enough that latency was never a "
    "design constraint during development. FastAPI's native support for asynchronous request "
    "handling means a single running instance can serve several concurrent prediction requests "
    "without them queuing behind one another, since the six base learners and the meta-learner are "
    "all comparatively lightweight classical models, not a large neural network that would "
    "need batching or a GPU to stay responsive under load."
)
add_body(doc,
    "Scaling beyond a single instance would follow the same pattern as any stateless FastAPI "
    "service, running several worker processes behind a load balancer, since every prediction is "
    "self-contained and the model artifacts are read-only once loaded. The one component that would "
    "need more thought at real scale is the prediction-history view described in Chapter 6, which "
    "this project keeps local and per-session; a production deployment serving many users would need "
    "a proper per-user store behind it, which was out of scope for a project whose primary claim "
    "concerns the model's validated accuracy, not its deployment architecture."
)

print("content_part4 (Chapter 3) loaded OK")
