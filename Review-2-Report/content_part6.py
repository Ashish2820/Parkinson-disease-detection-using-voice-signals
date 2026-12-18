# -*- coding: utf-8 -*-
"""Chapters 8-10: Software Requirements, System Architecture, UML Diagrams."""

# ======================================================= CHAPTER 8
start_chapter(doc, 8, "Software Requirements")
add_subheading(doc, "8.1 Functional Requirements")
add_bullets(doc, [
    "Dataset Input: The system shall accept Parkinson's disease voice-signal features and load the dataset for processing.",
    "Leakage-Safe Preprocessing: The system shall handle missing values, standardize features, and perform subject-grouped train/test and cross-validation splitting.",
    "Feature Selection: The system shall apply Chi-squared, mRMR, and ANOVA techniques and compare feature subsets across k = 5–400 to determine the optimal subset.",
    "Class Imbalance Handling: The system shall evaluate SMOTE and class-weighting strategies and adopt whichever is verified to actually help under nested CV.",
    "Machine Learning Classification: The system shall train, tune, and compare six base learners and combine them via a stacking ensemble.",
    "Explainable AI: The system shall use SHAP to explain predictions by identifying the contribution of individual voice features, and present this as a plain-language narrative.",
    "Prediction and Result: The system shall predict Parkinson's Disease vs. Healthy for a given voice input (dataset sample, manual entry, or recorded audio) and display the prediction with its SHAP-based explanation.",
    "Deployment: The system shall expose the above functionality through a web application accessible via a browser.",
    "History: The system shall log past predictions so results can be revisited and compared.",
    "Extended Verification: The system's experimentation harness shall support isolated, read-only candidate-improvement experiments that cannot modify the production model, scaler, feature list, or deployed artifacts.",
])
add_subheading(doc, "8.2 Non-Functional Requirements")
add_bullets(doc, [
    "Accuracy: The system shall report honestly validated performance (nested CV mean ± standard deviation), not single-split optimistic figures.",
    "Performance: The system shall process a voice sample, run inference, and generate a SHAP explanation within a few seconds in the deployed web application.",
    "Usability: The system shall present prediction and explanation results through a simple, clinician-readable interface.",
    "Reliability: The system shall produce consistent results for the same input and trained model.",
    "Maintainability: The system shall be modular, so preprocessing, feature selection, classification, and explainability components can be updated independently.",
    "Scalability: The system shall support larger datasets, additional features, and new classifiers in future development.",
    "Interpretability: The system shall provide understandable SHAP-based explanations for every prediction.",
    "Isolation: Any exploratory or experimental component shall be verifiably incapable of writing to, or otherwise altering, the files that define the deployed model's behavior.",
])
add_subheading(doc, "8.3 Hardware and Software Environment")
add_table(doc, "Table 8.1 Hardware and Software Environment", ["Category", "Details"], [
    ("Language / ML framework", "Python, scikit-learn, PyTorch (bagged ANN, SAE), SHAP"),
    ("Data processing", "pandas, NumPy, joblib"),
    ("Feature selection", "mRMR, Chi-squared and ANOVA (scikit-learn / mrmr implementations)"),
    ("Hyperparameter search", "scikit-learn RandomizedSearchCV; Optuna (Bayesian/TPE) for extended-campaign deep tuning"),
    ("Backend", "FastAPI, Uvicorn, librosa + soundfile + PyAV (live-microphone audio)"),
    ("Frontend", "HTML, CSS, vanilla JavaScript — dark-themed dashboard, no build step"),
    ("Training hardware", "Local CPU training (nested CV is compute-bound but tractable at this dataset size)"),
    ("Local hardware", "Windows, browser-based web application"),
], col_widths=[1.9, 4.1])

add_subheading(doc, "8.4 Requirements Traceability")
add_body(doc,
    "Table 8.2 maps each functional requirement in Section 8.1 to the source module(s) that "
    "implement it, so that every stated requirement can be located in the actual codebase rather "
    "than remaining an abstract statement."
)
trace_rows = [
    ("Dataset Input", "src/preprocessing.py (load_dataset, DATASET_REGISTRY)"),
    ("Leakage-Safe Preprocessing", "src/preprocessing.py (split_features_target_groups, group_train_test_split_scaled)"),
    ("Feature Selection", "src/feature_selection.py (get_ranking, mRMR/Chi²/ANOVA dispatch)"),
    ("Class Imbalance Handling", "src/balancing.py (balance_with_smote); class_weight passed via src/tuning.py"),
    ("Machine Learning Classification", "src/models.py, src/tuning.py, src/torch_ann.py, src/nested_cv_full_metrics.py"),
    ("Explainable AI", "src/explain.py (make_explainer, narrative_for)"),
    ("Prediction and Result", "webapp/backend/main.py (/api/predict/sample, /manual, /audio)"),
    ("Deployment", "webapp/backend/main.py (FastAPI app), webapp/frontend/ (dashboard)"),
    ("History", "webapp/frontend/app.js (session-local prediction log)"),
    ("Extended Verification", "src/check_*.py, experiments/*/ (isolated, read-only experiment scripts)"),
]
add_table(doc, "Table 8.2 Functional Requirement to Implementation Traceability",
          ["Requirement", "Implementing Module(s)"], trace_rows, col_widths=[2.0, 4.0])
add_body(doc,
    "This traceability was exercised directly, not merely documented after the fact: every row in "
    "Table 11.2's API test suite corresponds to one or more rows here, and the experiment-isolation "
    "hash check described in Appendix A.4 was run before and after every script listed against "
    "“Extended Verification,” confirming that satisfying that requirement does not come at "
    "the cost of any other row in this table."
)

# ======================================================= CHAPTER 9
start_chapter(doc, 9, "System Architecture")
add_body(doc,
    "Figure 9.1 shows the as-built system architecture: a leakage-safe preprocessing pipeline "
    "feeding comparative feature selection, six independently tuned base learners, a stacking "
    "ensemble validated under nested cross-validation, SHAP explainability, and a deployed "
    "prediction interface. The extended-campaign experiments of Chapter 11, Section 11.6 are "
    "deliberately drawn outside this core diagram: each one is an isolated, read-only branch that "
    "consumes the same leakage-safe preprocessing stage but writes to its own experiment directory "
    "and never touches the production model, scaler, or feature list shown here."
)
add_figure(doc, IMG("doc_build/architecture_clean.png"), "Fig. 9.1 NeuroVoice System Architecture (as implemented)", width_in=5.6)

add_subheading(doc, "9.1 Architectural Design Rationale")
add_body(doc,
    "Three architectural decisions in Figure 9.1 are worth calling out explicitly, because each "
    "directly embodies a methodological lesson from this project's own experimentation rather than "
    "being an arbitrary structural choice. First, leakage-safe preprocessing is drawn as a single, "
    "shared stage that both the production pipeline and every extended-campaign experiment branch "
    "from, rather than being reimplemented separately in each experiment — every script in "
    "Chapter 11, Section 11.6 imports src/preprocessing.py's split_features_target_groups rather than "
    "re-deriving its own subject-grouping logic, specifically to avoid a class of bug where a subtly "
    "different, independently written grouping function silently reintroduces the leakage the whole "
    "project exists to prevent."
)
add_body(doc,
    "Second, feature selection and base-learner tuning are drawn as happening strictly inside the "
    "nested cross-validation box, not before it, which is a deliberately stricter arrangement than "
    "many published pipelines in this exact research area use: fitting a feature selector once on "
    "the whole dataset and only then cross-validating the classifier leaks test-fold information into "
    "the selected feature set, inflating the reported accuracy in a way that is easy to miss because "
    "the model itself never directly sees test labels."
)
add_body(doc,
    "Third, the explainability path (SHAP) is drawn as a tap on the same stacked prediction rather "
    "than a separate model, meaning the explanation a clinician sees is guaranteed to be an account "
    "of the exact deployed model's actual reasoning, not a simplified surrogate model's approximation "
    "of it — the one necessary compromise, disclosed in Chapter 4, is that KernelExplainer "
    "approximates rather than exactly computes this account for five of the stack's six base "
    "learners."
)

# ======================================================= CHAPTER 10
start_chapter(doc, 10, "UML Diagrams")
add_subheading(doc, "10.1 Use Case Diagram")
add_figure(doc, IMG("doc_build/usecase_clean.png"), "Fig. 10.1 Use Case Diagram", width_in=5.8)

add_subheading(doc, "10.2 Class Diagram")
add_body(doc,
    "The class diagram is derived from the source code: the preprocessing, feature-selection, "
    "model, and explainability classes in src/, and the prediction pipeline that composes them."
)
add_figure(doc, IMG("doc_build/classdiagram_clean.png"), "Fig. 10.2 Class Diagram", width_in=5.8)

add_subheading(doc, "10.3 Sequence Diagram — Prediction Request")
add_body(doc,
    "Figure 10.3 traces a single dataset-sample prediction request end to end: the browser calls the "
    "FastAPI backend, which runs the request through the scaler and mRMR selector, the stacking "
    "ensemble, and the SHAP explainer, before returning the prediction, probability, SHAP "
    "contributions, and plain-language narrative as one JSON response. The same pipeline (scaler "
    "→ selector → stacking model → SHAP) serves all three input modes: dataset sample, "
    "manual feature entry, and live-microphone audio."
)
add_figure(doc, IMG("doc_build/sequence_clean.png"), "Fig. 10.3 Sequence Diagram of a Prediction Request", width_in=5.8)

add_subheading(doc, "10.4 Reading the Diagrams Together")
add_body(doc,
    "The three UML diagrams in this chapter describe the same system from three complementary "
    "angles, and are best read in sequence rather than independently. The use case diagram (Figure "
    "10.1) separates the system's two user roles — a clinician or end user who runs predictions "
    "and views explanations, and an ML researcher/developer who builds, tunes, and evaluates models "
    "— which maps directly onto this report's own two-part structure: Chapters 7–10 describe "
    "the researcher-facing methodology and architecture, while Chapter 11's screenshots (Figures "
    "11.1–11.3) show the clinician-facing result. The class diagram (Figure 10.2) is deliberately "
    "drawn at the level of the actual src/ module boundaries described in Section 7.21 rather than "
    "as an idealized object model, so that a reader moving from this diagram to the source code finds "
    "the same names and the same responsibilities in both places. The sequence diagram (Figure 10.3) "
    "then shows how those same classes cooperate at request time, making explicit that the "
    "evaluation-time pipeline (Chapter 11) and the prediction-time pipeline (this figure) share the "
    "scaler, feature selector, and stacking model as the same fitted objects, not separately "
    "retrained copies that could drift apart."
)

print("content_part6 (Chapters 8-10) loaded OK")
