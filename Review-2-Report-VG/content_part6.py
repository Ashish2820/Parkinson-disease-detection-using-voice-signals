# -*- coding: utf-8 -*-
"""Chapter 5: Schedule, Tasks and Milestones; Chapter 6: Project Demonstration."""
import os

# ======================================================= CHAPTER 5
start_chapter(doc, 5, "Schedule, Tasks and Milestones")
add_body(doc,
    "The project did not proceed as a single pass from start to finish. The baseline pipeline was "
    "built and validated first, and the extended rigor campaign that makes up most of Chapter 7 "
    "came afterward, in direct response to the question of whether the validated baseline could "
    "actually be improved. Table 5.1 lists the work in the order it was substantially completed."
)
plan_rows = [
    ("1. Data pipeline", "Dataset verification, subject-grouped splitting, preprocessing", "Completed"),
    ("2. Feature selection", "Chi², ANOVA, mRMR compared across k = 5–400", "Completed"),
    ("3. Base learners and stacking", "Six models tuned, out-of-fold stacking ensemble, nested CV harness", "Completed"),
    ("4. Explainability", "SHAP explainer dispatch, plain-language narrative generation", "Completed"),
    ("5. Deployment", "FastAPI backend, browser dashboard, live-microphone mode", "Completed"),
    ("6. Original rigor pass", "Fifteen candidate improvements tested under full nested CV", "Completed"),
    ("7. Extended campaign", "Eleven further candidates: alternative algorithms, deep tuning, engineered features, paper replication, subject-level aggregation", "Completed"),
    ("8. Documentation", "Results consolidation, this report", "Completed"),
]
add_table(doc, "Table 5.1 Project Schedule and Milestones", ["Phase", "Key Activities", "Status"], plan_rows,
          col_widths=[1.6, 3.4, 1.0])
add_body(doc,
    "Phase 6 and Phase 7 are where most of the project's actual learning happened. Several "
    "candidates in Phase 7, the LightGBM swap in particular, looked promising on a quick check and "
    "were reversed once fully verified. That is the exact pattern the quick-check-then-verify "
    "discipline exists to catch before it reaches a report as a false claim."
)

add_subheading(doc, "5.1 Milestone Checkpoints")
add_table(doc, "Table 5.1a Milestone Checkpoints", ["Checkpoint", "Demonstrable Artifact"], [
    ("Review 1", "Problem statement, literature survey, proposed architecture"),
    ("Mid-review", "Working stacking ensemble with a baseline accuracy, before explainability or the extended campaign existed"),
    ("Review 2", "Full model (classification, feature selection, explainability) with measured, disclosed results"),
    ("Extended campaign", "Twenty-six candidate improvements tested, two adopted, documented with evidence"),
    ("Final review", "This report, consolidated and re-verified"),
], col_widths=[1.6, 4.4])

add_subheading(doc, "5.2 Week-by-Week Breakdown")
wk_rows = [
    ("1–2", "Literature survey, problem statement, dataset verification"),
    ("3–4", "Leakage-safe preprocessing, subject-grouped splitting, integrity checks"),
    ("5–6", "Feature-selection sweep (Chi², ANOVA, mRMR) across k=5–400"),
    ("7–8", "Base-learner tuning, stacking ensemble, out-of-fold construction"),
    ("9", "Nested cross-validation harness; first validated baseline result"),
    ("10", "SHAP explainability, plain-language narrative generator"),
    ("11–12", "FastAPI backend, browser dashboard, live-microphone mode"),
    ("13–14", "Original fifteen-candidate rigor pass (SMOTE, member swaps, calibration, threshold tuning)"),
    ("15", "Oxford-dataset and 16-feature Sakar-control replication against the base paper's claim"),
    ("16", "Alternative algorithms: LightGBM, CatBoost, ExtraTrees, AdaBoost"),
    ("17", "Deep-learning candidates: TabNet, FT-Transformer"),
    ("18", "Deep hyperparameter tuning: RandomizedSearchCV wide grid, then Optuna"),
    ("19", "Widened hyperparameter search across all five tunable base learners"),
    ("20", "Engineered-feature design and preliminary check (41 features)"),
    ("21", "Two-dataset compatibility investigation (UCI Telemonitoring, UCI 301)"),
    ("22", "PCA-SVM / SAE-SVM replication, both fixed-hyperparameter and nested-tuning passes"),
    ("23", "Subject-level aggregation, preliminary check then full nested-CV verification"),
    ("24", "Results consolidation, this report"),
]
add_table(doc, "Table 5.2a Week-by-Week Activity Breakdown", ["Week(s)", "Activities"], wk_rows,
          col_widths=[1.0, 5.0])
add_body(doc,
    "The sequencing in Table 5.2a is not a clean waterfall in practice. Weeks 13 through 23 each "
    "returned to a question the previous week's result raised, instead of moving on to a fixed next "
    "item on a list. Week 16's promising LightGBM quick-check result, for instance, is what "
    "prompted Week 18's decision to test whether wider search helped more generally, rather than "
    "just stopping once one candidate looked good."
)

add_subheading(doc, "5.3 Base-Paper Comparison Timeline")
add_body(doc,
    "Table 5.3a places the base-paper replication and the main rigor milestones on one timeline, "
    "since the Oxford-dataset result in particular was referenced repeatedly in later chapters and "
    "is worth seeing in sequence rather than only at the point where it first appears."
)
bp_rows = [
    ("Base paper's own claim (Khan et al., 2025)", "98.86% accuracy, single 70/30 split, Oxford dataset"),
    ("This project's replication, same dataset, subject-grouped nested CV", "82.21% ± 14.96%"),
    ("This project's own Sakar-dataset baseline, same honest protocol", "85.82% ± 3.79%"),
    ("This project's own best verified result, subject-level aggregation", "88.48% ± 4.27%"),
]
add_table(doc, "Table 5.3a Base-Paper Comparison Timeline", ["Stage", "Result"], bp_rows, col_widths=[3.6, 2.4])
add_body(doc,
    "Read top to bottom, the table tells a consistent story. An unverified single-split claim "
    "sits well above what subject-grouped validation supports on the identical data, this "
    "project's own carefully validated baseline settles in a comparable, credible range, and the "
    "one improvement that survived scrutiny moved the number up again without ever approaching "
    "the original, ungrouped claim."
)

add_subheading(doc, "5.4 Risk Register")
risk_rows = [
    ("A quick-split result looking better than it is", "High, would overstate a candidate's real value", "Every candidate required full nested-CV verification before being trusted; caught LightGBM, Random Forest, and XGBoost swaps that looked promising but reversed"),
    ("Wider hyperparameter search quietly overfitting the inner folds", "Medium, could have shipped a worse model as an 'improvement'", "Tested twice with two different search methods; both agreed it backfired, treated as a finding instead of a dead end"),
    ("A candidate dataset turning out incompatible or leaky", "Medium, wasted integration effort", "Two datasets investigated in isolation before any integration attempt; both found unsuitable and never merged"),
    ("An isolated experiment accidentally modifying the production model", "High, would corrupt a validated deployment", "SHA-256 hash check on every production artifact before and after every experiment; zero changes in every run"),
]
add_table(doc, "Table 5.4 Risk Register", ["Risk", "Impact", "Mitigation Taken"], risk_rows,
          col_widths=[1.8, 1.7, 2.5])

add_subheading(doc, "5.5 Resource Plan")
add_body(doc,
    "This project was carried out by a single student under one faculty guide, which shaped the "
    "schedule toward sequential, build-then-measure iterations instead of parallel workstreams. "
    "The student was responsible for design, implementation, training, evaluation, and this "
    "report; the guide's role was periodic review, particularly at the points in Table 5.2a where a "
    "measurement, the LightGBM quick-check reversal, the widened-search result, prompted a return "
    "to a question that had seemed settled. No specialized hardware was required beyond a local "
    "CPU and, where available, a consumer GPU for the deep-learning candidates; the dataset is "
    "publicly available at no cost, and the full technology stack is open-source, so the project "
    "needed no budget beyond the student's own time and compute."
)

add_subheading(doc, "5.6 Project Deliverables")
add_bullets(doc, [
    "The deployed stacking ensemble, its saved scaler and feature list.",
    "Reproducible evaluation scripts and saved result files for every measured claim in Chapter 7.",
    "A working FastAPI backend and browser dashboard, runnable locally.",
    "This report, documenting the design, the evidence, and the rejected candidates alongside the adopted ones.",
])
add_body(doc,
    "Each deliverable above can actually be checked. The saved model can be "
    "re-evaluated with the scripts listed alongside it in Table 3.6, the scripts regenerate the "
    "same result files already cited throughout Chapter 7, and the web application can be run "
    "locally and exercised exactly as shown in Chapter 6. That reproducibility was treated as a "
    "deliverable in its own right, not an afterthought added once the report was already written."
)

# ======================================================= CHAPTER 6
start_chapter(doc, 6, "Project Demonstration")
add_body(doc,
    "This chapter walks through NeuroVoice as it actually runs, using genuine captures of the live "
    "system instead of mockups."
)

add_subheading(doc, "6.1 Prediction Walkthrough")
add_body(doc,
    "A user selects a dataset sample, enters feature values manually, or records a short live "
    "microphone sample. Within about a second the result card shows the predicted label, its "
    "probability, and a SHAP-ranked explanation panel."
)
add_figure(doc, ASSET("prediction_screenshot_real.png"), "Fig. 6.1 Prediction Tab, Live System", width_in=5.8)

add_subheading(doc, "6.2 Explainability Dashboard")
add_body(doc,
    "The explainability tab shows global SHAP feature importance and an impact-distribution view "
    "across a sample of recordings, letting a user see which features matter across many "
    "predictions, not just one."
)
add_figure(doc, IMG("doc_build/shots/explainability.png"), "Fig. 6.2 Explainability Dashboard", width_in=5.8)

add_subheading(doc, "6.3 History")
add_body(doc,
    "Every prediction made during a session is logged to a history view, so a result is not lost "
    "the moment the page is reloaded within that session."
)
add_figure(doc, IMG("doc_build/shots/history.png"), "Fig. 6.3 History View", width_in=5.8)

add_subheading(doc, "6.4 Live Microphone Mode")
add_body(doc,
    "The live-microphone mode records audio directly in the browser and recomputes the subset of "
    "acoustic features that can actually be extracted from raw audio in real time. It is clearly "
    "marked as a smaller, experimental mode and not the validated 753-feature pipeline, "
    "consistent with the non-goal stated in Chapter 2.2a."
)
add_figure(doc, IMG("doc_build/shots/live_mic_check.png"), "Fig. 6.4 Live Microphone Mode", width_in=5.8)

add_subheading(doc, "6.4a Step-by-Step Prediction Walkthrough")
add_bullets(doc, [
    "The user opens the Prediction tab and picks a dataset sample, types feature values manually, or records a short live sample; no separate setup step is required for any of the three.",
    "The request reaches the backend, which applies the saved scaler and the mRMR-selected 150 features before the model ever sees the input.",
    "The stacking ensemble produces a prediction and a probability; the same fitted model's activations feed the SHAP explainer in the same call.",
    "The result card shows the label, the probability, the ranked SHAP contributions, and the generated plain-language sentence together, not as separate requests.",
    "The prediction is appended to the session history automatically, with no extra action needed from the user.",
])

add_subheading(doc, "6.4b API and Module Summary")
add_table(doc, "Table 6.1 Backend Endpoint Summary", ["Endpoint", "Purpose"], [
    ("GET /api/predict/sample/{idx}", "Predict on a held-out dataset row by index"),
    ("POST /api/predict/manual", "Predict on manually entered feature values"),
    ("POST /api/predict/audio", "Predict on a recorded or uploaded audio sample"),
    ("GET /api/explain/global", "Global SHAP feature-importance summary across sampled recordings"),
    ("GET /api/dataset/manual-defaults", "Default feature values for the manual-entry form"),
], col_widths=[2.6, 3.4])

add_subheading(doc, "6.5 Testing Strategy")
add_body(doc,
    "Every model and every candidate improvement was evaluated only under the full nested-CV "
    "protocol, never a single train/test split trusted as a final number. Before and after every "
    "experiment, SHA-256 hashes of every production artifact, the saved model, scaler, and feature "
    "list, were compared; a zero-diff result was required before any claim from that experiment was "
    "reported. The web application's prediction, explanation, and history features were each "
    "exercised directly against the running backend; none of it was assumed to work from the code "
    "alone."
)

print("content_part6 (Chapters 5-6) loaded OK")
