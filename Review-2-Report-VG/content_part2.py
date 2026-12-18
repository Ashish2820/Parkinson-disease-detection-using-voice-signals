# -*- coding: utf-8 -*-
"""Acknowledgement, Executive Summary, TOC, List of Figures/Tables,
Abbreviations, Symbols."""

heading_center("ACKNOWLEDGEMENT")
plain(
    "I want to thank my project guide, Dr. Uma K, School of Computer Science Engineering and "
    "Information Systems, VIT Vellore, for her guidance through every stage of this project. She "
    "never let me accept whatever number a script first printed without checking it, and that habit "
    "ended up shaping the whole approach this report takes."
)
plain(
    "I would also like to thank Honorable Chancellor Dr. G Viswanathan; Vice Presidents Dr. Sankar "
    "Viswanathan and Dr. Sekar Viswanathan; Vice Chancellor Dr. V. S. Kanchana Bhaaskaran; "
    "Pro-Vice Chancellor Dr. Partha Sharathi Mallick; and Registrar Dr. Jayabarathi T."
)
plain(
    "My thanks go to Dean Dr. Daphne Lopez, School of Computer Science Engineering and Information "
    "Systems; Head of Department Dr. Thanapal P; MTech Software Engineering Project Coordinators "
    "Dr. Thilagavathi M and Dr. Brijendra Singh; and the faculty and staff who supported this work "
    "throughout the semester."
)
plain(
    "Finally, I thank my parents and friends for encouraging me to see this project through, and "
    "everyone who helped along the way, directly or otherwise."
)
plain("Place: Vellore", justify=False, space_after=2)
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
r = p.add_run("Ashish A"); _set_run(r, size=Pt(12), bold=True)
doc.add_page_break()

heading_center("EXECUTIVE SUMMARY")
plain(
    "NEUROVOICE detects Parkinson's disease from sustained-vowel voice recordings using a stacking "
    "ensemble of six classical and deep-learning base learners, trained and evaluated on the Sakar "
    "et al. dataset (756 recordings, 252 subjects, 753 acoustic features). Subject-grouped validation "
    "is the central discipline behind every result in this report. Every split, including every "
    "cross-validation fold, keeps a subject's three recordings together, so the model is never "
    "scored on a person it has partly already seen. Under full 5-fold subject-grouped nested "
    "cross-validation, the deployed ensemble reaches 85.8% accuracy and 90.9% F1-score. The fold-to-"
    "fold standard deviation, 3.79 points, is reported openly instead of being hidden behind a "
    "single clean-looking number."
)
plain(
    "Beyond this baseline, the project ran an extended search for real improvement. Four alternative "
    "gradient-boosting and tree-ensemble algorithms were tried, along with two deep tabular "
    "architectures (TabNet, FT-Transformer), two separate hyperparameter-search strategies, a set of "
    "41 engineered acoustic features, an independently published PCA-SVM/SAE-SVM approach replicated "
    "under two levels of rigor, and a two-dataset compatibility check. Twenty-six candidates were "
    "tested this way. Only two produced a verified gain: a bagged PyTorch neural network base "
    "learner, now part of the deployed model, and subject-level prediction aggregation, which "
    "averages a subject's three recordings into one decision and lifts accuracy to 88.5% and F1 to "
    "92.7% without changing the model itself. Every other candidate is reported as a rejection, with "
    "the evidence that ruled it out."
)
plain(
    "The system is delivered as a working web application built with FastAPI and a browser "
    "dashboard, supporting dataset-sample, manual-entry, and live-microphone prediction, SHAP-based "
    "explanation in plain language, and a prediction history. This report documents the design, the "
    "full evidence behind every claim, and the limitations the project found in its own work, not "
    "just the results that happen to look good."
)
doc.add_page_break()

heading_center("CONTENTS")
add_toc_field(doc)
doc.add_page_break()

heading_center("List of Figures")
fig_rows = [
    ("3.1", "System Architecture of NeuroVoice", "15"),
    ("3.2", "Use Case Diagram", "17"),
    ("3.3", "Class Diagram", "19"),
    ("3.4", "Sequence Diagram of a Prediction Request", "20"),
    ("4.1", "Best F1-Score vs. Number of Selected Features", "25"),
    ("4.2", "Model Comparison Under Nested CV at k=30 (mRMR)", "27"),
    ("4.3", "Model Comparison Under Nested CV at k=400 (mRMR)", "28"),
    ("6.1", "Prediction Tab, Live System", "40"),
    ("6.2", "Explainability Dashboard", "41"),
    ("6.3", "History View", "42"),
    ("6.4", "Live Microphone Mode", "42"),
    ("7.1", "Individual Models vs. Stacking Ensemble, Nested CV", "45"),
    ("7.2", "Stacking Ensemble Confusion Matrix, 80/20 Split", "46"),
    ("7.3", "UCI-301 Class Balance, by Recording and by Subject", "52"),
    ("7.4", "UCI-301 Recordings per Subject, Train and Test", "52"),
    ("7.5", "Baseline Confusion Matrices Across 5 Folds (UCI-301)", "53"),
    ("7.6", "PCA-SVM Replication Confusion Matrix (Fold 5)", "55"),
    ("7.7", "SAE-SVM Replication Confusion Matrix (Fold 5)", "55"),
]
add_plain_list(doc, ["Figure No.", "Title", "Page No."], [0.9, 5.3], fig_rows, [0.9, 5.3])
doc.add_page_break()

heading_center("List of Tables")
tab_rows = [
    ("2.1", "Literature Survey Summary", "6"),
    ("3.1", "Dataset Summary", "12"),
    ("3.2", "Functional Requirements", "12"),
    ("3.3", "Non-Functional Requirements", "13"),
    ("3.4", "Core Dependency Versions", "13"),
    ("4.1", "Training Configuration", "26"),
    ("4.2", "Summary of Key Design Decisions", "32"),
    ("5.1", "Project Schedule and Milestones", "36"),
    ("5.4", "Risk Register", "38"),
    ("7.1", "Per-Fold Results of the Deployed Stacking Ensemble", "44"),
    ("7.6", "Subject-Level Aggregation, Nested-CV Summary", "50"),
    ("7.8", "Summary of All Headline Results", "61"),
    ("7.9", "Figure-to-Claim Traceability Map", "63"),
    ("8.1", "Statement of Contribution", "65"),
]
add_plain_list(doc, ["Table No.", "Title", "Page No."], [0.9, 5.3], tab_rows, [0.9, 5.3])
doc.add_page_break()

heading_center("List of Abbreviations")
abbr = [
    ("AI", "Artificial Intelligence"), ("ML", "Machine Learning"), ("DL", "Deep Learning"),
    ("PD", "Parkinson's Disease"), ("ANN", "Artificial Neural Network"),
    ("KNN", "K-Nearest Neighbors"), ("SVM", "Support Vector Machine"),
    ("SHAP", "SHapley Additive exPlanations"), ("CV", "Cross-Validation"),
    ("mRMR", "Minimum Redundancy Maximum Relevance"), ("PCA", "Principal Component Analysis"),
    ("SAE", "Stacked Autoencoder"), ("SMOTE", "Synthetic Minority Over-sampling Technique"),
    ("MFCC", "Mel-Frequency Cepstral Coefficient"), ("TQWT", "Tunable-Q Wavelet Transform"),
    ("DFA", "Detrended Fluctuation Analysis"), ("RPDE", "Recurrence Period Density Entropy"),
    ("PPE", "Pitch Period Entropy"), ("ROC", "Receiver Operating Characteristic"),
    ("AUC", "Area Under the Curve"), ("F1", "F1-Score"),
    ("API", "Application Programming Interface"), ("REST", "Representational State Transfer"),
    ("JSON", "JavaScript Object Notation"), ("UI", "User Interface"),
    ("UCI", "University of California, Irvine Machine Learning Repository"),
    ("TPE", "Tree-structured Parzen Estimator"), ("FNR", "False Negative Rate"),
    ("FPR", "False Positive Rate"),
]
add_plain_list(doc, [], [], abbr, [1.8])
doc.add_page_break()

heading_center("Symbols and Notations")
sym = [
    ("k", "Number of features selected by a feature-selection ranker"),
    ("TP, TN, FP, FN", "True Positive, True Negative, False Positive, False Negative counts"),
    ("σ", "Standard deviation, reported as mean ± σ across outer folds"),
    ("λ", "L1 sparsity coefficient used in the stacked-autoencoder replication"),
    ("p(PD)", "Model's predicted probability of the Parkinson's Disease class"),
    ("n", "Number of recordings or subjects in a given split"),
]
add_plain_list(doc, [], [], sym, [1.8])

print("content_part2 (front matter) loaded OK")
