# -*- coding: utf-8 -*-
"""Acknowledgement, Executive Summary, TOC, List of Figures/Tables,
Abbreviations, Symbols, and Chapters 1-4. Imported by build_main.py after
content.py (which must run first and leaves `doc` in the namespace)."""

# ---- ACKNOWLEDGEMENT ----
heading_center("ACKNOWLEDGEMENT")
plain(
    "It is my pleasure to express my deep sense of gratitude to my project guide Dr. UMA K, "
    "Associate Professor Grade 1, School of Computer Science Engineering and Information Systems, "
    "Vellore Institute of Technology, Vellore, for her constant guidance and continual encouragement "
    "throughout this project. Her insistence on honest, leakage-aware validation rather than "
    "optimistic single-split numbers shaped the entire methodology of this work."
)
plain(
    "I would like to express my heartfelt gratitude to Honorable Chancellor Dr. G Viswanathan; "
    "respected Vice Presidents Dr. Sankar Viswanathan, Dr. Sekar Viswanathan; Vice Chancellor "
    "Dr. V. S. Kanchana Bhaaskaran; Pro-Vice Chancellor Dr. Partha Sharathi Mallick; and Registrar "
    "Dr. Jayabarathi T."
)
plain(
    "My whole-hearted thanks to Dean Dr. Daphne Lopez, School of Computer Science Engineering and "
    "Information Systems; Head, Department of Software and Systems Engineering Dr. Thanapal P; "
    "MTech - Software Engineering Project Coordinators Dr. Thilagavathi M and Dr. Brijendra Singh; "
    "SCORE School Project Coordinator Dr. Karthikeyan P; and all faculty and staff who supported "
    "this work."
)
plain(
    "It is indeed a pleasure to thank my parents and friends who encouraged me to take up and "
    "complete this project successfully. I express my gratitude to everyone who helped, directly "
    "or indirectly, toward its successful completion."
)
plain("Place: Vellore", justify=False, space_after=2)
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
r = p.add_run("Ashish A"); _set_run(r, size=Pt(12), bold=True)
doc.add_page_break()

# ---- EXECUTIVE SUMMARY ----
heading_center("EXECUTIVE SUMMARY")
plain(
    "NEUROVOICE is a leakage-safe, explainable machine-learning framework for detecting Parkinson's "
    "disease from sustained-vowel voice recordings. Built and evaluated on 756 recordings from 252 "
    "subjects (753 acoustic features per recording), the pipeline combines three compared "
    "feature-selection techniques (Chi-squared, ANOVA, mRMR), six independently tuned base learners "
    "(KNN, Decision Tree, Logistic Regression, SVM, Gradient Boosting, and a bagged PyTorch ANN), and "
    "a stacking ensemble with an out-of-fold Logistic Regression meta-learner. Every split, including "
    "every cross-validation fold, is grouped by subject and verified to have zero subject-ID overlap, "
    "eliminating the recording-level leakage that silently inflates many published results on this "
    "same family of datasets. The final model reaches 85.8% accuracy and 90.9% F1-score under full "
    "5-fold subject-grouped nested cross-validation (±3.79% fold-to-fold accuracy standard "
    "deviation). Beyond the original fifteen candidate improvements evaluated for Review-2, this "
    "report documents an extended campaign of eleven further rigorously verified experiments — "
    "alternative base learners, deep hyperparameter tuning, candidate engineered acoustic features, "
    "an independent replication of a published PCA-SVM/SAE-SVM approach, and subject-level prediction "
    "aggregation — bringing the total to twenty-six independently verified candidate improvements, "
    "of which subject-level aggregation of a subject's three recordings is the one genuine additional "
    "gain found, raising accuracy to 88.5% without altering the underlying model. SHAP explains every "
    "prediction in plain language, and the system is deployed as a working FastAPI web application."
)
doc.add_page_break()

# ---- TABLE OF CONTENTS ----
heading_center("CONTENTS")
add_toc_field(doc)
doc.add_page_break()

# ---- LIST OF FIGURES (static; page numbers filled after first render) ----
heading_center("List of Figures")
fig_rows = [
    ("9.1", "NeuroVoice System Architecture (as implemented)", "34"),
    ("10.1", "Use Case Diagram", "36"),
    ("10.2", "Class Diagram", "37"),
    ("10.3", "Sequence Diagram of a Prediction Request", "38"),
    ("11.1", "Prediction Tab — Verdict, Probability, SHAP Explanation", "44"),
    ("11.2", "Explainability Dashboard — Global SHAP Feature Importance", "44"),
    ("11.3", "History Tab — Session-Local Prediction Log", "45"),
    ("11.4", "Individual Model vs. Stacking-Ensemble Comparison (Nested CV)", "46"),
]
add_table(doc, "", ["Figure No.", "Title", "Page No."], fig_rows, col_widths=[1, 4.2, 1])
doc.add_page_break()

# ---- LIST OF TABLES ----
heading_center("List of Tables")
tab_rows = [
    ("6.1", "Literature Survey", "14"),
    ("7.1", "Candidate Engineered Feature Groups", "50"),
    ("7.2", "Per-Model Sensitivity to the Number of Selected Features (k)", "20"),
    ("8.1", "Hardware and Software Environment", "32"),
    ("8.2", "Functional Requirement to Implementation Traceability", "33"),
    ("11.1", "Project Plan", "39"),
    ("11.2", "API Test Cases and Results", "41"),
    ("11.3", "Methodological Rigor — Original Improvement Experiments", "42"),
    ("11.4", "Per-Fold Results of the Final Stacking Ensemble", "45"),
    ("11.4a–b", "Worked Example: Fold-1 Confusion Matrix and Metric Calculations", "46"),
    ("11.5", "Final Honestly Validated Performance", "45"),
    ("11.6", "Honest Methodology vs. the Base Paper's Claim", "47"),
    ("11.7", "Alternative Base-Learner Swap Results", "48"),
    ("11.8", "Deep-Learning Candidate Results", "49"),
    ("11.9", "Deep Hyperparameter Tuning Results", "49"),
    ("11.10", "Engineered-Feature Preliminary Comparison", "50"),
    ("11.11", "Widened Hyperparameter Search Results", "52"),
    ("11.12a–b", "Subject-Level Aggregation — Nested CV Results", "56"),
    ("11.13a–b", "PCA-SVM / SAE-SVM Independent Replication Results", "54"),
    ("11.14", "Extended Campaign — Full Outcome Tally", "57"),
    ("11.15", "Computational Cost Summary", "62"),
    ("11.16", "Metric-by-Metric Comparison Across Every Candidate Model", "58"),
    ("11.17", "Full Candidate Engineered Feature List (41 Features)", "51"),
]
add_table(doc, "", ["Table No.", "Title", "Page No."], tab_rows, col_widths=[1, 4.2, 1])
doc.add_page_break()

# ---- ABBREVIATIONS ----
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
    ("PPE", "Pitch Period Entropy"), ("HNR", "Harmonics-to-Noise Ratio"),
    ("ROC", "Receiver Operating Characteristic"), ("AUC", "Area Under the Curve"),
    ("F1", "F1-Score (harmonic mean of precision and recall)"),
    ("API", "Application Programming Interface"), ("REST", "Representational State Transfer"),
    ("JSON", "JavaScript Object Notation"), ("UI", "User Interface"),
    ("HTML", "HyperText Markup Language"), ("CSS", "Cascading Style Sheets"),
    ("JS", "JavaScript"), ("UML", "Unified Modeling Language"),
    ("CPU", "Central Processing Unit"), ("GPU", "Graphics Processing Unit"),
    ("UCI", "University of California, Irvine (Machine Learning Repository)"),
    ("MCC", "Matthews Correlation Coefficient"), ("TPE", "Tree-structured Parzen Estimator"),
]
t = doc.add_table(rows=0, cols=2)
t.style = "Table Grid"
for a, b in abbr:
    row = t.add_row().cells
    row[0].text = a
    row[1].text = b
    for c in row:
        rr = c.paragraphs[0].runs[0]
        _set_run(rr, size=Pt(11))
doc.add_page_break()

# ---- SYMBOLS AND NOTATIONS ----
heading_center("Symbols and Notations")
sym = [
    ("k", "Number of features selected by a feature-selection ranker"),
    ("TP, TN, FP, FN", "True Positive, True Negative, False Positive, False Negative counts"),
    ("σ", "Standard deviation (reported as mean ± σ across outer folds)"),
    ("λ", "L1 sparsity-regularization coefficient (stacked autoencoder)"),
    ("ρ, β", "Sparsity target and sparsity-penalty weight (sparse autoencoder, where reported)"),
    ("p(PD)", "Model's predicted probability of the Parkinson's Disease class"),
    ("n", "Number of recordings or subjects in a given split"),
]
t2 = doc.add_table(rows=0, cols=2)
t2.style = "Table Grid"
for a, b in sym:
    row = t2.add_row().cells
    row[0].text = a
    row[1].text = b
    for c in row:
        rr = c.paragraphs[0].runs[0]
        _set_run(rr, size=Pt(11))

print("content_part2 (front matter) loaded OK")
