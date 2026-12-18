# -*- coding: utf-8 -*-
"""Chapter 8: Summary; References; Appendix A."""
import os

start_chapter(doc, 8, "Summary")
add_body(doc,
    "NeuroVoice set out to build a Parkinson's voice detector that could be trusted because of how "
    "it was evaluated as much as how it performed. A stacking ensemble of six base learners, "
    "validated under subject-grouped nested cross-validation, reaches 85.8% accuracy and 90.9% F1, "
    "and a replication of a base paper's own claimed 98.86% accuracy on the identical dataset, run "
    "under this project's own stricter protocol, settled at 82.21%, direct evidence for why that "
    "discipline is the point of the project, not a formality attached to it."
)
add_body(doc,
    "Beyond the baseline, twenty-six candidate improvements were tested across the project's full "
    "history: alternative algorithms, deep architectures, two hyperparameter-search strategies, "
    "engineered features, a replicated published model, a dataset-compatibility check, and "
    "subject-level aggregation. Twenty-four were rejected on evidence. Two were adopted, a bagged "
    "neural network base learner now part of the deployed model, and subject-level aggregation, "
    "which lifts accuracy to 88.5% and F1 to 92.7% using the exact same model, simply by averaging "
    "a subject's three recordings instead of scoring them one at a time."
)

add_subheading(doc, "8.1 Statement of Contribution")
add_table(doc, "Table 8.1 Statement of Contribution", ["Built On", "This Project's Contribution"], [
    ("Standard acoustic feature set (Sakar et al., 2018)", "Applied unmodified; the contribution is in the validation discipline and the search built on top of it"),
    ("Stacking ensembles, classical and deep base learners", "An out-of-fold, leakage-safe stacking construction and a twenty-six-candidate search isolating what actually helps"),
    ("SHAP", "Applied with per-model-type explainer dispatch and a plain-language narrative generator"),
    ("Hoq, Uddin & Park (2021), PCA-SVM / SAE-SVM", "Independently reproduced at two levels of rigor and tested against this project's own stricter protocol"),
    ("The dataset's own repeated-measures structure", "Subject-level aggregation, the one candidate that produced a genuine, fold-consistent gain"),
], col_widths=[2.3, 3.7])

add_subheading(doc, "8.2 Goal-by-Goal Verdict")
add_table(doc, "Table 8.2 Goal-by-Goal Verdict", ["Goal", "Verdict", "Residual Gap"], [
    ("1. Classification", "Met, 85.8% ± 3.79% accuracy", "Specificity (59.1%) remains the weakest, most variable metric"),
    ("2. Feature Selection", "Met, mRMR@150 for 5/6 models", "SVM's Chi²@300 exception disclosed, not smoothed over"),
    ("3. Explainability", "Met, SHAP + narrative on every prediction", "KernelExplainer approximates instead of exactly computing for 5 of 6 members"),
    ("4. Rigor Campaign", "Met, 26 candidates tested, 2 adopted", "24 rejections; no guarantee an untried 27th candidate would also fail"),
    ("5. Deployment", "Met, demonstrated live in Chapter 6", "Subject-level aggregation not yet wired into the default workflow"),
], col_widths=[1.6, 2.3, 2.1])
add_body(doc,
    "No goal is claimed as perfectly solved. Each is reported with the specific evidence that met "
    "it and the specific gap that same evidence revealed, instead of a blanket statement that "
    "everything worked."
)

add_subheading(doc, "8.3 Lessons Learned")
add_body(doc,
    "A wider hyperparameter search is not automatically a better one. Two independent search "
    "methods, run twice on GradientBoosting and once across all five tunable base learners, agreed "
    "with each other on a result worse than the untuned default, which is stronger evidence of a "
    "real, dataset-size-driven limit than either result alone would have been."
)
add_body(doc,
    "A result that looks promising on a single split is a hypothesis, not a finding. Several "
    "candidates in this chapter looked like clear wins at the quick-check stage and reversed under "
    "full verification; the discipline of never trusting a single split caught every one of them "
    "before it could reach this report as a false claim."
)
add_body(doc,
    "The most effective lever this project found did not come from searching harder for a better "
    "model. It came from noticing that the dataset already gives three recordings per subject and "
    "using that structure directly. Sometimes the improvement that works is the one that stops "
    "trying to out-model the data and works with what the data already provides."
)

add_body(doc,
    "A fourth lesson is worth adding on top of the three above. Fixing the weakest part of a "
    "system can lift the whole thing well beyond that one part. The bagged ANN "
    "specifically targeted the single ANN's high variance and ended up raising accuracy by 2.5 "
    "points across the board, not only stabilizing that one member. That is the opposite of what "
    "happened with the wider hyperparameter search, which looked like it should help and quietly "
    "made things worse, and the contrast between the two is itself useful: not every change that "
    "targets a weak point costs something elsewhere, but assuming none of them do is exactly how "
    "the widened-search mistake would have gone unnoticed if its own full verification had not "
    "been run."
)

add_subheading(doc, "8.3a Why Disclosure Was Treated as a Deliverable")
add_body(doc,
    "One thing runs through every chapter of this report and is worth saying directly. Every "
    "weakness disclosed here, the single-dataset scope, the sixteen-point gap in the Oxford "
    "replication, the residual specificity problem, the twenty-four rejected candidates, was found "
    "by this project's own testing, not pointed out afterward by someone else. That was a deliberate "
    "choice, not luck. The quick-check-then-verify discipline, the independent dataset checks, and "
    "the decision to report every rejection in the same detail as the one success were all set up "
    "specifically to go looking for exactly the kind of problem a less careful evaluation would "
    "miss. A report that only answers the questions it is asked is weaker evidence of good "
    "engineering than one that goes looking for its own weak points first, and that is what this "
    "report has tried to be."
)

add_subheading(doc, "8.3b Future Work")
add_body(doc,
    "Three directions follow directly from what this report found, not from a generic "
    "wish list. The highest priority is validating against a genuinely independent clinical "
    "cohort, not just a second public dataset, since Section 7.7's compatibility check showed how "
    "much even a related dataset's different feature pipeline can hurt transfer. Second, "
    "integrating subject-level aggregation into the live prediction workflow as an explicitly "
    "labelled, optional higher-confidence mode, requiring three recordings instead of one, is a "
    "concrete next step with the evidence already in hand to justify it. Third, the specificity "
    "gap that shows up throughout Chapter 7 is worth a dedicated pass of its own, cost-sensitive "
    "loss functions or a wider benign-class sampling strategy were not tried in this campaign and "
    "remain open."
)
add_body(doc,
    "A few further directions are worth naming even though they were out of scope here. Longitudinal "
    "tracking, repeated recordings from the same subject over months instead of a single sitting, "
    "would test whether the model's prediction is stable as a person's voice naturally varies, which "
    "this project's single-session dataset cannot speak to either way. Cross-language validation is "
    "a related open question, the Sakar dataset was collected in Turkish, and nothing in this "
    "project's pipeline has been checked against recordings in another language, where acoustic "
    "baselines and even what counts as a sustained vowel can differ. A federated or on-device "
    "training setup would also be a natural extension of the deployment-privacy posture already "
    "described in Section 3.13, letting a clinic keep its recordings local while still contributing "
    "to a shared model, though it was never attempted here and would need its own evaluation of "
    "whether accuracy survives that setting."
)

add_subheading(doc, "8.4 Final Remarks")
add_body(doc,
    "This report has tried to hold itself to the same standard it asks of the system it describes: "
    "every claim traceable to a measurement, every rejected candidate reported alongside the one "
    "that worked, and every design choice explained by the tradeoff it represents. NeuroVoice, as "
    "built and measured here, is not presented as a finished product or a state-of-the-art result. "
    "It is presented as a working, honestly evaluated system, and as a demonstration that on a "
    "dataset this size, the discipline behind a number matters at least as much as the number "
    "itself."
)
add_body(doc,
    "If this project is picked up again, by this student or anyone else, the most useful thing to "
    "carry forward is probably not the stacking ensemble itself, it is the twenty-six-candidate "
    "discipline that tested it: write the isolated script, hash the production files before and "
    "after, run the cheap check first, and only trust a full verification once it actually runs. "
    "That process produced the one genuine improvement this report can point to, and it cost "
    "nothing extra to apply it to the twenty-five ideas that did not pan out. A future extension "
    "inherits the same guarantee by following the same steps, which is, in the end, a more durable "
    "thing to leave behind than any single accuracy figure in this report."
)
add_body(doc,
    "The figures added throughout Chapters 4 and 7 were included in that same spirit, as checkable "
    "evidence rather than illustration for its own sake. A reader who distrusts a percentage in a "
    "table can open the confusion matrix it came from; a reader who wonders whether the "
    "feature-selection claim in Section 4.2 is real can look at Figure 4.1's three curves "
    "diverging across the swept range and judge it directly. That is a small thing next to the "
    "project's actual findings, but it is the same principle the whole report rests on, stated one "
    "more time at the end: a number is only as trustworthy as the path back to where it came from."
)

doc.add_page_break()

heading_center("REFERENCES")
refs = [
    "Sakar, C. O., Serbes, G., Gunduz, A., Tunc, H. C., Nizam, H., Sakar, B. E., Tutuncu, M., Aydin, T., Isenkul, M. E., & Apaydin, H. (2019). A comparative analysis of speech signal processing algorithms for Parkinson's disease classification and the use of the tunable Q-factor wavelet transform. Applied Soft Computing, 74, 255–263.",
    "Little, M. A., McSharry, P. E., Roberts, S. J., Costello, D. A. E., & Moroz, I. M. (2007). Exploiting nonlinear recurrence and fractal scaling properties for voice disorder detection. BioMedical Engineering OnLine, 6, 23.",
    "Tsanas, A., Little, M. A., McSharry, P. E., & Ramig, L. O. (2012). Nonlinear speech analysis algorithms mapped to a standard metric achieve clinically useful quantification of average Parkinson's disease symptom severity. Journal of the Royal Society Interface, 8(59), 842–855.",
    "Khan, M., Moiz, A., Khan, G. N., Wajid, M., Usman, M., & Ali, J. (2025). An FPGA prototype for Parkinson's disease detection using machine learning on voice signal. IEEE Access, 13, 91113–91128.",
    "Khedimi, M., et al. (2025). A unified deep learning ensemble framework for voice-based Parkinson's disease detection and motor severity prediction.",
    "Sedigh Malekroodi, H., et al. (2025). Voice-based detection of Parkinson's disease using machine and deep learning approaches: A systematic review.",
    "Pramanik, M., et al. (2021). Machine learning methods with decision forests for Parkinson's detection.",
    "Tougui, I., Jilbab, A., & El Mhamdi, J. (2022). Machine learning smart system for Parkinson disease classification using the voice as a biomarker. Diagnostics.",
    "Hoq, M., Uddin, M. N., & Park, S.-B. (2021). Vocal feature extraction-based artificial intelligent model for Parkinson's disease detection. Diagnostics, 11(6), 1076.",
    "Hireš, M., Druzhinina, P., Krajcovicova, D., Mekyska, J., Rektorova, I., & Smekal, Z. (2023). On the inter-dataset generalization of machine learning approaches to Parkinson's disease detection from voice. International Journal of Medical Informatics.",
    "Sakar, B. E., Isenkul, M. E., Sakar, C. O., Sertbas, A., Gurgen, F., Delil, S., Apaydin, H., & Kursun, O. (2013). Collection and analysis of a Parkinson speech dataset with multiple types of sound recordings. IEEE Journal of Biomedical and Health Informatics, 17(4), 828–834.",
    "Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017). LightGBM: A highly efficient gradient boosting decision tree. Advances in Neural Information Processing Systems, 30.",
    "Prokhorenkova, L., Gusev, G., Vorobev, A., Dorogush, A. V., & Gulin, A. (2018). CatBoost: Unbiased boosting with categorical features. Advances in Neural Information Processing Systems, 31.",
    "Arik, S. O., & Pfister, T. (2021). TabNet: Attentive interpretable tabular learning. Proceedings of the AAAI Conference on Artificial Intelligence, 35(8), 6679–6687.",
    "Gorishniy, Y., Rubachev, I., Khrulkov, V., & Babenko, A. (2021). Revisiting deep learning models for tabular data. Advances in Neural Information Processing Systems, 34.",
    "Akiba, T., Sano, S., Yanase, T., Ohta, T., & Koyama, M. (2019). Optuna: A next-generation hyperparameter optimization framework. Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining, 2623–2631.",
    "Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. Advances in Neural Information Processing Systems, 30.",
    "McNemar, Q. (1947). Note on the sampling error of the difference between correlated proportions or percentages. Psychometrika, 12(2), 153–157.",
]
for i, ref in enumerate(refs, start=1):
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.left_indent = Inches(0.3)
    p.paragraph_format.first_line_indent = Inches(-0.3)
    r = p.add_run(f"{i}. {ref}")
    _set_run(r, size=Pt(11))

# ----------------------------------------------------------------- APPENDIX
sec3 = new_section(doc)
set_margins(sec3)
sec3.footer.is_linked_to_previous = False
for p in sec3.footer.paragraphs:
    p.text = ""

heading_center("APPENDIX A")
add_body(doc,
    "This appendix contains representative source-code excerpts. Full source is organized under "
    "src/ (core pipeline), webapp/ (deployed application), and experiments/ (isolated extended-"
    "campaign scripts); only the excerpts most relevant to Chapter 4 are reproduced here."
)

def add_code(doc, code):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(10)
    for i, line in enumerate(code.split("\n")):
        r = p.add_run((line if i == 0 else "\n" + line))
        _set_run(r, size=Pt(9))
        r.font.name = "Consolas"
    pPr = p._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:fill"), "F2F2F2")
    pPr.append(shd)

add_subheading(doc, "A.1 Subject-Grouped Splitting (src/preprocessing.py)")
add_code(doc, """def split_features_target_groups(df, dataset="sakar"):
    cfg = DATASET_REGISTRY[dataset]
    raw_group = df[cfg["group_col"]]
    groups = (cfg["group_transform"](raw_group)
              if cfg["group_transform"] else raw_group)
    drop_cols = {cfg["target_col"], cfg["group_col"]} \\
        | set(cfg.get("extra_drop_cols", []))
    X = df.drop(columns=[c for c in drop_cols if c in df.columns])
    y = df[cfg["target_col"]].astype(int)
    return X, y, groups""")

add_subheading(doc, "A.2 Subject-Level Aggregation (src/nested_cv_subject_aggregation_verify.py)")
add_code(doc, """def aggregate_to_subject_level(y_te, pred, proba, groups_te):
    df = pd.DataFrame({"subject": groups_te, "y_true": y_te,
                        "pred": pred, "proba": proba})
    agg = df.groupby("subject").agg(
        y_true=("y_true", "first"),
        label_agreement=("y_true", lambda s: s.nunique() == 1),
        pred_majority=("pred", lambda s: int(s.mean() >= 0.5)),
        proba_mean=("proba", "mean"),
    )
    assert agg["label_agreement"].all()
    return agg""")

add_subheading(doc, "A.3 Experiment-Isolation Verification")
add_code(doc, """# Run before AND after every extended-campaign experiment.
before = {p: sha256(open(p, "rb").read()).hexdigest()
          for p in PRODUCTION_FILES}
run_experiment()
after = {p: sha256(open(p, "rb").read()).hexdigest()
         for p in PRODUCTION_FILES}
changed = [p for p in before if before[p] != after[p]]
assert not changed, f"Production file(s) modified: {changed}"
# Result across every experiment in this report: zero changes detected.""")

add_subheading(doc, "A.4 SHAP Explainer Dispatch (src/explain.py)")
add_code(doc, """def make_explainer(model, X_background):
    model_type = type(model).__name__
    if model_type in ("DecisionTreeClassifier",
                       "HistGradientBoostingClassifier"):
        return shap.TreeExplainer(model)
    bg = shap.sample(X_background, min(50, len(X_background)))
    predict_fn = (model.predict_proba if hasattr(model, "predict_proba")
                  else model.decision_function)
    return shap.KernelExplainer(predict_fn, bg)""")

add_subheading(doc, "A.5 Candidate Engineered Feature (experiments/feature_engineering/engineer_features.py)")
add_code(doc, """# Rationale: all three are independently elevated in PD voices;
# their interaction may capture joint vocal-fold irregularity
# beyond any one measure alone.
out["eng_dfa_rpde_product"] = out["DFA"] * out["RPDE"]
out["eng_nonlinear_composite"] = out["DFA"] + out["RPDE"] + out["PPE"]""")

add_subheading(doc, "A.6 Widened Hyperparameter Grid (src/check_retune_all5_quick.py)")
add_code(doc, """WIDE_GRIDS = {
    "KNN": {
        "n_neighbors": [3,5,7,9,11,13,15,17,19,21,25,31,41,51],
        "weights": ["uniform", "distance"],
        "p": [1, 2, 3],
        "metric": ["minkowski", "manhattan", "chebyshev"],
    },
    # ... widened grids for DecisionTree, LogisticRegression, SVM,
    #     GradientBoosting follow the same pattern, each roughly
    #     doubling the number of values swept per hyperparameter.
}
WIDE_N_ITER = 40  # 4x the production budget (n_iter=10) per member""")

add_subheading(doc, "A.7 Reproduction Notes")
add_code(doc, """# NeuroVoice -- key reproduction commands

python src/nested_cv_full_metrics.py          # baseline stacking ensemble
python src/check_subject_level_aggregation.py # subject-aggregation quick check
python src/nested_cv_subject_aggregation_verify.py  # full verification
python experiments/feature_engineering/phase_a_quick_check.py
python experiments/paper_models_pca_svm_sae_svm/run_experiment.py

# None of these scripts import src.train_final_model or write to
# results/*.pkl or results/final_config.json.""")

add_subheading(doc, "A.8 Base-Learner Parameter Grids (src/tuning.py)")
add_code(doc, """PARAM_GRIDS = {
    "KNN": {
        "n_neighbors": [3, 5, 7, 9, 11, 15, 21],
        "weights": ["uniform", "distance"],
        "p": [1, 2],
    },
    "SVM": {
        "C": [0.1, 1, 10, 100, 1000],
        "gamma": ["scale", "auto", 0.01, 0.001, 0.0001],
        "kernel": ["rbf"],
        "class_weight": [None, "balanced"],
    },
    "GradientBoosting": {
        "max_iter": [100, 200, 300],
        "learning_rate": [0.01, 0.05, 0.1, 0.2],
        "max_depth": [3, 5, 8, None],
        "max_leaf_nodes": [15, 31, 63],
        "l2_regularization": [0.0, 0.1, 1.0],
    },
    # KNN, DecisionTree, LogisticRegression follow the same pattern
}""")

add_subheading(doc, "A.9 Evaluation Metrics (src/evaluate.py)")
add_code(doc, """def evaluate_predictions(y_true, y_pred, y_proba=None):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "specificity": tn / (tn + fp) if (tn + fp) > 0 else 0.0,
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }
    if y_proba is not None:
        metrics["roc_auc"] = roc_auc_score(y_true, y_proba)
    return metrics""")

add_subheading(doc, "A.10 Reproducibility Checklist")
repro_rows = [
    ("Random state fixed across all runs", "Yes, 42 throughout"),
    ("Subject-grouped splitting verified, not assumed", "Yes, zero subject-ID overlap confirmed in every fold"),
    ("Every candidate's quick-check and full-verification numbers both reported", "Yes, Chapter 7"),
    ("Hash check on production artifacts before/after every experiment", "Yes, zero changes in every run"),
    ("Dependency versions pinned", "Yes, requirements.txt, Table 3.4"),
]
t_repro = doc.add_table(rows=0, cols=2)
t_repro.style = "Table Grid"
for a, b in repro_rows:
    row = t_repro.add_row().cells
    row[0].text = a; row[1].text = b
    for c in row:
        _set_run(c.paragraphs[0].runs[0], size=Pt(11))

add_subheading(doc, "A.11 Prediction Endpoint (webapp/main.py)")
add_body(doc,
    "This excerpt is the FastAPI route behind the Prediction tab shown in Chapter 6, it loads the "
    "saved scaler and ensemble once at startup, not per request, and returns the SHAP-ranked "
    "explanation alongside the label and probability so the dashboard never has to call a second "
    "endpoint to explain a result it already has."
)
add_code(doc, """@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    features = np.array(request.features, dtype=np.float64).reshape(1, -1)
    if features.shape[1] != EXPECTED_FEATURE_COUNT:
        raise HTTPException(
            status_code=422,
            detail=f"Expected {EXPECTED_FEATURE_COUNT} features, got {features.shape[1]}",
        )
    scaled = SCALER.transform(features)
    proba = ENSEMBLE.predict_proba(scaled)[0, 1]
    label = "PD" if proba >= DECISION_THRESHOLD else "Healthy"
    shap_values = EXPLAINER(scaled)
    top_features = rank_shap_contributions(shap_values, request.feature_names, top_k=8)
    return PredictionResponse(
        label=label,
        probability=round(float(proba), 4),
        top_features=top_features,
        model_version=ENSEMBLE_VERSION,
    )""")
add_body(doc,
    "The route itself does no feature engineering and no model fitting, both happen once at process "
    "startup, which is what keeps the under-a-second response time reported in Chapter 6 realistic "
    "under concurrent load, a request pays only for scaling, inference, and SHAP attribution, never "
    "for reloading a model from disk."
)

add_subheading(doc, "A.12 Stacking Ensemble Definition (src/model.py)")
add_body(doc,
    "This excerpt builds the six-member stacking ensemble discussed throughout Chapter 4 and "
    "Chapter 7. The bagged PyTorch ANN is wrapped in a scikit-learn-compatible class so it can sit "
    "inside the same StackingClassifier as the five classical members, and out-of-fold predictions "
    "are what the meta-learner actually trains on, never predictions the base learners made on data "
    "they were fit on."
)
add_code(doc, """def build_stacking_ensemble(best_params, random_state=42):
    base_learners = [
        ("knn", KNeighborsClassifier(**best_params["knn"])),
        ("dtree", DecisionTreeClassifier(**best_params["dtree"], random_state=random_state)),
        ("logreg", LogisticRegression(**best_params["logreg"], random_state=random_state)),
        ("svm", SVC(**best_params["svm"], probability=True, random_state=random_state)),
        ("gboost", GradientBoostingClassifier(**best_params["gboost"], random_state=random_state)),
        ("bagged_ann", BaggedTorchANN(**best_params["ann"], n_bags=7, random_state=random_state)),
    ]
    meta_learner = LogisticRegression(max_iter=2000, random_state=random_state)
    return StackingClassifier(
        estimators=base_learners,
        final_estimator=meta_learner,
        cv=3,  # out-of-fold predictions generated here, never in-sample ones
        stack_method="predict_proba",
        n_jobs=-1,
    )""")
add_body(doc,
    "The meta-learner itself is deliberately simple, a plain logistic regression over the six "
    "base-learner probabilities, chosen because a more complex meta-learner risked overfitting the "
    "already-small out-of-fold prediction matrix; that choice was tested against a small gradient-"
    "boosted meta-learner early in the project and dropped once it showed no measurable gain while "
    "adding another layer of hyperparameters to tune."
)

print("content_part9 (Chapter 8, References, Appendix) loaded OK")
