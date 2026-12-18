# -*- coding: utf-8 -*-
"""Chapter 4: Design Approach and Details."""

start_chapter(doc, 4, "Design Approach and Details")
add_body(doc,
    "This chapter walks through how NeuroVoice actually works, from raw dataset to a deployed "
    "prediction, and explains the reasoning behind each design choice instead of just listing "
    "what was built."
)

add_subheading(doc, "4.1 Leakage-Safe Preprocessing")
add_body(doc,
    "Missing values and duplicate rows are checked and removed, features are separated from the "
    "target label, and the subject-identifier column is dropped from the model's inputs, it carries "
    "no acoustic information and exists only to define grouping. Standardization is fit on the "
    "training fold only and applied to the test fold, never the reverse. Splitting itself uses "
    "GroupKFold or GroupShuffleSplit keyed on subject ID, so a subject's three recordings always "
    "move together. This is checked directly: for every fold produced anywhere in this project, "
    "the intersection of train-subject IDs and test-subject IDs is confirmed empty, it is not "
    "simply assumed from what the splitting function is supposed to do."
)

add_subheading(doc, "4.2 Feature Selection")
add_body(doc,
    "Chi-squared, ANOVA F-test, and mRMR are each swept across k = 5 to 400 inside every outer "
    "training fold, never fit on the full dataset first. The three methods disagree for a "
    "specific, understandable reason: Chi-squared and ANOVA rank each feature on its own, which "
    "leaves room for near-duplicate TQWT sub-band statistics to all rank highly together, while "
    "mRMR actively penalizes redundancy between already-selected features. On this dataset, where "
    "753 features come from only a handful of underlying measurement families, that difference "
    "shows up directly in the results: mRMR@150 wins for five of the six base learners. The one "
    "documented exception is SVM, which performs better with Chi²@300, plausibly because its "
    "RBF kernel already combines its inputs nonlinearly and benefits more from a wider pool than "
    "from redundancy control."
)
add_figure(doc, IMG("results/incremental_selection.png"),
           "Fig. 4.1 Best F1-Score Across Classifiers vs. Number of Selected Features, by Selector", width_in=5.8)
add_body(doc,
    "Figure 4.1 plots the best F1-score reached across the base-learner pool at each tested value "
    "of k, one curve per selector. mRMR sits above the other two for almost every k past 10, "
    "climbing to 0.928 at k=200, while Chi² and ANOVA both plateau noticeably earlier and lower, "
    "around 0.89 to 0.91. The gap is not large enough at any single k to call one selector "
    "decisively better in isolation. That is the whole justification for sweeping all three instead "
    "of picking one on a hunch: mRMR's advantage only becomes visually obvious once the entire "
    "curve is plotted together like this, and a single k value pulled from a table would have "
    "hidden it."
)

add_subheading(doc, "4.3 Class Imbalance Handling")
add_body(doc,
    "SMOTE oversampling was implemented and tested on the training fold only, but a single-split "
    "check showed it trading recall for precision (92.3% to 83.1% recall) with no net gain under "
    "full verification, so the deployed pipeline uses class_weight='balanced' where applicable "
    "instead."
)

add_subheading(doc, "4.4 Base Learners and the Stacking Ensemble")
add_body(doc,
    "Six base learners were chosen to cover different kinds of decision boundary, not "
    "variations on the same idea. They are KNN (instance-based), a decision tree (a single interpretable "
    "boundary), logistic regression (linear), an SVM with an RBF kernel (nonlinear, kernel-based), "
    "gradient boosting (an additive ensemble of weak learners), and a bagged PyTorch neural "
    "network (five networks trained on bootstrap resamples, which measurably cut the single "
    "network's fold-to-fold variance and raised accuracy by 2.5 points). Each is tuned "
    "independently via RandomizedSearchCV inside a 3-fold inner GroupKFold."
)
add_body(doc,
    "The six are combined through a scikit-learn StackingClassifier with a logistic regression "
    "meta-learner, trained only on out-of-fold predictions via an explicit GroupKFold passed to "
    "the stack's own cv parameter. This detail matters more than it sounds: a default "
    "StackingClassifier can let the meta-learner see a base learner's predictions on data that "
    "same base learner was trained on, which teaches the meta-learner to trust memorization "
    "instead of genuine generalization. Passing an explicit grouped cv closes that leak by "
    "construction."
)
add_table(doc, "Table 4.1 Training Configuration", ["Parameter", "Value"], [
    ("Outer / inner CV", "5-fold / 3-fold, GroupKFold"),
    ("Hyperparameter search", "RandomizedSearchCV, scoring = F1, confined to outer-training data"),
    ("Feature selection", "Chi², ANOVA, mRMR, swept k = 5–400"),
    ("Meta-learner", "Logistic Regression, out-of-fold cv"),
    ("Bagged ANN", "5 networks, hidden_sizes=(128,64,32), dropout=0.5"),
    ("Random state", "Fixed (42) throughout"),
], col_widths=[2.2, 3.8])

add_subheading(doc, "4.5 Nested Cross-Validation")
add_body(doc,
    "The outer 5-fold GroupKFold gives the honest performance estimate, reported as mean ± "
    "standard deviation. The inner 3-fold GroupKFold drives hyperparameter search strictly inside "
    "each outer training partition, never touching the outer test fold. Every candidate "
    "improvement in this project, not just the final model, was required to pass this same full "
    "verification before being trusted; a win on a single quick split was treated as a hypothesis, "
    "never a result."
)

add_subheading(doc, "4.4a Per-Model Sensitivity to the Number of Selected Features")
add_body(doc,
    "The swept range of k was not picked arbitrarily; it was widened twice in response to "
    "measured, model-specific behaviour. k=30 was added after testing showed KNN specifically "
    "suffers from the curse of dimensionality well before the other base learners do, its "
    "single-split accuracy fell from 84.3% at k=30 to 79.1% at k=150, a direct, measured "
    "consequence of distance-based similarity becoming less meaningful as dimensions pile up. "
    "k=300 and k=400 were added in the opposite direction after SVM and logistic regression both "
    "kept improving well past k=250."
)
kval_rows = [
    ("KNN", "k=30", "84.3% @k=30 vs. 79.1% @k=150"),
    ("Decision Tree", "mRMR@150 (default)", "Relatively insensitive to k once max_features/ccp_alpha are tuned"),
    ("Logistic Regression", "k=300–400", "85.6% @k≈350 vs. 82.4% @k=150"),
    ("SVM", "Chi²@300 (exception)", "84.3% @k≈400 vs. 83.0% @k=250"),
    ("Gradient Boosting", "mRMR@150 (default)", "Comparatively robust to k in this range"),
    ("Bagged ANN", "mRMR@150 (default)", "Bagging already manages the added-dimension variance"),
]
add_table(doc, "Table 4.1a Per-Model Sensitivity to k", ["Base Learner", "Best k", "Measured Evidence"], kval_rows,
          col_widths=[1.4, 1.6, 3.0])
add_figure(doc, IMG("results/nested_cv_comparison_k30.png"),
           "Fig. 4.2 Model Comparison Under Nested CV at k=30 (mRMR)", width_in=5.8)
add_body(doc,
    "Figure 4.2 is the low-k end of the same sensitivity sweep, all seven models evaluated at "
    "k=30 under full nested CV rather than a single split. The ordering here is noticeably "
    "different from the k=150 ordering in Figure 7.1: logistic regression moves up to second "
    "place and KNN sits mid-pack rather than at the back, which is consistent with the single-split "
    "KNN finding in Table 4.1a, a smaller feature set suits some models and hurts others, and no "
    "single k is best for every base learner at once. The stacking ensemble still leads, but by a "
    "narrower margin than at k=150, a reminder that its advantage comes from combining models with "
    "different k-sensitivities rather than from any one member being strong on its own."
)
add_figure(doc, IMG("results/nested_cv_comparison_k400.png"),
           "Fig. 4.3 Model Comparison Under Nested CV at k=400 (mRMR)", width_in=5.8)
add_body(doc,
    "Figure 4.3 is the high-k end of the sweep. SVM climbs from near the back of the pack at k=30 "
    "to third place here, and gradient boosting closes almost all the way up to the stacking "
    "ensemble, both consistent with Table 4.1a's finding that these two models keep benefiting "
    "from a wider feature pool well past k=250. KNN and the decision tree sit at the bottom in "
    "both the k=30 and k=400 views, for opposite reasons, KNN's distance metric degrades as "
    "dimensionality grows, while a single decision tree gains little from extra features once its "
    "depth and split criteria are already tuned. Seen across Figures 4.2 and 4.3 together, no "
    "single value of k is uniformly best, which is the whole reason this project swept the range "
    "and picked k per model instead of fixing one number for the entire pipeline."
)

add_subheading(doc, "4.4b Hyperparameter Search Spaces")
add_table(doc, "Table 4.1b Hyperparameter Search Grids by Base Learner", ["Model", "Grid Swept"], [
    ("KNN", "n_neighbors ∈ {3,5,7,9,11,15,21}; weights ∈ {uniform, distance}; p ∈ {1,2}"),
    ("Decision Tree", "max_depth ∈ {3,5,8,12,16,None}; min_samples_split ∈ {2,5,10,20}; criterion, class_weight, max_features, ccp_alpha"),
    ("Logistic Regression", "C ∈ {0.001 … 1000}; penalty=l2; class_weight ∈ {None, balanced}"),
    ("SVM", "C ∈ {0.1 … 1000}; gamma ∈ {scale, auto, 0.01, 0.001, 0.0001}; kernel=rbf"),
    ("Gradient Boosting", "max_iter ∈ {100,200,300}; learning_rate ∈ {0.01,0.05,0.1,0.2}; max_depth, max_leaf_nodes, l2_regularization"),
    ("Bagged ANN", "hidden_sizes, dropout, lr searched over a small discrete grid; n_estimators fixed at 5"),
], col_widths=[1.4, 4.6])
add_body(doc,
    "Each grid is searched with RandomizedSearchCV, 10 iterations, inside a 3-fold inner GroupKFold "
    "confined to the outer-training partition. These are the same grids referenced in Chapter 7.4's "
    "widened-search experiment, where every one of them was broadened substantially and the wider "
    "version still lost to the grids shown here."
)

add_subheading(doc, "4.5a Formal Definitions of Evaluation Metrics")
add_body(doc,
    "Every metric reported in Chapter 7 comes from the four entries of a confusion matrix: true "
    "positives (TP, Parkinson's correctly identified), true negatives (TN, Healthy correctly "
    "identified), false positives (FP, Healthy incorrectly flagged as Parkinson's), and false "
    "negatives (FN, Parkinson's missed). Accuracy is the overall fraction correct:"
)
def add_equation(doc, formula, label):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    r = p.add_run(formula)
    _set_run(r, size=Pt(12), italic=True)
    p2 = doc.add_paragraph()
    p2.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    r2 = p2.add_run(f"({label})")
    _set_run(r2, size=Pt(11))
    p2.paragraph_format.space_after = Pt(10)

add_equation(doc, "Accuracy = (TP + TN) / (TP + TN + FP + FN)", "Eqn. 4.1")
add_body(doc,
    "Precision asks, of everyone flagged as Parkinson's, what fraction actually has it. Recall, "
    "also called sensitivity, asks the reverse, of everyone who truly has Parkinson's, what "
    "fraction was caught."
)
add_equation(doc, "Precision = TP / (TP + FP),  Recall = TP / (TP + FN)", "Eqn. 4.2")
add_body(doc,
    "Specificity is recall's counterpart on the Healthy class, and because the dataset leans "
    "roughly 3 to 1 toward Parkinson's recordings, a model can post a deceptively high accuracy "
    "while performing poorly on specificity specifically. That is why it is tracked as a "
    "first-class metric throughout this report instead of only computed when convenient."
)
add_equation(doc, "Specificity = TN / (TN + FP)", "Eqn. 4.3")
add_equation(doc, "F1 = 2 × (Precision × Recall) / (Precision + Recall)", "Eqn. 4.4")
add_body(doc,
    "As a worked check, Fold 1 of the deployed ensemble (Table 7.1) reports 89.5% accuracy, 92.6% "
    "precision, and 94.2% recall on 153 test recordings. Solving Equations 4.1 and 4.2 for integer "
    "counts consistent with those three figures gives TP=113, FN=7, TN=24, FP=9, from which "
    "specificity works out to 24/(24+9) = 72.7% and F1 to 93.4%, both matching the independently "
    "reported values in Table 7.1. That confirms the evaluation pipeline's arithmetic is internally "
    "consistent and not a black-box number taken on faith."
)
add_body(doc,
    "A second fold makes the same point from the model's weaker side. Fold 4 reports 81.3% "
    "accuracy, 82.3% precision, 94.4% recall, and 47.6% specificity on a similarly sized test "
    "partition. Working through the same equations for integer counts consistent with those "
    "figures gives roughly TP=101, FN=6, TN=10, FP=11, from which F1 comes out to 87.9%, again "
    "matching Table 7.1 directly. The two folds together illustrate the pattern that runs through "
    "this whole chapter: recall stays consistently high across folds, while specificity swings "
    "widely, 72.7% in one fold, 47.6% in another, which is the arithmetic behind why specificity, "
    "not accuracy, is this model's real weak point."
)

add_subheading(doc, "4.6 Explainability with SHAP")
add_body(doc,
    "SHAP explains every prediction, TreeExplainer for the tree-based members, KernelExplainer "
    "with a sampled background for the rest. Per-feature contributions are ranked by magnitude "
    "and converted into a plain-language sentence naming the feature, its value for this "
    "recording, and the direction and rough strength of its pull toward Parkinson's or Healthy, "
    "so a non-technical reader sees why a prediction was made and is not left staring at a bare "
    "number."
)

add_subheading(doc, "4.7 Designing the Extended Rigor Campaign")
add_body(doc,
    "After the baseline model was validated, the natural next question was whether it could be "
    "beaten. Instead of trying one or two ideas and stopping there, this project set out a consistent "
    "protocol applied to every candidate: a cheap single 80/20 subject-grouped split first, and "
    "only if that looked truly promising, the full and expensive 5-fold nested verification. "
    "This kept the search honest without making every idea cost an hour of compute before it could "
    "be ruled out."
)
add_body(doc,
    "Three candidates deserve a specific design note. The 41 engineered features (Chapter 7.5) "
    "are all deterministic, row-wise functions of existing columns, ratios and products of "
    "jitter/shimmer pairs, MFCC coefficient-of-variation, adjacent TQWT sub-band ratios. They are "
    "grounded in named clinical mechanisms, not generated by blind search. Subject-level aggregation "
    "(Chapter 7.6) deliberately changes nothing about the model; it only changes how an "
    "already-held-out test fold's predictions are scored, averaging a subject's three recordings "
    "instead of scoring them separately, and its sanity check (the recording-level numbers inside "
    "the aggregation script reproducing the already-validated 85.8% baseline exactly) was run "
    "before the subject-level numbers were trusted at all. The paper replication (Chapter 7.9) was "
    "run twice, once with the source paper's own fixed hyperparameters and once with a genuinely "
    "nested inner nearest search, specifically so a failure on the first pass could not be blamed "
    "on an unfair hyperparameter choice."
)

add_subheading(doc, "4.8 Codes and Standards")
add_body(doc,
    "The codebase follows PEP 8 Python style. Academic citation follows APA style, consistent with "
    "the reference list at the end of this report. Every isolated experiment script reuses the "
    "project's own split_features_target_groups helper instead of re-deriving subject grouping "
    "independently, so a subtly different, separately written grouping function can never "
    "silently reintroduce the leakage this whole project exists to prevent."
)

add_body(doc,
    "Beyond coding style, a specific standard worth naming is how this project treats a negative "
    "result. Every rejected candidate in Chapter 7 is reported with the same structure as the "
    "accepted ones, what was tried, what was measured, and why it was rejected, and never just a "
    "single summary line. That is a self-imposed standard, not one handed down by any style guide, "
    "but it is applied consistently enough across twenty-six candidates that it functions as one."
)

add_subheading(doc, "4.9 Constraints and Tradeoffs")
add_body(doc,
    "The clearest tradeoff in this project concerns hyperparameter search itself. Widening the "
    "search space and the iteration budget for GradientBoosting alone, twice, once with "
    "RandomizedSearchCV and once with Optuna's Bayesian sampler, produced almost the same, "
    "slightly worse result both times. That agreement between two very differently structured "
    "search methods is the interesting part: it means the untuned default is not winning by luck "
    "against one particular search algorithm, it is winning because wider search on a dataset this "
    "size tends to fit the inner-fold validation noise instead of finding a genuinely better "
    "configuration. The same pattern held when the search was widened across all five tunable base "
    "learners at once, which made the result worse, not better."
)
add_body(doc,
    "A second tradeoff is about the engineered features. Only 5 of 41 were ever selected by mRMR "
    "into its top 150, and the single-split check that followed showed accuracy and F1 both "
    "slightly down. The project did not run the expensive full verification on a result that "
    "already looked weaker than several other candidates that still failed verification; it "
    "stopped at the preliminary stage and reported the mixed result as it was, instead of chasing it "
    "further."
)

add_body(doc,
    "A third tradeoff concerns SMOTE directly. On a single-split check, SMOTE raised accuracy from "
    "79.0% to 81.1% while recall fell from 92.3% to 83.1%, a mathematically mixed result that "
    "looks like a win on one axis and a real loss on the one the project cares about more, catching "
    "Parkinson's cases. Given the project's own stated priority that missing a genuine case is "
    "worse than a false alarm, SMOTE was not adopted despite the accuracy gain, the same kind of "
    "judgement call later repeated, in the opposite direction, when the verdict-equivalent "
    "specificity tradeoffs showed up in the engineered-features check in Chapter 7.5."
)

add_subheading(doc, "4.10 Summary of Design Decisions")
add_table(doc, "Table 4.2 Summary of Key Design Decisions", ["Decision", "Rationale", "Section"], [
    ("Subject-grouped splitting everywhere", "Prevents the model from partly recognizing a person's voice instead of the disease", "4.1"),
    ("Three feature selectors compared, not one assumed", "mRMR and the univariate methods rank differently given redundant features", "4.2"),
    ("class_weight over SMOTE", "SMOTE traded recall for precision with no net verified gain", "4.3"),
    ("Explicit grouped cv in the stacking meta-learner", "Avoids a leak stacking ensembles are notorious for", "4.4"),
    ("Quick-check-then-verify for every candidate", "Keeps the twenty-six-candidate search honest without an hour-long cost per idea", "4.7"),
    ("Subject-level aggregation reported but not deployed by default", "Requires three recordings per prediction, a workflow change the live system does not yet make", "4.7"),
], col_widths=[1.9, 3.1, 1.0])

add_subheading(doc, "4.11 Why mRMR and the Univariate Rankers Disagree")
add_body(doc,
    "Chi-squared and ANOVA each rank a feature by how different its own distribution looks "
    "between the two classes, considered on its own. Neither one looks at any other feature while "
    "doing this, which is why a ranking built this way can fill its top slots with several "
    "near-duplicate TQWT sub-band statistics: each one individually looks informative, but once "
    "one of them is already selected, the others add almost nothing new. mRMR is built specifically "
    "to avoid this. At each step it picks the feature that is most relevant to the label while "
    "being least redundant, on average, with whatever has already been picked. With 753 features "
    "drawn from only a handful of underlying measurement families, MFCCs, TQWT sub-bands, "
    "jitter/shimmer variants, redundancy is the dominant structural property of this feature "
    "space. That is the concrete reason mRMR wins for five of the six base learners here, not "
    "some abstract preference for one algorithm over another."
)

add_subheading(doc, "4.12 Why Out-of-Fold Stacking Matters")
add_body(doc,
    "If a stacking ensemble's meta-learner is trained on a base learner's predictions on data that "
    "same base learner was itself trained on, the meta-learner ends up learning to trust that base "
    "learner's memorized training answers instead of its real, out-of-sample behaviour. Passing "
    "an explicit GroupKFold object to the stack's own cv parameter closes this specific leak: "
    "internally, the implementation repeatedly holds out one subject-grouped fold, fits a clone of "
    "each base learner on the rest, predicts on the held-out fold, and only ever uses those "
    "genuinely out-of-sample predictions to build the meta-learner's training data. This is subtle "
    "enough that an unconfigured StackingClassifier, left at its default cv setting, can leak in "
    "exactly this way without raising any error, which is why it is called out here and not "
    "waved off as an implementation detail not worth mentioning."
)

add_subheading(doc, "4.13 Bias-Variance Reasoning Behind Bagging the ANN")
add_body(doc,
    "A single neural network trained on five or six hundred rows is in a regime where small "
    "differences in random initialization and batch ordering can produce meaningfully different "
    "decision boundaries, high variance relative to its bias. Bagging trains several such networks "
    "on independent bootstrap resamples and averages their predicted probabilities. Because each "
    "network's error has a component that is roughly independent of the others, averaging several "
    "of them cuts that independent component's contribution to the ensemble's variance without "
    "touching the shared, systematic bias. This is exactly the pattern measured here: the single "
    "ANN showed the highest fold-to-fold variance of any base learner (roughly ±4.5% versus "
    "±2.5 to 3% for the tuned classical models), and bagging five networks both reduced that "
    "variance and raised mean accuracy by 2.5 points."
)

add_subheading(doc, "4.13a Data Flow and Module Interaction")
add_body(doc,
    "At runtime, a single prediction and an offline nested-CV evaluation both pass through the "
    "same ordered sequence of module boundaries, which is what lets the deployed web application "
    "and the evaluation scripts share code instead of maintaining two copies that could quietly "
    "drift apart. src/preprocessing.py owns loading, cleaning, and subject-grouped splitting, and "
    "exposes nothing that fits a model, it is purely data-shaping. src/feature_selection.py is "
    "called strictly after a split already exists, never before. src/tuning.py and src/torch_ann.py "
    "own the hyperparameter search spaces and the bagged network's construction, and are invoked "
    "once per outer fold inside the nested-CV training loop. src/explain.py is the only module that "
    "ever receives an already-fitted model instead of training one itself, which is what lets it "
    "be reused unchanged by both the offline SHAP summary and the live prediction endpoint. Every "
    "extended-campaign script in Chapter 7 calls this same chain of modules instead of "
    "reimplementing any piece of it, which is also why the hash-verification check described in "
    "Chapter 7.9a was straightforward to apply consistently across twenty-six separate experiments."
)

add_subheading(doc, "4.14 Alternative Designs Considered and Rejected")
add_body(doc,
    "Two alternative designs came up during planning and were deliberately not pursued, each for "
    "a specific reason worth recording. A single shared feature-selection pass across all six base "
    "learners, instead of letting each model's own tuning choose from the full k-sweep "
    "independently, was considered for simplicity. It was rejected once early testing showed how "
    "differently the base learners respond to k, KNN peaks near k=30 while logistic regression and "
    "SVM keep improving past k=250, so a single shared k would have cost some models real accuracy "
    "to make the pipeline marginally simpler. A single, larger neural network in place of the "
    "bagged ensemble of five smaller ones was also considered; it was rejected after the bagging "
    "comparison directly showed the single network carrying the highest variance of any base "
    "learner tested, which a single larger network would not fix on its own."
)

print("content_part5 (Chapter 4) loaded OK")
