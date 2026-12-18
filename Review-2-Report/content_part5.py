# -*- coding: utf-8 -*-
"""Chapter 7: Methodology (expanded, with three new subsections for the
extended campaign)."""

start_chapter(doc, 7, "Methodology")
add_body(doc,
    "The implemented methodology follows the steps below. Each step corresponds to a module of the "
    "project source code, and every fold-sensitive step (scaling, feature selection, hyperparameter "
    "search, autoencoder training where applicable) is refit from scratch inside each outer "
    "cross-validation fold rather than fit once globally — the single discipline that separates "
    "an honest estimate from an optimistic one."
)

add_subheading(doc, "7.1 Dataset Collection")
add_body(doc,
    "The public Sakar et al. (2018/2019) Parkinson's voice dataset is used. It contains 756 voice "
    "recordings from 252 subjects (188 PD / 64 Healthy), 3 recordings per subject, and 753 acoustic "
    "features per recording (MFCCs, Tunable-Q Wavelet Transform decompositions, jitter, shimmer, "
    "harmonicity, RPDE, DFA, PPE). The dataset was verified with a direct subject-ID integrity check "
    "before any modeling began."
)
add_table(doc, "", ["Property", "Value"], [
    ("Subjects", "252 (188 PD / 64 Healthy)"),
    ("Recordings", "756 (3 per subject)"),
    ("Raw features", "753 acoustic features per recording"),
    ("Class balance", "74.6% PD / 25.4% Healthy"),
    ("Validation strategy", "5-fold outer / 3-fold inner nested GroupKFold (subject-grouped)"),
], col_widths=[2.2, 3.8])

add_subheading(doc, "7.2 Data Preprocessing")
add_bullets(doc, [
    "Check for and handle missing values and duplicate rows; separate input features from the target label.",
    "Standardize features with scikit-learn's StandardScaler, fit on the training fold only.",
    "Drop the subject-identifier column from every model's feature set — it carries no acoustic information and exists only to define grouping for leakage-safe splitting.",
])

add_subheading(doc, "7.3 Leakage-Safe Subject-Grouped Splitting (Novelty 1)")
add_body(doc,
    "Every split in the pipeline — the outer train/test split and every inner cross-validation "
    "fold — is grouped by subject using GroupKFold / GroupShuffleSplit, so a subject's three "
    "recordings always move together into either train or test, never both. This is verified "
    "directly: for every fold, the intersection of train-subject-IDs and test-subject-IDs is "
    "confirmed empty, rather than merely assumed from the splitting function's intent. This single "
    "discipline is the project's central methodological contribution — without it, a model can "
    "partly learn to recognize a specific person's voice rather than the pathology, which is exactly "
    "what inflates accuracy in a naive evaluation. This same verification pattern was carried forward "
    "unchanged into every extended-campaign experiment described in Section 11.6, including a custom "
    "nested design for the stacked-autoencoder replication in which even the autoencoder's own "
    "unsupervised training is confined to the correct subjects at every inner fold (Section 11.6.7)."
)

add_subheading(doc, "7.4 Feature Selection")
add_body(doc,
    "Three rankers are implemented and compared rather than one being assumed: Chi-squared "
    "(χ²), ANOVA F-test, and Minimum Redundancy Maximum Relevance (mRMR). Each is swept "
    "incrementally across k = 5–400 selected features, re-run inside every outer training fold so "
    "the selected feature set never sees the held-out test fold. mRMR@150 is the best subset for "
    "five of the six base learners; Chi²@k=300 is a documented, verified exception for SVM "
    "(84.0% vs. 83.6% accuracy)."
)

add_body(doc,
    "The swept range k = 5–400 was not chosen arbitrarily; it was widened twice in response to "
    "measured, model-specific behavior. k=30 was added after testing showed KNN specifically suffers "
    "from the curse of dimensionality well before the other base learners do: KNN's single-split "
    "accuracy dropped from 84.3% at k=30 to 79.1% at k=150, a direct, measured consequence of "
    "distance-based similarity becoming less meaningful as the number of dimensions grows. k=300 and "
    "k=400 were added in the opposite direction, after testing showed SVM and Logistic Regression "
    "both kept improving well past k=250: SVM peaked near k=400 (84.3% vs. 83.0% at k=250), and "
    "Logistic Regression peaked near k=300–400 (85.6% vs. 82.4% at k=150), before both declined "
    "beyond roughly k=450. Table 7.2 summarizes this per-model sensitivity."
)
kval_rows = [
    ("KNN", "k=30", "Distance-based similarity degrades sharply with added dimensions; 84.3% @k=30 vs. 79.1% @k=150"),
    ("Decision Tree", "mRMR@150 (production default)", "Single-tree splits are relatively insensitive to k in this range once max_features/ccp_alpha are tuned"),
    ("Logistic Regression", "k=300–400", "Linear boundary keeps benefiting from additional informative dimensions; 85.6% @k≈350 vs. 82.4% @k=150"),
    ("SVM", "Chi²@300 (documented exception)", "RBF kernel's implicit feature combination favors a wider pool; 84.3% @k≈400 vs. 83.0% @k=250"),
    ("Gradient Boosting", "mRMR@150 (production default)", "Boosted trees are comparatively robust to k in this range"),
    ("Bagged ANN", "mRMR@150 (production default)", "Bagging already manages the added-dimension variance; no measured benefit beyond k=150"),
]
add_table(doc, "Table 7.2 Per-Model Sensitivity to the Number of Selected Features (k)",
          ["Base Learner", "Best-Performing k (Measured)", "Explanation"], kval_rows, col_widths=[1.3, 1.6, 3.1])
add_body(doc,
    "This per-model variation is precisely why feature selection is implemented as a sweep compared "
    "empirically rather than a single fixed k applied uniformly: a k chosen to suit KNN would have "
    "silently cost SVM and Logistic Regression several accuracy points, and a k chosen to suit SVM "
    "would have pushed KNN well into its measured curse-of-dimensionality regime."
)

add_subheading(doc, "7.5 Class Imbalance Handling")
add_body(doc,
    "The 74.6%/25.4% PD/Healthy imbalance was addressed two ways and the better one kept: SMOTE "
    "oversampling on the training fold, and class_weight='balanced' inside the applicable base "
    "learners (Logistic Regression, SVM). SMOTE was tested under full nested cross-validation and "
    "showed no net verified gain — it traded recall for precision on a single-split check (92.3% "
    "→ 83.1% recall) — so it was not adopted into the final pipeline."
)

add_subheading(doc, "7.6 Base Learner Training")
add_body(doc,
    "Six base learners are each independently tuned via RandomizedSearchCV inside the inner "
    "cross-validation loop: K-Nearest Neighbors, Decision Tree, Logistic Regression, SVM (RBF "
    "kernel), Gradient Boosting (HistGradientBoostingClassifier), and a hand-built bagged PyTorch "
    "ANN (5 networks, verified to outperform a single ANN by nested-CV comparison)."
)

add_subheading(doc, "7.7 Stacking Ensemble Construction (Novelty 2)")
add_body(doc,
    "A scikit-learn StackingClassifier combines all six tuned base learners through a Logistic "
    "Regression meta-learner. The meta-learner is given explicit GroupKFold splits via its own cv "
    "parameter, so it trains only on out-of-fold predictions that each base model made on data it "
    "never saw during its own fit — this is the exact leak stacking ensembles are notorious "
    "for, and it is avoided by construction here, not by accident."
)

add_subheading(doc, "7.8 Nested Cross-Validation (Novelty 3)")
add_body(doc,
    "5-fold outer GroupKFold gives the honest, unbiased performance estimate, reported as mean "
    "± standard deviation across all five folds rather than a single number. 3-fold inner "
    "GroupKFold drives RandomizedSearchCV hyperparameter tuning, confined strictly to the outer "
    "training partition and never touching the outer test fold. Every candidate improvement to the "
    "pipeline was required to pass this full nested verification before being adopted — a quick "
    "single-split “win” was treated as a hypothesis, not a result. This discipline, and "
    "specifically the quick-check-then-verify sequencing it implies (a cheap single 80/20 "
    "subject-grouped split first, full 5-fold nested verification only if that looks promising), was "
    "applied identically to every one of the eleven extended-campaign candidates in Section 11.6."
)

add_subheading(doc, "7.9 Classification")
add_body(doc,
    "The stacking ensemble's Logistic Regression meta-learner outputs a calibrated probability of "
    "Parkinson's disease from the six base learners' out-of-fold predictions; a 0.5 decision "
    "threshold (tested against alternatives and left unchanged) gives the final PD / Healthy label."
)

add_subheading(doc, "7.10 Training Configuration")
add_table(doc, "", ["Parameter", "Value"], [
    ("Outer / inner CV", "5-fold / 3-fold, GroupKFold (subject-grouped)"),
    ("Hyperparameter search", "RandomizedSearchCV, scoring = F1, confined to the outer-training partition"),
    ("Feature selection", "Chi², ANOVA, mRMR, swept k = 5–400, re-fit per outer fold"),
    ("Meta-learner", "Logistic Regression (max_iter=2000), out-of-fold cv"),
    ("Bagged ANN", "5 PyTorch networks bagged, hidden_sizes=(128, 64, 32), dropout=0.5"),
    ("Random state", "Fixed (42) for reproducibility across all experiments"),
    ("Software stack", "Python, scikit-learn, PyTorch, SHAP"),
], col_widths=[2.2, 3.8])

add_subheading(doc, "7.11 Explainability Using SHAP")
add_body(doc,
    "SHAP (SHapley Additive exPlanations) explains every prediction. The explainer is dispatched by "
    "base-model type: TreeExplainer for tree-based learners (Decision Tree, Gradient Boosting), "
    "KernelExplainer (with a sampled background set) for Logistic Regression, SVM, KNN, and the "
    "bagged ANN. Per-feature contributions are ranked by strength and converted into a plain-language "
    "narrative sentence for the top contributing features, so a non-technical reader can see not just "
    "“94.6% PD probability” but why."
)

add_subheading(doc, "7.12 Performance Evaluation and Comparative Analysis")
add_body(doc,
    "The stacking ensemble is evaluated on Accuracy, Precision, Recall, F1-score, Specificity, and "
    "ROC-AUC, reported as mean ± standard deviation across the 5 outer folds, and compared "
    "directly against every individual base learner under the identical nested-CV protocol. The "
    "pipeline was additionally replicated on the original Oxford 22-feature dataset used by a base "
    "paper, to test methodology — not just the model — against that paper's claim under the "
    "same data."
)

# ---------------- NEW: three extended-campaign methodology subsections ----------------

add_subheading(doc, "7.13 Candidate Engineered Acoustic Features (Novelty 4)")
add_body(doc,
    "Beyond selecting a subset of the existing 753 raw features, a candidate set of 41 "
    "scientifically justified engineered features was designed and tested, each a deterministic, "
    "row-wise function of the recording's own existing columns — a ratio, product, difference, "
    "or sum — computed with no population statistic, and therefore leakage-free by construction, "
    "unlike scaling or selection, which must still be fit per fold. Eight feature families were "
    "constructed: jitter/shimmer perturbation ratios (4 features, capturing joint pitch/amplitude "
    "instability), nonlinear dynamics composites combining DFA, RPDE, and PPE (3 features), "
    "normalized coefficient-of-variation for each of the 13 MFCC coefficients (13 features), "
    "MFCC delta-to-level ratios approximating a normalized articulatory-change rate (5 features, "
    "motivated directly by the hypokinetic-dysarthria literature), adjacent tunable-Q wavelet "
    "sub-band energy ratios describing spectral slope (9 features), adjacent sub-band kurtosis "
    "differences describing changes in spectral peakedness (4 features), intensity-dynamics measures "
    "targeting hypophonia (2 features), and a formant-dispersion proxy for vowel space (1 feature). "
    "All 41 features were verified to introduce zero NaN and zero infinite values across the full "
    "dataset before any modeling step."
)
add_body(doc,
    "Following this project's quick-check-then-verify discipline, a single 80/20 subject-grouped "
    "split was evaluated first, comparing the existing 753-feature baseline against a 794-feature "
    "pool (753 original plus 41 engineered) with mRMR free to select from either set. The result "
    "showed accuracy and F1 both marginally lower than baseline, ROC-AUC essentially unchanged, and "
    "specificity marginally higher; only 5 of the 41 engineered features were selected into the "
    "top-150 by mRMR at all (full comparison in Table 11.10). Because this preliminary result did "
    "not clear the bar set by every other candidate this session — several rejected candidates "
    "had shown larger preliminary gains that still failed full verification — the full, "
    "expensive 5-fold nested verification was deliberately not run, consistent with the project's own "
    "stated rule not to claim improvement unless the evidence supports it."
)

add_subheading(doc, "7.14 Subject-Level Prediction Aggregation (Novelty 5)")
add_body(doc,
    "Every subject in the dataset contributes exactly three recordings sharing one ground-truth "
    "label. The production pipeline, like almost all published work in this space, scores each "
    "recording independently. This methodology instead tests aggregating a subject's three "
    "recording-level predictions — using the identical, unmodified stacking ensemble, the same "
    "features, and the same hyperparameters as the deployed model — into a single subject-level "
    "prediction, by majority vote of the three hard predictions and, equivalently here, by "
    "thresholding the mean of the three predicted probabilities at 0.5."
)
add_body(doc,
    "This is deliberately not a new model: no retraining, no feature change, no hyperparameter "
    "change. It is purely a change to how an already-held-out test fold's existing predictions are "
    "scored, and it works with the dataset's own repeated-measures structure to reduce "
    "recording-level prediction variance, rather than searching for a better classifier. A single "
    "80/20 preliminary split showed a sizeable apparent gain; per this project's discipline, that "
    "preliminary result was then verified under the full, standard 5-fold outer / 3-fold inner nested "
    "GroupKFold protocol, with the sanity check that the recording-level numbers reproduced inside the "
    "same script exactly matched the already-validated 85.8%/90.9% baseline before the subject-level "
    "aggregation numbers were trusted. The full, verified result is reported in Table 11.12 and is the "
    "one genuinely new finding in the entire extended campaign: subject-level aggregation improves "
    "accuracy by roughly 2.7 points and specificity — the model's long-standing weak point — "
    "by a further margin, with the improvement holding across all five outer folds, not just the "
    "preliminary split."
)
add_body(doc,
    "This result carries a direct deployment implication rather than being a pure accuracy number: "
    "using it operationally would require collecting three recordings per patient at prediction "
    "time and averaging the resulting probabilities, which is a workflow change from the current "
    "single-recording live-microphone and manual-entry prediction modes, not a drop-in model "
    "replacement. It is reported here as a verified, documented finding and an available optional "
    "mode, deliberately not yet wired into the default live workflow, pending a decision on whether "
    "the three-recording requirement is acceptable for the intended use case."
)

add_subheading(doc, "7.15 Independent Replication of a Published PCA-SVM / SAE-SVM Approach")
add_body(doc,
    "As a further, externally motivated test of whether a fundamentally different feature-extraction "
    "strategy could beat the existing ensemble, two models from Hoq, Uddin, and Park (2021) were "
    "independently reproduced on the same dataset used throughout this project: a PCA-SVM pipeline "
    "(StandardScaler-equivalent min-max normalization, PCA with up to 200 components matching the "
    "paper's own swept range, and a degree-2 polynomial-kernel SVM), and a SAE-SVM pipeline using a "
    "genuinely trained stacked autoencoder — five dense tanh-activated encoding layers with L1 "
    "sparsity regularization and a 180-dimensional latent bottleneck — whose 180 latent "
    "activations, not the raw 753 features, were fed to the same polynomial SVM. The autoencoder is a "
    "real, trained model: it minimizes reconstruction loss against its own input on the training "
    "partition only, with early stopping on a held-out validation slice carved from that training "
    "partition, and the downstream SVM never sees the raw features directly."
)
add_body(doc,
    "This replication was deliberately run twice, under two different levels of methodological "
    "strictness. The first pass used the paper's own reported, fixed hyperparameters (200 PCA "
    "components; polynomial kernel, degree 2, gamma=10, C=1 for both models) under a single level of "
    "5-fold subject-grouped GroupKFold, with and without a SMOTE-balanced secondary condition "
    "matching the paper's own reported variant. The second pass instead ran a genuinely nested search: "
    "for PCA-SVM, both the number of principal components and the SVM's kernel/C/gamma/degree were "
    "tuned inside a 3-fold inner GroupKFold on each outer training fold; for SAE-SVM, the autoencoder "
    "architecture itself was kept fixed (refitting it for every hyperparameter candidate was judged "
    "prohibitively expensive, and the source paper does not report an architecture search either), but "
    "a fresh autoencoder was trained per inner fold on that inner fold's training subjects only, and "
    "the downstream SVM's hyperparameters were genuinely selected using that inner fold's held-out "
    "subjects — with an explicit assertion, checked at every outer and inner split, that no "
    "subject's recordings ever crossed between a training and an evaluation partition, including "
    "during the autoencoder's own unsupervised training. Both replication passes are reported in full "
    "in Section 11.6.7 and Table 11.13, including the honest, documented list of methodological "
    "differences from the original paper."
)

add_subheading(doc, "7.16 Algorithmic Background: Why the Three Feature-Selection Rankers Disagree")
add_body(doc,
    "Chi-squared, ANOVA F-test, and mRMR are compared empirically rather than one being assumed "
    "because they optimize genuinely different criteria. The Chi-squared test measures the "
    "statistical dependence between a (binned) feature and the class label in isolation, asking only "
    "“how much does this one feature's distribution differ between PD and Healthy recordings?” "
    "The ANOVA F-test asks a related but distinct question — whether the feature's class-wise "
    "means differ more than its within-class variance would predict by chance — and tends to "
    "rank smoothly-varying continuous features differently from Chi-squared's binned, "
    "frequency-table view. Both are univariate: they rank every feature independently of every "
    "other feature, so a ranking of the top 150 Chi-squared or ANOVA features can contain several "
    "near-duplicate TQWT sub-band statistics that each individually look informative but add almost "
    "no new information once one of them is already included."
)
add_body(doc,
    "mRMR (Minimum Redundancy Maximum Relevance) is explicitly designed to avoid exactly that "
    "failure mode: at each step, it selects the feature that maximizes relevance to the label while "
    "minimizing average redundancy (mutual information) with features already selected. This is why "
    "mRMR@150 outperforms the two univariate rankers for five of the six base learners in this "
    "project — with 753 features drawn from only a handful of underlying measurement families "
    "(MFCC, TQWT, jitter, shimmer), redundancy is the dominant structural property of this feature "
    "space, and a selector that actively manages it has a structural advantage. The one documented "
    "exception, SVM with Chi²@300, is itself informative: SVM's RBF kernel already performs an "
    "implicit nonlinear combination of its input features, which may make it comparatively less "
    "sensitive to redundancy among inputs than the other five base learners, and more sensitive "
    "simply to having a wider pool of individually relevant features (k=300 rather than 150) to draw "
    "its margin from."
)

add_subheading(doc, "7.17 Algorithmic Background: Why Out-of-Fold Stacking Prevents Leakage")
add_body(doc,
    "A stacking ensemble's meta-learner is trained on the base learners' predictions, not on the raw "
    "features. If each base learner's predictions used to train the meta-learner come from that same "
    "base learner evaluated on the data it was itself fitted on, the meta-learner effectively sees "
    "each base model's memorized training answers rather than its genuine out-of-sample behavior, "
    "and will learn to trust a base learner's memorization rather than its generalization. Passing an "
    "explicit GroupKFold object to StackingClassifier's own cv parameter (Section 7.7's code excerpt "
    "in Chapter 11, Section 11.2) closes this specific leak: internally, the implementation "
    "repeatedly holds out one subject-grouped fold, fits a clone of each base learner on the "
    "remaining folds, predicts on the held-out fold, and only ever uses those held-out, genuinely "
    "out-of-sample predictions to build the meta-learner's training data. The final deployed base "
    "learners are still refit on the full training set for the deployed model's own predictions "
    "— only the meta-learner's training data is constructed this careful, held-out way. This "
    "mechanism is subtle enough that an un-configured StackingClassifier (its default cv parameter) "
    "can silently leak in exactly this fashion, which is why this project treats it as a Novelty "
    "worth stating explicitly rather than an implementation detail."
)

add_subheading(doc, "7.18 Algorithmic Background: Bias-Variance Rationale for Bagging the ANN")
add_body(doc,
    "A single neural network trained on 500-600 rows with hundreds of input features is in a regime "
    "where small differences in random initialization and mini-batch ordering can produce "
    "meaningfully different learned decision boundaries — high variance relative to its bias. "
    "Bagging (bootstrap aggregating) trains several such networks on independent bootstrap resamples "
    "of the training fold and averages their predicted probabilities. Because each network's error "
    "has a component that is roughly independent of the others' errors (different resamples, "
    "different random initializations), averaging N such networks reduces that independent-error "
    "component's contribution to the ensemble's variance by roughly a factor of N, while leaving the "
    "shared, systematic bias component unchanged. This is exactly the pattern observed in this "
    "project's own nested-CV comparison: the single ANN showed the highest fold-to-fold variance of "
    "any base learner tested (roughly ±4.5% vs. ±2.5–3% for the tuned classical "
    "models), and bagging five networks reduced both the variance and, consistent with the bias-"
    "variance decomposition, raised the mean accuracy by 2.5 points (80.0% → 82.5%)."
)

add_subheading(doc, "7.19 Algorithmic Background: Shapley Values and the Plain-Language Narrative")
add_body(doc,
    "SHAP values are grounded in cooperative game theory's Shapley value: for a prediction produced "
    "by a set of input features acting together, each feature's SHAP value is its average marginal "
    "contribution to the prediction, computed over every possible order in which features could be "
    "“added” to a baseline prediction. This additive structure — the sum of all "
    "features' SHAP values plus a baseline exactly equals the model's actual output for that "
    "prediction — is what makes SHAP values trustworthy as an explanation rather than a rough "
    "heuristic: unlike raw feature-importance rankings, they are guaranteed to account for the "
    "entire prediction, not just point at features that correlate with it. TreeExplainer computes "
    "these values exactly and efficiently for tree-structured models by exploiting the tree's "
    "structure directly; for the other model types in this project's stack (Logistic Regression, "
    "SVM, KNN, the bagged ANN), no such shortcut exists, so KernelExplainer approximates the Shapley "
    "values using a sampled background distribution — the approximation explicitly disclosed as "
    "a limitation in Chapter 4. The plain-language narrative generator then simply sorts each "
    "prediction's SHAP values by absolute magnitude and converts the top contributors into template "
    "sentences naming the feature, its measured value, its typical value for the predicted class, "
    "and the direction and approximate strength of its contribution."
)

add_subheading(doc, "7.20 Formal Definitions of Evaluation Metrics")
add_body(doc,
    "Every metric reported in this project is computed from the four entries of the confusion "
    "matrix produced by comparing predicted labels against the true, clinically recorded labels on "
    "a held-out fold: true positives (TP, PD correctly identified as PD), true negatives (TN, "
    "Healthy correctly identified as Healthy), false positives (FP, Healthy incorrectly flagged as "
    "PD), and false negatives (FN, PD incorrectly flagged as Healthy). Accuracy is the overall "
    "fraction of correct predictions, shown in Eqn. 7.1:"
)
def add_equation(doc, formula, label):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    r = p.add_run(formula)
    _set_run(r, size=Pt(12), italic=True)
    tab = r.add_tab() if hasattr(r, "add_tab") else None
    p2 = doc.add_paragraph()
    p2.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    r2 = p2.add_run(f"({label})")
    _set_run(r2, size=Pt(11))
    p2.paragraph_format.space_after = Pt(10)

add_equation(doc, "Accuracy = (TP + TN) / (TP + TN + FP + FN)", "Eqn. 7.1")
add_body(doc,
    "Precision (Eqn. 7.2) measures, of everyone the model flagged as PD, what fraction genuinely "
    "has PD — it penalizes false alarms. Recall, also called sensitivity (Eqn. 7.3), measures, "
    "of everyone who genuinely has PD, what fraction the model successfully flagged — it "
    "penalizes missed cases."
)
add_equation(doc, "Precision = TP / (TP + FP)", "Eqn. 7.2")
add_equation(doc, "Recall (Sensitivity) = TP / (TP + FN)", "Eqn. 7.3")
add_body(doc,
    "Specificity (Eqn. 7.4) is recall's mirror image computed on the Healthy class: of everyone who "
    "is genuinely healthy, what fraction the model correctly recognized as healthy. Because the "
    "dataset is imbalanced toward PD (74.6%), a model can achieve a deceptively high accuracy while "
    "performing poorly on specificity specifically — which is exactly why this project reports "
    "specificity as a disclosed, first-class metric throughout rather than only the easier, "
    "majority-class-favoring accuracy and recall."
)
add_equation(doc, "Specificity = TN / (TN + FP)", "Eqn. 7.4")
add_body(doc,
    "F1-score (Eqn. 7.5) is the harmonic mean of precision and recall, summarizing both in a single "
    "number that penalizes a model for being strong on only one of the two."
)
add_equation(doc, "F1 = 2 × (Precision × Recall) / (Precision + Recall)", "Eqn. 7.5")
add_body(doc,
    "ROC-AUC (Receiver Operating Characteristic — Area Under the Curve) is computed "
    "independently of any single decision threshold: it is the probability that the model assigns "
    "a higher predicted PD-probability to a randomly chosen PD recording than to a randomly chosen "
    "Healthy recording, averaged over every possible decision threshold (Eqn. 7.6, as implemented "
    "via trapezoidal integration of the true-positive-rate/false-positive-rate curve). A value of "
    "0.5 indicates a classifier no better than chance; 1.0 indicates perfect separation."
)
add_equation(doc, "ROC-AUC = ∫₀¹ TPR(f) d·FPR(f),  where f ranges over every possible decision threshold", "Eqn. 7.6")
add_body(doc,
    "Every one of these six quantities is computed per outer fold and then reported as a mean and "
    "standard deviation across all five outer folds (Chapter 11), so that both the typical "
    "performance and its fold-to-fold stability are visible together — a model with a high mean "
    "accuracy but a large standard deviation is, by this project's own standard, a less trustworthy "
    "result than one with a slightly lower mean but tighter spread, which is part of why several "
    "extended-campaign candidates with competitive mean accuracy (e.g., AdaBoost, Section 11.6.1) "
    "were still rejected once their variance was taken into account."
)

add_subheading(doc, "7.21 Data Flow and Module Interaction")
add_body(doc,
    "At runtime, a single prediction request and a single nested-CV training run both pass through "
    "the same ordered sequence of module boundaries, which is what makes it possible for the "
    "deployed web application (Chapter 10, Figure 10.3) and the offline evaluation harness (this "
    "chapter) to share code rather than maintaining two parallel implementations that could silently "
    "drift apart. src/preprocessing.py owns dataset loading, cleaning, and subject-grouped "
    "splitting, and exposes no function that fits anything — it is purely data-shaping. "
    "src/feature_selection.py and src/balancing.py each expose a single fit-on-training-data-only "
    "entry point and are called strictly after a split has already been produced by "
    "src/preprocessing.py, never before. src/tuning.py and src/torch_ann.py own hyperparameter "
    "search spaces and model construction respectively, and are called once per outer fold inside "
    "src/nested_cv_full_metrics.py's training loop (Appendix A.1). src/explain.py is the only module "
    "that ever receives an already-fitted model rather than training one itself, which is what "
    "allows it to be reused unchanged by both the offline SHAP summary script and the live "
    "webapp/backend/main.py endpoints. This layering — data-shaping, then fitting, then "
    "explaining, each confined to its own module and never reaching backward into an earlier stage "
    "— is the structural reason a change to, say, the feature-selection module cannot "
    "accidentally reintroduce a leakage bug into the splitting module: the dependency only flows one "
    "way."
)

print("content_part5 (Chapter 7) loaded OK")
