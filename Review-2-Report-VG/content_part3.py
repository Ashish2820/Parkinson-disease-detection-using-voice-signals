# -*- coding: utf-8 -*-
"""Chapter 1 (Introduction) and Chapter 2 (Project Description and Goals).
Opens the Arabic-numbered body section."""

sec2 = new_section(doc)
set_page_number_format(sec2, "decimal", start=1)
add_page_number_footer(sec2)

# ======================================================= CHAPTER 1
start_chapter(doc, 1, "Introduction")
add_body(doc,
    "Parkinson's disease is a progressive neurological disorder caused by the loss of "
    "dopamine-producing neurons in the brain. Its motor symptoms, tremor, slowness of movement, "
    "rigidity, are well known, but one of the earliest changes often shows up somewhere people "
    "don't expect: the voice. Up to 90% of people with Parkinson's eventually develop some kind of "
    "speech impairment, usually a combination of reduced loudness, flattened pitch, a breathy or "
    "strained voice, and small but measurable instability in how the vocal folds vibrate from one "
    "cycle to the next. These changes can be picked up with a microphone long before a formal motor "
    "diagnosis, which is what makes voice such an attractive signal for screening."
)
add_body(doc,
    "This project, NeuroVoice, builds and rigorously tests a machine learning pipeline that "
    "predicts Parkinson's disease from a short recording of sustained vowel phonation. The "
    "pipeline itself is nothing unusual, a stacking ensemble of six base learners with feature "
    "selection and class imbalance handling. What sets this project apart is how much weight it puts on getting "
    "the evaluation right. The dataset used here has three recordings per subject, and if those "
    "three recordings are allowed to land on both sides of a train/test split, the model can "
    "partly learn to recognize a person's voice instead of the disease, which inflates accuracy in "
    "a way that has nothing to do with how the model would perform on someone it has never heard. "
    "Every split in this project, down to every cross-validation fold, keeps a subject's "
    "recordings together and this is checked directly rather than assumed."
)
add_body(doc,
    "That discipline turned out to matter more than almost anything else tried over the course of "
    "the project. Across a long search for ways to push accuracy higher, swapping in stronger "
    "algorithms, widening hyperparameter search, adding engineered features, replicating a "
    "published alternative model, almost nothing moved the needle once properly verified. The one "
    "thing that did work was not a better model at all, but a better use of the data's own "
    "structure: averaging a subject's three recordings into one prediction instead of scoring each "
    "separately. That finding, and the twenty-five rejected attempts that came before it, are the "
    "real content of this report."
)

add_subheading(doc, "1.1 Objective")
add_body(doc,
    "The goal of this project is to build, train, and honestly evaluate an AI-powered "
    "Parkinson's disease detection framework that:"
)
add_bullets(doc, [
    "classifies a voice recording as Parkinson's or Healthy using a stacking ensemble of six independently tuned base learners, comparing feature selection across three methods instead of assuming one in advance;",
    "validates every result under subject-grouped nested cross-validation, so the reported accuracy reflects performance on truly unseen people, not unseen recordings of already-seen people;",
    "explains every prediction with SHAP, translated into a plain-language sentence a non-technical reader can follow;",
    "tests, with full nested verification, whether a wide range of plausible improvements, alternative algorithms, deeper hyperparameter search, engineered features, a different feature-extraction strategy entirely, actually beat the baseline instead of being assumed to;",
    "is delivered as a working web application with dataset-sample, manual-entry, and live-microphone prediction, so the validated model is something people can actually use instead of a result trapped in a notebook.",
])

add_subheading(doc, "1.2 Motivation")
add_body(doc,
    "A lot of published work on voice-based Parkinson's detection reports accuracy numbers in the "
    "high 90s on datasets that, like the one used here, have several recordings per subject. Very "
    "little of that work says whether the split that produced the number was grouped by subject. "
    "This project did not take that gap on faith. Replicating a base paper's own evaluation on the "
    "same Oxford dataset it uses, under subject-grouped validation, the claimed 98.86% accuracy "
    "fell to 82.21%, a sixteen-point difference explained by nothing except the split strategy. "
    "That single result is a large part of why this project treats rigor as the actual deliverable, "
    "not a formality attached to a model."
)
add_body(doc,
    "The second motivation is more personal to how the project unfolded. After the model was "
    "built and validated for the first review, the natural next question was whether it could be "
    "made better. Over several weeks, a long list of candidates was tried: stronger gradient "
    "boosting libraries, deep tabular architectures, wider hyperparameter search, a batch of new "
    "engineered features, even a full replication of another paper's approach. Almost every one "
    "looked at least a little promising on a quick check, and almost every one failed once checked "
    "properly. That pattern, repeated enough times, became a finding in its own right: on a dataset "
    "this size, searching harder tends to find configurations that fit the inner validation noise, "
    "not configurations that are actually better. The one idea that did work worked precisely "
    "because it didn't search for anything; it just used the three recordings the dataset already "
    "gives you per person."
)

add_body(doc,
    "Parkinson's disease is also, worldwide, the fastest-growing neurological disorder by "
    "prevalence, and because its incidence rises sharply with age, the absolute number of people "
    "living with it keeps climbing as populations age. None of that changes what this project "
    "measures, but it is part of why early, low-cost screening signals matter in the first place: "
    "an intervention started earlier tends to work better, and a repeatable acoustic measure can "
    "help track how someone's symptoms are changing over time instead of giving a single yes-or-no "
    "answer once."
)

add_subheading(doc, "1.3 Background")
add_body(doc,
    "Turning a voice recording into usable features goes back decades, and the Sakar et al. "
    "dataset used in this project, like most work in this area, follows established practice: "
    "jitter and shimmer measures of pitch and amplitude instability, MFCCs describing the "
    "spectral envelope, tunable-Q wavelet transform sub-bands, and nonlinear dynamics measures "
    "such as DFA, RPDE and PPE that have been shown, including in this project's own SHAP "
    "analysis, to be strongly associated with Parkinson's voice changes. The dataset carries 753 "
    "such features per recording, extracted once by the original researchers rather than computed "
    "fresh here."
)
add_body(doc,
    "On the modelling side, the base learners used in the stacking ensemble, KNN, a decision tree, "
    "logistic regression, an SVM, gradient boosting, and a bagged neural network, are each "
    "well-established on their own, and the ensemble combines them through an out-of-fold "
    "meta-learner so the combination does not leak information between members. Later in the "
    "project, the search for improvement reached toward newer architectures as well: LightGBM and "
    "CatBoost as modern boosting libraries, TabNet and FT-Transformer as deep learning approaches "
    "built specifically for tabular data, and a stacked autoencoder replicated from a 2021 paper "
    "that reports strong results on a dataset related to this one. None of these beat the existing "
    "ensemble once tested properly, a result discussed in full in Chapter 7."
)

add_subheading(doc, "1.4 Report Organization")
add_body(doc,
    "Chapter 2 states the problem, the project's goals, what it explicitly does not attempt, and "
    "the literature this work sits alongside. Chapter 3 specifies the dataset, requirements, and "
    "the technology stack actually used. Chapter 4 is the main technical chapter: how the pipeline "
    "works end to end, and the design choices behind it. Chapter 5 covers the schedule and the "
    "risks that came up along the way. Chapter 6 walks through the deployed web application with "
    "real screenshots. Chapter 7 is the evidence chapter, every measured result, the twenty-six "
    "candidate improvements tested, and what they showed. Chapter 8 closes with what the project "
    "contributes, what it does not claim, and what was learned. References and a short code "
    "appendix follow."
)

# ======================================================= CHAPTER 2
start_chapter(doc, 2, "Project Description and Goals")
add_body(doc,
    "NeuroVoice is framed less as a single model and more as an argument about how this kind of "
    "model should be evaluated. A classifier that reports one accuracy number from one split "
    "answers very little on its own: how stable is that number across different splits, does it "
    "survive when a real improvement is tried, and is the number even measuring what it "
    "claims to measure. Each goal in this chapter was chosen to answer one of those questions with "
    "an actual measurement, reported in Chapter 7 instead of taken on faith here."
)

add_subheading(doc, "2.1 Problem Statement")
add_body(doc,
    "Given a voice recording (or, for the live system, the acoustic features extracted from one), "
    "predict whether the speaker has Parkinson's disease, with a probability rather than a bare "
    "label; do this using features selected under the same fold-safe discipline as the rest of the "
    "pipeline; validate the result so it reflects performance on unseen subjects, not unseen "
    "recordings; explain the prediction in a way a non-technical reader can follow; and stay "
    "upfront, throughout, about where the model is weak and not just where it is strong."
)
add_body(doc,
    "The dataset's own structure makes the third requirement the hardest one to get right, and "
    "the one this project leans on most. Each of the 252 subjects contributes three recordings "
    "sharing one label. A random, recording-level split will routinely put two of a subject's "
    "recordings in training and the third in test, and a model scored that way is, in part, "
    "recognizing a familiar voice instead of detecting a disease. This project did not assume that "
    "risk away; it measured the effect directly on more than one dataset (Chapter 7.6)."
)

add_subheading(doc, "2.2 Project Goals")
add_bullets(doc, [
    "Goal 1, Classification: train the stacking ensemble and report its accuracy, F1, and fold-to-fold variance under full nested cross-validation, not a single split.",
    "Goal 2, Feature Selection: compare Chi-squared, ANOVA, and mRMR empirically across a swept range of k, rather than picking one method in advance.",
    "Goal 3, Explainability: explain every prediction with SHAP and render it as a plain-language narrative, not a bare set of numbers.",
    "Goal 4, Rigor Campaign: test, under the same nested-CV discipline, whether any of a wide range of candidate improvements genuinely beats the baseline, and report the ones that fail as carefully as the one that succeeds.",
    "Goal 5, Deployment: ship a working web application (FastAPI backend, browser dashboard) supporting dataset-sample, manual-entry, and live-microphone prediction, with a prediction history.",
])

add_subheading(doc, "2.2a Non-Goals")
add_body(doc,
    "A few things are deliberately out of scope, stated here so the project's claims are not read "
    "as broader than they are. NeuroVoice does not claim to replace a neurologist's diagnosis; it "
    "is positioned as a screening aid. It is evaluated on one dataset's recording protocol "
    "(sustained vowel phonation, lab conditions); performance on noisy, field-recorded, or "
    "multi-language speech has not been measured. It does not attempt disease staging or severity "
    "scoring, since the dataset provides only a binary label. And the live-microphone mode, "
    "because it can only recompute a reduced subset of features from raw audio in real time, is "
    "explicitly a secondary, smaller-scope mode, not the validated 753-feature pipeline described "
    "throughout this report."
)

add_subheading(doc, "2.3 Literature Survey")
add_body(doc,
    "Table 2.1 lists a representative set of recent studies in voice-based Parkinson's detection, "
    "the specific gap each leaves relative to this project, and is read together with Section 2.3a "
    "below, which adds the one paper whose models were independently reproduced here."
)
lit_rows = [
    ("Khan et al. (2025), FPGA-based PD detection from voice", "Non-invasive, portable FPGA implementation of a voice classifier.", "No subject-grouping mentioned in its reported 98.86% accuracy; this project's own replication on the same dataset settles at 82.21% once grouped (Chapter 7.6)."),
    ("Khedimi et al. (2025), unified deep ensemble for PD detection and severity", "Deep multimodal fusion with Borderline-SMOTE for imbalance.", "Heavy multi-branch architecture, harder to deploy; no independent explainability check."),
    ("Sedigh Malekroodi et al. (2025), ML/DL systematic review", "XRFILR model combining recursive feature elimination with explainable AI.", "Authors themselves note imbalance and interpretability remain open."),
    ("Pramanik et al. (2021), decision forests for PD detection", "Interpretable feature-importance rankings.", "No comparative feature-selection method; lower accuracy than ensemble approaches."),
    ("Moradi et al. (2022), noninvasive biomarkers via SVM", "Explores genetic/biomarker data with SVM beyond voice alone.", "Only 88.9% accuracy; the DBSCAN component shows weak specificity (38.89%), a similar weak point to this project's own."),
    ("Maskeliūnas et al. (2022), hybrid U-Lossian network", "Hybrid deep architecture for both screening and severity.", "Needs more training data and compute than a lightweight pipeline; broader scope than binary screening."),
    ("Quan, Ren & Luo (2021), dynamic speech features", "Explores articulation-transition and F0-trend features over static ones.", "Dynamic feature extraction is considerably more complex than the static MDVP-style features used here."),
    ("Tougui, Jilbab & El Mhamdi (2022), PD Predict smartphone system", "Deployed system, nested subject-wise cross-validation.", "Only 65-75% accuracy on real smartphone recordings, reflecting harder field conditions than lab data."),
    ("Suppa et al. (2022), large clinical SVM cohort", "115 PD and 108 healthy controls across disease stages and medication state.", "Larger and more clinically detailed than this project's UCI-style dataset; not directly comparable."),
    ("Xu et al. (2025), interpretable speech-based PD detection", "Uses F0, jitter, shimmer, NHR, nonlinear measures with an interpretability focus.", "Relies on conventional features; external validation on larger clinical datasets still needed."),
    ("Hoq, Uddin & Park (2021), PCA-SVM / SAE-SVM for PD detection", "PCA and a stacked autoencoder feeding an SVM, strong reported accuracy.", "Single 70/30 split; this project's own replication under 5-fold subject-grouped CV (Chapter 7.9) lands well below the paper's claim."),
    ("Hires et al. (2023), inter-dataset generalization study", "Evaluates models across four datasets.", "Shows models trained on one dataset transfer poorly to another; documents the problem without solving it."),
    ("Pinto Neto (2024), comparative study across three datasets", "Examines how conclusions shift across three different recording protocols.", "Conventional ML rather than end-to-end models; differing conditions limit one unified conclusion."),
]
add_table(doc, "Table 2.1 Literature Survey Summary", ["Study", "Merit", "Gap Relative to NeuroVoice"], lit_rows,
          col_widths=[1.9, 1.7, 2.4])
add_body(doc,
    "Read together, these studies fall into two groups. One reports strong accuracy without saying "
    "whether the split was subject-grouped, which this project's own Oxford-dataset replication "
    "(Chapter 7.6) suggests is a real risk, not a theoretical one. The other reports lower but more "
    "carefully validated numbers under field conditions, and NeuroVoice's own 85.8% sits in that "
    "same credible range once leakage is controlled for."
)
add_body(doc,
    "A few entries deserve a closer look individually. Khan et al.'s FPGA prototype is attractive "
    "for the same reason this project cares about deployment, it turns a classifier into something "
    "practically usable, but its headline 98.86% accuracy comes from a single 70/30 split with "
    "no mention of whether recordings from the same subject were kept apart. This project rebuilt "
    "the same evaluation on the same Oxford dataset under subject-grouped nested CV instead of "
    "taking that gap on faith, and watched the number fall to 82.21%, reported in full in Chapter "
    "7.1 and not summarized away here. Tougui, Jilbab and El Mhamdi's PD Predict system is the "
    "closest in spirit to this project's own standard. It validates with nested subject-wise "
    "cross-validation and reports plainly that its smartphone-recorded accuracy, 65 to 75 percent, "
    "is well below what lab-recorded datasets usually claim. That gap between lab and field "
    "conditions is not something this project has tested directly, since NeuroVoice's own dataset "
    "is lab-recorded too, but it is a useful reminder that the 85.8% reported here should be read "
    "as a lab-conditions number, not a field-deployment one."
)
add_body(doc,
    "Hoq, Uddin and Park's paper stood out enough to warrant a full, independent reproduction "
    "instead of just a summary line, both because its reported numbers were strong and because it uses "
    "a dataset close enough to this project's own that a fair comparison was actually possible. "
    "That reproduction, and what it found, is described next."
)

add_subheading(doc, "2.3a The Paper Reproduced for This Project")
add_body(doc,
    "Hoq, Uddin and Park (2021), on a dataset from the same Sakar research group used throughout "
    "this project, report a PCA-SVM pipeline (200 principal components, degree-2 polynomial "
    "kernel) at 88.9% accuracy and a stacked-autoencoder SVM (five dense layers, 180-dimensional "
    "bottleneck) at 93.5%. Both models were rebuilt here and actually trained, not approximated, "
    "then tested twice, once using the paper's own reported hyperparameters, and once with a "
    "properly nested inner-fold search. Neither version beat NeuroVoice's own ensemble under this "
    "project's stricter subject-grouped protocol. The full results and the specific, disclosed "
    "differences from the original paper's own methodology are in Chapter 7.9."
)

add_subheading(doc, "2.4 Scope")
add_body(doc,
    "The project covers the full pipeline, preprocessing, comparative feature selection, six "
    "tuned base learners combined through a stacking ensemble, SHAP explainability, and the web "
    "platform built around it. Beyond the baseline pipeline, the scope extends to an eleven-item "
    "rigor campaign, alternative algorithms, deep hyperparameter search, engineered features, the "
    "replicated paper, a dataset-compatibility check, and subject-level aggregation, bringing the "
    "total to twenty-six independently verified candidate improvements across the project's full "
    "history. Of those, two were adopted: a bagged neural network base learner, and subject-level "
    "aggregation as an optional, documented mode not yet wired into the live single-recording "
    "workflow."
)

add_subheading(doc, "2.5 Stakeholders and Beneficiaries")
add_body(doc,
    "The intended user is a clinician or researcher looking for a fast, explainable first read on "
    "a voice sample before deciding whether further clinical assessment is warranted. A second "
    "beneficiary is anyone extending this line of work: because every result in Chapter 7 is backed "
    "by a saved, reproducible script, it is the project's methodology that becomes reusable, and "
    "its code is only part of that."
)

add_body(doc,
    "For either group, the key thing the system offers is a second opinion that comes with its "
    "own reasoning attached and its own disclosed limits, not a black-box verdict. A clinician "
    "does not need to trust the model blindly to find it useful; the SHAP narrative gives them "
    "something to check against their own judgement, and the specificity weakness disclosed "
    "throughout Chapter 7 tells them specifically where to be more cautious rather than leaving "
    "them to discover it on their own."
)

add_subheading(doc, "2.6 Why These Five Goals")
add_body(doc,
    "Goal 1 and Goal 2 together answer the most basic question, does the model work and was the "
    "feature set chosen on evidence rather than habit. Goal 3 exists because a confident-looking "
    "prediction is not automatically a trustworthy one; without an explanation, a right answer and "
    "a wrong one look identical to the person reading the result. Goal 4 exists because this "
    "project's own early results, like most of the field's, could easily have been overstated if "
    "left unchecked, and the only way to find that out is to actually try to break the baseline and "
    "see what survives. Goal 5 exists because a validated model that never leaves a notebook is not "
    "yet useful to anyone. Read this way, the five goals build on each other as a chain rather than "
    "sitting side by side as independently nice features."
)

add_subheading(doc, "2.6a Alternative Designs Considered and Rejected")
add_body(doc,
    "Two alternative framings of the whole project were considered before settling on the one "
    "described here. The first was to treat the extended rigor campaign as a single combined "
    "hyperparameter search over model choice, feature set, and tuning strategy all at once, "
    "searched together instead of tested as twenty-six separate, individually verified "
    "candidates. This was rejected because a combined search would have made it impossible to say "
    "which specific change was responsible for any result, and would have reproduced, at a larger "
    "scale, the same overfitting-to-inner-folds problem that Chapter 7.4 found when hyperparameter "
    "search alone was widened. The second was to treat subject-level aggregation as the default "
    "evaluation unit from the start, reporting only the 88.5% figure and leaving out the 85.8% "
    "recording-level baseline alongside it. This was rejected because the live application "
    "currently predicts from a single recording, and reporting only the aggregated number would "
    "have overstated what the deployed, single-recording system actually delivers today."
)

add_subheading(doc, "2.7 Assumptions and Dependencies")
add_bullets(doc, [
    "The 753-feature extraction pipeline used by the primary dataset is assumed fixed to Sakar et al.'s own method; no dataset sharing that exact pipeline was found elsewhere (Chapter 7.6), so no external dataset could be concatenated without re-implementing it from raw audio.",
    "The live-microphone mode is assumed to run on whatever subset of features can be honestly recomputed from browser-captured audio in real time, which is smaller than the validated 753-feature set and is disclosed as a separate, smaller-scope mode.",
    "GPU acceleration speeds up the deep-learning candidates (TabNet, FT-Transformer, the autoencoder) but is not required for the deployed model, which trains and predicts comfortably on CPU.",
    "Subject-level aggregation assumes three recordings are available per prediction; the current live workflow provides only one, so this mode is reported as verified but not yet integrated.",
])

add_subheading(doc, "2.8 Success Criteria")
add_body(doc,
    "Each goal is paired below with the measured outcome that settles it, all reported in full in "
    "Chapter 7."
)
add_bullets(doc, [
    "Goal 1: nested-CV accuracy and F1 reported with standard deviation, not a point estimate. Met at 85.8% ± 3.79% accuracy, 90.9% ± 2.49% F1.",
    "Goal 2: a documented, evidence-based choice of selector per model, not one method assumed throughout. Met: mRMR@150 for five of six models, Chi²@300 verified better for SVM specifically.",
    "Goal 3: every prediction accompanied by a SHAP-based explanation and a generated plain-language sentence. Met, and demonstrated live in Chapter 6.",
    "Goal 4: every candidate improvement tested under the same nested-CV discipline as the baseline, with both successes and failures reported. Met, twenty-six candidates tested, two adopted.",
    "Goal 5: a working, demonstrable web application, verified against the live running stack rather than only described. Met, Chapter 6.",
])

print("content_part3 (Chapters 1-2) loaded OK")
