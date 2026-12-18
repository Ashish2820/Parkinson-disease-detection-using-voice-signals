# -*- coding: utf-8 -*-
"""Chapter 12 (Summary), References, and the main-body section's close."""

start_chapter(doc, 12, "Summary")
add_body(doc,
    "NEUROVOICE: An AI-Powered Intelligent Framework for Parkinson's Disease Detection Using Voice "
    "Signals has been fully implemented, validated, and subsequently extended with a further round "
    "of independently verified experimentation. A leakage-free, subject-grouped pipeline was built "
    "on the Sakar et al. voice dataset (756 recordings, 252 subjects); three feature-selection "
    "techniques were compared empirically rather than assumed; six base learners were independently "
    "tuned and combined through a stacking ensemble with an out-of-fold meta-learner; and twenty-six "
    "candidate improvements in total — fifteen at Review-2 and eleven more afterward — were "
    "each verified under full nested cross-validation or an equivalently rigorous protocol."
)
add_body(doc,
    "The resulting system achieves an honestly validated 85.8% accuracy and 90.9% F1-score at the "
    "recording level, directly outperforming every individual base model, and the same "
    "leakage-driven inflation documented in base-paper-style single-split evaluation (98.86% claimed, "
    "82.21% reproduced on the identical dataset) was independently confirmed and corrected for in "
    "this project's own pipeline. Beyond Review-2, this project went on to test — and honestly "
    "reject, on evidence — four alternative base-learner algorithms, two deep-learning "
    "architectures, two independent hyperparameter-tuning strategies, a candidate set of 41 "
    "engineered acoustic features, and an independently published PCA-SVM/SAE-SVM alternative "
    "feature-extraction approach replicated under two separate levels of methodological rigor. The "
    "one genuinely new finding from this extended campaign is that aggregating a subject's three "
    "recordings into a single prediction — the same model, unmodified — raises accuracy to "
    "88.5% and F1 to 92.7%, with specificity also improving, verified across all five outer folds of "
    "a full nested cross-validation."
)
add_body(doc,
    "SHAP-based explainability is attached to every prediction and rendered as a plain-language "
    "narrative, and the complete system is deployed as a working web application supporting "
    "dataset-sample, manual-entry, and live-microphone prediction with prediction history."
)
add_body(doc,
    "Taken as a whole, this project's strongest result is arguably not a number but a demonstration: "
    "across twenty-six independently verified experiments spanning six alternative algorithms, two "
    "deep-learning architectures, two hyperparameter-search strategies, a candidate engineered-"
    "feature set, two independently published models replicated under this project's own protocol, "
    "a two-dataset compatibility investigation, and one structural change to the evaluation unit "
    "itself, only the last of these — the one that worked with the data's own repeated-measures "
    "structure instead of searching for a better model — produced a verified, fold-consistent "
    "gain. For a project whose central thesis is that evaluation discipline matters more than model "
    "sophistication on a dataset this size, that pattern is itself the strongest evidence for the "
    "thesis, independent of any single accuracy figure."
)
add_body(doc,
    "Finally, it is worth stating plainly what this project does and does not claim. It does not "
    "claim a new state-of-the-art accuracy figure for Parkinson's voice detection, nor that the "
    "deployed 85.8%/90.9% stacking ensemble, or even its 88.5%/92.7% subject-level-aggregated "
    "variant, is the ceiling of what is achievable on this problem with a larger dataset, a "
    "differently collected cohort, or genuinely more training data. What it does claim, and what "
    "twenty-six independently verified experiments were run specifically to support, is that these "
    "particular numbers are honest: they were produced under a validation protocol that never lets a "
    "subject's own voice leak between training and testing, that distinguishes a promising-looking "
    "single split from a verified result at every step, and that is willing to report in full detail "
    "when a plausible, well-motivated idea does not work rather than quietly omitting it."
)
add_body(doc,
    "The project also leaves a concrete, reusable methodological template behind it: the "
    "quick-check-then-verify sequencing, the pre/post SHA-256 experiment-isolation protocol "
    "(Section 11.10), and the explicit distinction between “promising on a single split” and "
    "“verified under nested cross-validation” were applied uniformly across all twenty-six "
    "candidates, not improvised differently for each one. Any future extension of this project — "
    "a new dataset, a new feature family, a new model — can be dropped into that same template "
    "and will inherit the same honesty guarantees by construction, which is arguably a more durable "
    "contribution than any one of the twenty-six individual results."
)
add_subheading(doc, "12.1 Revised Future Work")
add_body(doc,
    "Because this project's own extended campaign has now tested the previously identified "
    "“genuinely untested lever” — engineered features — and found it not promising, "
    "future work is revised accordingly:"
)
add_bullets(doc, [
    "Integrating subject-level aggregation into the live workflow as an optional, explicitly labeled higher-confidence mode, requiring three recordings per patient, alongside the existing single-recording mode.",
    "Validation on a larger, independently collected clinical cohort, ideally recorded under the same exact feature-extraction pipeline used here, rather than a dataset requiring a different, approximate feature set.",
    "A clinical pilot study comparing live-microphone performance against curated lab recordings, now that the live-microphone path's limitations (Section 4, Limitations) are explicitly documented rather than implicit.",
    "Revisiting engineered features with a narrower, more targeted set built specifically around the five features this campaign's mRMR selection found informative, rather than the full 41-feature candidate pool, as a smaller and cheaper follow-up experiment.",
    "Investigating whether a dataset sharing the exact 754-feature Sakar extraction pipeline exists or can be obtained through direct contact with the original research group, since no such dataset was found through public repository search.",
])

doc.add_page_break()

# ----------------------------------------------------------------- REFERENCES
heading_center("REFERENCES")
refs = [
    "Khan, M., Moiz, A., Khan, G. N., Wajid, M., Usman, M., & Ali, J. (2025). An FPGA prototype for Parkinson’s disease detection using machine learning on voice signal. IEEE Access, 13, 91113–91128.",
    "Quan, C., Ren, K., & Luo, Z. (2021). A deep learning based method for Parkinson's disease detection using dynamic features of speech. IEEE Access, 9, 10239–10252.",
    "Ghaheri, P., Shateri, A., & Nasiri, H. (2023). PD-ADSV: An automated diagnosing system using voice signals and hard voting ensemble method for Parkinson's disease. Software Impacts, 16, Article 100504.",
    "Xavier, D., Felizardo, V., Ferreira, B., Zacarias, H., Pourvahab, M., Souza-Pereira, L., & Garcia, N. M. (2025). Voice analysis in Parkinson's disease: A systematic literature review. Artificial Intelligence in Medicine, 163, Article 103109.",
    "Karaman, O., Çakın, H., Alhudhaif, A., & Polat, K. (2021). Robust automated Parkinson disease detection based on voice signals with transfer learning. Expert Systems with Applications, 178, Article 115013.",
    "Dao, Q., Jeancolas, L., Mangone, G., Sambin, S., Chalançon, A., Gomes, M., Léhéricy, S., Corvol, J.-C., Vidailhet, M., Arnulf, I., Delacrétaz, D. P., & El-Yacoubi, M. A. (2025). Detection of early Parkinson's disease by leveraging speech foundation models. IEEE Journal of Biomedical and Health Informatics, 29(7), 5181–5190.",
    "Pah, N. D., Indrawati, V., & Kumar, D. K. (2023). Voice-based SVM model reliability for identifying Parkinson's disease. IEEE Access, 11, 144296–144305.",
    "Lin, C.-H., Wang, F.-C., Kuo, T.-Y., Huang, P.-W., Chen, S.-F., & Fu, L.-C. (2022). Early detection of Parkinson's disease by neural network models. IEEE Access, 10, 19033–19044.",
    "Sakar, B. E., Isenkul, M. E., Sakar, C. O., Sertbas, A., Gurgen, F., Delil, S., Apaydin, H., & Kursun, O. (2013). Collection and analysis of a Parkinson speech dataset with multiple types of sound recordings. IEEE Journal of Biomedical and Health Informatics, 17(4), 828–834.",
    "Momeni, N., Whitling, S., & Jakobsson, A. (2025). Interpretable Parkinson's disease detection using group-wise scaling. IEEE Access, 13, 29147–29161.",
    "Zahir, A., Yu, J., Jun, J.-S., Park, K., Kim, R., & Jeong, H. (2026). A machine learning approach to voice-based Parkinson disease screening using multiview spectrogram and speech recognition features: Diagnostic study. JMIR Medical Informatics, 14, e94063.",
    "Xu, H., Xie, W., Pang, M., Li, Y., Jin, L., Huang, F., & Shao, X. (2025). Non-invasive detection of Parkinson's disease based on speech analysis and interpretable machine learning. Frontiers in Aging Neuroscience, 17, 1586273.",
    "Rahmatallah, Y., Kemp, A. S., Iyer, A., Pillai, L., Larson-Prior, L. J., Virmani, T., & Prior, F. (2025). Pre-trained convolutional neural networks identify Parkinson's disease from spectrogram images of voice samples. Scientific Reports, 15, 7337.",
    "Tougui, I., Zakroum, M., Karrakchou, O., & Ghogho, M. (2024). Transformer-based transfer learning on self-reported voice recordings for Parkinson's disease diagnosis. Scientific Reports, 14, 30131.",
    "Pinto Neto, O. (2024). Harnessing voice analysis and machine learning for early diagnosis of Parkinson's disease: A comparative study across three datasets. Journal of Voice.",
    "Khedimi, M., et al. (2025). A unified deep learning ensemble framework for voice-based Parkinson's disease detection and motor severity prediction.",
    "Sedigh Malekroodi, H., et al. (2025). Voice-based detection of Parkinson's disease using machine and deep learning approaches: A systematic review.",
    "Pramanik, M., et al. (2021). Machine learning methods with decision forests for Parkinson's detection.",
    "Moradi, S., et al. (2022). Identification of novel noninvasive diagnostic biomarkers in Parkinson's disease using SVM.",
    "Maskeliūnas, R., et al. (2022). A hybrid U-Lossian deep learning network for screening and evaluating Parkinson's disease.",
    "Saravanan, S., et al. (2022). A systematic review of AI-based approaches for the diagnosis of Parkinson's disease.",
    "Suppa, A., et al. (2022). Voice in Parkinson's disease: A machine learning study.",
    "Er, M. B., Işık, E., & Işık, I. (2021). Parkinson's detection based on combined CNN and LSTM using enhanced speech signals with variational mode decomposition. IEEE Access.",
    "Tougui, I., Jilbab, A., & El Mhamdi, J. (2022). Machine learning smart system for Parkinson disease classification using the voice as a biomarker. Diagnostics.",
    "Hossain, M. Z., & Amenta, F. (2024). Machine learning-based classification of Parkinson's disease patients using speech biomarkers.",
    "Hireš, M., Druzhinina, P., Krajcovicova, D., Mekyska, J., Rektorova, I., & Smekal, Z. (2023). On the inter-dataset generalization of machine learning approaches to Parkinson's disease detection from voice. International Journal of Medical Informatics.",
    "Hoq, M., Uddin, M. N., & Park, S.-B. (2021). Vocal feature extraction-based artificial intelligent model for Parkinson's disease detection. Diagnostics, 11(6), 1076.",
    "Little, M. A., McSharry, P. E., Roberts, S. J., Costello, D. A. E., & Moroz, I. M. (2007). Exploiting nonlinear recurrence and fractal scaling properties for voice disorder detection. BioMedical Engineering OnLine, 6, 23.",
    "Sakar, C. O., Serbes, G., Gunduz, A., Tunc, H. C., Nizam, H., Sakar, B. E., Tutuncu, M., Aydin, T., Isenkul, M. E., & Apaydin, H. (2019). A comparative analysis of speech signal processing algorithms for Parkinson's disease classification and the use of the tunable Q-factor wavelet transform. Applied Soft Computing, 74, 255–263.",
    "Tsanas, A., Little, M. A., McSharry, P. E., & Ramig, L. O. (2012). Nonlinear speech analysis algorithms mapped to a standard metric achieve clinically useful quantification of average Parkinson's disease symptom severity. Journal of the Royal Society Interface, 8(59), 842–855.",
    "Akiba, T., Sano, S., Yanase, T., Ohta, T., & Koyama, M. (2019). Optuna: A next-generation hyperparameter optimization framework. Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining, 2623–2631.",
    "Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017). LightGBM: A highly efficient gradient boosting decision tree. Advances in Neural Information Processing Systems, 30.",
    "Prokhorenkova, L., Gusev, G., Vorobev, A., Dorogush, A. V., & Gulin, A. (2018). CatBoost: Unbiased boosting with categorical features. Advances in Neural Information Processing Systems, 31.",
    "Arik, S. O., & Pfister, T. (2021). TabNet: Attentive interpretable tabular learning. Proceedings of the AAAI Conference on Artificial Intelligence, 35(8), 6679–6687.",
    "Gorishniy, Y., Rubachev, I., Khrulkov, V., & Babenko, A. (2021). Revisiting deep learning models for tabular data. Advances in Neural Information Processing Systems, 34.",
    "Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. Advances in Neural Information Processing Systems, 30.",
]
for i, ref in enumerate(refs, start=1):
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.left_indent = Inches(0.3)
    p.paragraph_format.first_line_indent = Inches(-0.3)
    r = p.add_run(f"{i}. {ref}")
    _set_run(r, size=Pt(11))

print("content_part10 (Chapter 12 + References) loaded OK")
