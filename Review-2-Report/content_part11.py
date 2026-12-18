# -*- coding: utf-8 -*-
"""Appendix A (no page numbers) and final save."""

sec3 = new_section(doc)
set_margins(sec3)
# No footer added to this section -> no page numbers, per template rule.
sec3.footer.is_linked_to_previous = False
for p in sec3.footer.paragraphs:
    p.text = ""

heading_center("APPENDIX A")
add_body(doc,
    "This appendix contains representative sample code and additional screenshots from the "
    "NEUROVOICE implementation. Full source files are organized under src/ (core pipeline), "
    "webapp/ (deployed application), and experiments/ (isolated, read-only extended-campaign "
    "experiments) in the project repository; only illustrative excerpts are reproduced here, per "
    "the template's own guidance not to reproduce entire source files."
)

add_subheading(doc, "A.1 Leakage-Safe Subject-Grouped Splitting (src/preprocessing.py)")
code_a1 = """def split_features_target_groups(df, dataset="sakar"):
    cfg = DATASET_REGISTRY[dataset]
    raw_group = df[cfg["group_col"]]
    groups = (cfg["group_transform"](raw_group)
              if cfg["group_transform"] else raw_group)
    drop_cols = {cfg["target_col"], cfg["group_col"]} \\
        | set(cfg.get("extra_drop_cols", []))
    X = df.drop(columns=[c for c in drop_cols if c in df.columns])
    y = df[cfg["target_col"]].astype(int)
    return X, y, groups"""
add_code(doc, code_a1)

add_subheading(doc, "A.2 Bagged PyTorch ANN Base Learner (src/torch_ann.py)")
code_a2 = """class BaggedTorchANNClassifier(BaseEstimator, ClassifierMixin):
    def __init__(self, n_estimators=5, hidden_sizes=(128, 64, 32),
                 dropout=0.3, lr=1e-3, weight_decay=1e-4,
                 max_epochs=300, patience=20, batch_size=32,
                 random_state=42, verbose=False):
        self.n_estimators = n_estimators
        self.hidden_sizes = hidden_sizes
        # ... (remaining params stored unmodified, as named attributes,
        #      so sklearn's clone()/get_params() work correctly)

    def fit(self, X, y):
        rng = np.random.RandomState(self.random_state)
        n = len(X)
        self.estimators_ = []
        for i in range(self.n_estimators):
            boot_idx = rng.randint(0, n, size=n)   # bootstrap resample
            net = TorchANNClassifier(
                hidden_sizes=self.hidden_sizes, dropout=self.dropout,
                random_state=self.random_state + i)
            net.fit(X[boot_idx], y[boot_idx])
            self.estimators_.append(net)
        return self

    def predict_proba(self, X):
        return np.mean([e.predict_proba(X) for e in self.estimators_], axis=0)"""
add_code(doc, code_a2)

add_subheading(doc, "A.3 Stacked Autoencoder Feature Extractor (experiments/accuracy_improvement/sae.py)")
code_a3 = """class StackedAutoencoderExtractor(BaseEstimator, TransformerMixin):
    \"\"\"fit() trains the autoencoder on X only (unsupervised, no y);
    transform() returns the latent (bottleneck) activations.\"\"\"

    def fit(self, X, y=None):
        X_tr, X_val = train_test_split(X, test_size=0.15,
                                        random_state=self.random_state)
        self.model_ = _SAEModule(X.shape[1], list(self.encoder_sizes),
                                  self.activation)
        optimizer = torch.optim.Adam(self.model_.parameters(), lr=self.lr)
        criterion = nn.MSELoss()
        for epoch in range(self.max_epochs):
            self.model_.train()
            for xb in batches(X_tr, self.batch_size):
                recon, latent = self.model_(xb)
                loss = criterion(recon, xb) \\
                    + self.l1_coeff * latent.abs().mean()
                loss.backward(); optimizer.step(); optimizer.zero_grad()
            # early stopping on held-out validation slice ...
        return self

    def transform(self, X):
        self.model_.eval()
        with torch.no_grad():
            _, latent = self.model_(torch.tensor(X, dtype=torch.float32))
        return latent.numpy()"""
add_code(doc, code_a3)

add_subheading(doc, "A.4 Experiment-Isolation Verification (production-artifact hash check)")
code_a4 = """# Run before AND after every extended-campaign experiment.
before = {p: sha256(open(p, "rb").read()).hexdigest()
          for p in PRODUCTION_FILES}
run_experiment()
after = {p: sha256(open(p, "rb").read()).hexdigest()
         for p in PRODUCTION_FILES}
changed = [p for p in before if before[p] != after[p]]
assert not changed, f"Production file(s) modified: {changed}"
# Result across every experiment in this report: zero changes detected."""
add_code(doc, code_a4)

add_subheading(doc, "A.5 Sample README.txt — Running the Extended-Campaign Experiments")
readme_text = """# NEUROVOICE Extended Campaign -- Reproduction Notes

All experiments live under experiments/ and src/check_*.py, and are
isolated: they read the dataset and src/preprocessing.py helpers
read-only, and write only to their own result files.

  python src/check_retune_all5_quick.py
  python src/check_subject_level_aggregation.py
  python src/nested_cv_subject_aggregation_verify.py
  python experiments/feature_engineering/phase_a_quick_check.py
  python experiments/accuracy_improvement/run_nested_cv.py --smoke
  python experiments/accuracy_improvement/run_nested_cv.py
  python experiments/paper_models_pca_svm_sae_svm/run_experiment.py

None of these scripts import src.train_final_model or write to
results/*.pkl or results/final_config.json."""
add_code(doc, readme_text)

print("content_part11 (Appendix A) loaded OK")
