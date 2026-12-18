"""A hand-built, manually trained deep neural network for NEUROVOICE.

Unlike sklearn's MLPClassifier (a black-box default trainer), this model is
built and trained explicitly: custom architecture (Linear -> BatchNorm ->
ReLU -> Dropout, repeated), Adam optimizer, class-weighted BCE loss to handle
the PD/healthy imbalance without needing SMOTE, and early stopping on a held-out
validation split carved out of the training fold. It exposes an sklearn-style
fit / predict / predict_proba interface so it drops into the same evaluation
harness (nested CV, SHAP, Streamlit app) as every other classifier.
"""
import numpy as np
import torch
import torch.nn as nn
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import train_test_split


class _NeuroVoiceNet(nn.Module):
    def __init__(self, n_features: int, hidden_sizes=(128, 64, 32), dropout: float = 0.3):
        super().__init__()
        layers = []
        prev = n_features
        for h in hidden_sizes:
            layers += [
                nn.Linear(prev, h),
                nn.BatchNorm1d(h),
                nn.ReLU(),
                nn.Dropout(dropout),
            ]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)  # raw logits


class TorchANNClassifier(BaseEstimator, ClassifierMixin):
    """sklearn-compatible wrapper around _NeuroVoiceNet."""

    def __init__(self, hidden_sizes=(128, 64, 32), dropout=0.3, lr=1e-3,
                 weight_decay=1e-4, max_epochs=300, patience=20, batch_size=32,
                 random_state=42, verbose=False):
        self.hidden_sizes = hidden_sizes
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.max_epochs = max_epochs
        self.patience = patience
        self.batch_size = batch_size
        self.random_state = random_state
        self.verbose = verbose

    def fit(self, X, y):
        torch.manual_seed(self.random_state)
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)
        self.classes_ = np.unique(y)

        # Carve an internal validation split (from the training fold only) for early stopping.
        X_tr, X_val, y_tr, y_val = train_test_split(
            X, y, test_size=0.15, random_state=self.random_state, stratify=y
        )

        n_pos = max((y_tr == 1).sum(), 1)
        n_neg = max((y_tr == 0).sum(), 1)
        pos_weight = torch.tensor(n_neg / n_pos, dtype=torch.float32)

        self.model_ = _NeuroVoiceNet(X.shape[1], self.hidden_sizes, self.dropout)
        optimizer = torch.optim.Adam(self.model_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

        X_tr_t = torch.tensor(X_tr)
        y_tr_t = torch.tensor(y_tr)
        X_val_t = torch.tensor(X_val)
        y_val_t = torch.tensor(y_val)

        best_val_loss = float("inf")
        best_state = None
        epochs_no_improve = 0
        n = len(X_tr_t)

        for epoch in range(self.max_epochs):
            self.model_.train()
            perm = torch.randperm(n)
            for start in range(0, n, self.batch_size):
                idx = perm[start:start + self.batch_size]
                if len(idx) < 2:  # BatchNorm requires >1 sample per batch during training
                    continue
                xb, yb = X_tr_t[idx], y_tr_t[idx]
                optimizer.zero_grad()
                logits = self.model_(xb)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()

            self.model_.eval()
            with torch.no_grad():
                val_logits = self.model_(X_val_t)
                val_loss = criterion(val_logits, y_val_t).item()

            if val_loss < best_val_loss - 1e-4:
                best_val_loss = val_loss
                best_state = {k: v.clone() for k, v in self.model_.state_dict().items()}
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1

            if self.verbose and epoch % 20 == 0:
                print(f"epoch {epoch}: val_loss={val_loss:.4f}")

            if epochs_no_improve >= self.patience:
                break

        if best_state is not None:
            self.model_.load_state_dict(best_state)
        self.n_epochs_trained_ = epoch + 1
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float32)
        self.model_.eval()
        with torch.no_grad():
            logits = self.model_(torch.tensor(X))
            p1 = torch.sigmoid(logits).numpy()
        return np.column_stack([1 - p1, p1])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class BaggedTorchANNClassifier(BaseEstimator, ClassifierMixin):
    """Bagging ensemble of several TorchANNClassifier networks.

    Motivation: across nested CV, the single ANN showed the highest
    fold-to-fold variance of any model (std ~4.5% vs ~2.5-3% for the tuned
    classical models). Bagging — training several networks on bootstrap
    resamples with different random seeds and averaging their predicted
    probabilities — is the standard, well-justified technique for reducing
    exactly that kind of variance, at the cost of n_estimators x training time.
    """

    def __init__(self, n_estimators=5, hidden_sizes=(128, 64, 32), dropout=0.3,
                 lr=1e-3, weight_decay=1e-4, max_epochs=300, patience=20,
                 batch_size=32, random_state=42, verbose=False):
        self.n_estimators = n_estimators
        self.hidden_sizes = hidden_sizes
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.max_epochs = max_epochs
        self.patience = patience
        self.batch_size = batch_size
        self.random_state = random_state
        self.verbose = verbose

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)
        self.classes_ = np.unique(y)
        rng = np.random.RandomState(self.random_state)
        n = len(X)

        self.estimators_ = []
        for i in range(self.n_estimators):
            boot_idx = rng.randint(0, n, size=n)  # bootstrap resample
            net = TorchANNClassifier(
                hidden_sizes=self.hidden_sizes, dropout=self.dropout, lr=self.lr,
                weight_decay=self.weight_decay, max_epochs=self.max_epochs,
                patience=self.patience, batch_size=self.batch_size,
                random_state=self.random_state + i, verbose=False,
            )
            net.fit(X[boot_idx], y[boot_idx])
            self.estimators_.append(net)
            if self.verbose:
                print(f"  bagged ANN {i+1}/{self.n_estimators}: "
                      f"{net.n_epochs_trained_} epochs")
        return self

    def predict_proba(self, X):
        probs = np.mean([est.predict_proba(X) for est in self.estimators_], axis=0)
        return probs

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
