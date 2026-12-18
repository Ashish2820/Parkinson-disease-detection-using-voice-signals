# -*- coding: utf-8 -*-
"""Stacked autoencoder (SAE) feature extractor, built to mirror the
architecture described in Hoq, Uddin & Park (2021): five dense encoding
layers, tanh activation, L1 (sparsity) regularization, 180-dim latent layer,
Adam optimizer, MSE reconstruction loss, batch size 32.

This is a REAL autoencoder: it is trained to reconstruct its input (encoder
-> decoder -> MSE loss against the original features) on the training
partition only, and the 180-dim bottleneck activations are what get used as
features for the downstream SVM -- not a relabeled ordinary SVM.

Per-layer neuron counts, epoch budget, learning rate, and the L1 coefficient
are not reported in the paper (see config.py for the documented assumptions
made here). Early stopping is carried out on a validation slice carved out
of the training partition only, consistent with src/torch_ann.py elsewhere
in this project.
"""
import numpy as np
import torch
import torch.nn as nn
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import train_test_split


class _SAEModule(nn.Module):
    def __init__(self, n_features: int, encoder_sizes, activation: str = "tanh"):
        super().__init__()
        act_cls = {"tanh": nn.Tanh, "relu": nn.ReLU}[activation]

        encoder_layers = []
        prev = n_features
        for size in encoder_sizes:
            encoder_layers += [nn.Linear(prev, size), act_cls()]
            prev = size
        self.encoder = nn.Sequential(*encoder_layers)

        decoder_layers = []
        # Symmetric decoder: mirror the encoder's widths back out to n_features.
        reversed_sizes = list(reversed(encoder_sizes[:-1])) + [n_features]
        prev = encoder_sizes[-1]
        for i, size in enumerate(reversed_sizes):
            decoder_layers.append(nn.Linear(prev, size))
            if i < len(reversed_sizes) - 1:
                decoder_layers.append(act_cls())
            prev = size
        self.decoder = nn.Sequential(*decoder_layers)

    def forward(self, x):
        latent = self.encoder(x)
        recon = self.decoder(latent)
        return recon, latent


class StackedAutoencoderExtractor(BaseEstimator, TransformerMixin):
    """sklearn-style transformer: fit() trains the autoencoder on X only
    (unsupervised, no y used anywhere), transform() returns the latent
    (bottleneck) activations."""

    def __init__(self, encoder_sizes=(512, 384, 300, 230, 180), activation="tanh",
                 l1_coeff=1e-5, lr=1e-3, weight_decay=0.0, max_epochs=300,
                 patience=20, batch_size=32, random_state=42, verbose=False):
        self.encoder_sizes = encoder_sizes
        self.activation = activation
        self.l1_coeff = l1_coeff
        self.lr = lr
        self.weight_decay = weight_decay
        self.max_epochs = max_epochs
        self.patience = patience
        self.batch_size = batch_size
        self.random_state = random_state
        self.verbose = verbose

    def fit(self, X, y=None):
        torch.manual_seed(self.random_state)
        X = np.asarray(X, dtype=np.float32)

        X_tr, X_val = train_test_split(X, test_size=0.15, random_state=self.random_state)

        self.model_ = _SAEModule(X.shape[1], list(self.encoder_sizes), self.activation)
        optimizer = torch.optim.Adam(self.model_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        recon_criterion = nn.MSELoss()

        X_tr_t = torch.tensor(X_tr)
        X_val_t = torch.tensor(X_val)

        best_val_loss = float("inf")
        best_state = None
        epochs_no_improve = 0
        n = len(X_tr_t)

        for epoch in range(self.max_epochs):
            self.model_.train()
            perm = torch.randperm(n)
            for start in range(0, n, self.batch_size):
                idx = perm[start:start + self.batch_size]
                if len(idx) < 2:
                    continue
                xb = X_tr_t[idx]
                optimizer.zero_grad()
                recon, latent = self.model_(xb)
                loss = recon_criterion(recon, xb) + self.l1_coeff * latent.abs().mean()
                loss.backward()
                optimizer.step()

            self.model_.eval()
            with torch.no_grad():
                val_recon, val_latent = self.model_(X_val_t)
                val_loss = (recon_criterion(val_recon, X_val_t)
                            + self.l1_coeff * val_latent.abs().mean()).item()

            if val_loss < best_val_loss - 1e-5:
                best_val_loss = val_loss
                best_state = {k: v.clone() for k, v in self.model_.state_dict().items()}
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1

            if self.verbose and epoch % 20 == 0:
                print(f"    SAE epoch {epoch}: val_recon_loss={val_loss:.5f}")

            if epochs_no_improve >= self.patience:
                break

        if best_state is not None:
            self.model_.load_state_dict(best_state)
        self.n_epochs_trained_ = epoch + 1
        self.best_val_loss_ = best_val_loss
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=np.float32)
        self.model_.eval()
        with torch.no_grad():
            _, latent = self.model_(torch.tensor(X))
        return latent.numpy()
