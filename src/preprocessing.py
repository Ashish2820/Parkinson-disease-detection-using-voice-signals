"""Data loading and preprocessing for the NEUROVOICE pipeline.

Supports two datasets, both indexed by DATASET_REGISTRY below:

  "sakar" (default) — Sakar et al. (2018), 756 recordings / 252 subjects,
     754 acoustic features. The project's main research dataset.

  "oxford" — Little et al. (2008), the small classic UCI Parkinson's set
     (195 recordings / 32 subjects, 22 features). Included specifically to
     let this project's rigorous, subject-grouped nested-CV methodology be
     compared fairly against a base paper (Khan et al., 2025, IEEE Access)
     that reports 98.86% accuracy on this exact dataset using a single
     70/30 split with no subject grouping mentioned. Same dataset, honest
     methodology, see how the number changes.

Both datasets have multiple near-identical recordings per subject (3 for
Sakar, 6-7 for Oxford), all sharing one label. A plain random split would
put different recordings of the *same* subject into both train and test,
leaking subject identity and inflating accuracy. Every split in this project
is therefore subject-grouped (GroupShuffleSplit / GroupKFold) regardless of
which dataset is in use.
"""
import re

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

DATASET_REGISTRY = {
    "sakar": {
        "path": "data/pd_speech_features.csv",
        "target_col": "class",
        "group_col": "id",
        "group_transform": None,  # "id" is already a per-subject column
    },
    "oxford": {
        "path": "data/parkinsons_oxford.data",
        "target_col": "status",
        "group_col": "name",  # e.g. "phon_R01_S01_1" -> subject "S01"
        "group_transform": lambda s: s.str.extract(r"phon_R\d+_(S\d+)")[0],
    },
    "combined": {
        # Sakar + Oxford on their 16 common, mappable features (built by
        # src/build_combined_dataset.py). "group" is already a globally-unique
        # per-subject string (e.g. "sakar_12", "oxford_S01") — no transform needed.
        "path": "data/combined_sakar_oxford.csv",
        "target_col": "target",
        "group_col": "group",
        "group_transform": None,
        # "source" (sakar/oxford) must NEVER reach the model as a feature —
        # it would be a direct shortcut correlated with (but not equal to)
        # genuine PD signal, given the two datasets' different recording
        # protocols. Kept in the CSV only for auditing/debugging.
        "extra_drop_cols": ["source"],
    },
}

# Backward-compatible module-level defaults (existing scripts import these directly).
DATA_PATH = DATASET_REGISTRY["sakar"]["path"]
TARGET_COL = DATASET_REGISTRY["sakar"]["target_col"]
GROUP_COL = DATASET_REGISTRY["sakar"]["group_col"]


def load_dataset(path: str = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop_duplicates()
    df = df.dropna(axis=0, how="any")
    return df


def split_features_target_groups(df: pd.DataFrame, dataset: str = "sakar"):
    cfg = DATASET_REGISTRY[dataset]
    raw_group = df[cfg["group_col"]]
    groups = cfg["group_transform"](raw_group) if cfg["group_transform"] else raw_group
    drop_cols = {cfg["target_col"], cfg["group_col"]} | set(cfg.get("extra_drop_cols", []))
    X = df.drop(columns=[c for c in drop_cols if c in df.columns])
    y = df[cfg["target_col"]].astype(int)
    return X, y, groups


def group_train_test_split_scaled(X: pd.DataFrame, y: pd.Series, groups: pd.Series,
                                   test_size: float = 0.2, random_state: int = 42):
    """Subject-wise split + standardization fit only on the training set."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_idx, test_idx = next(splitter.split(X, y, groups))

    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X.columns, index=X_train.index)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X.columns, index=X_test.index)
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler


def load_and_prepare(path: str = None, test_size: float = 0.2, random_state: int = 42,
                      dataset: str = "sakar"):
    path = path or DATASET_REGISTRY[dataset]["path"]
    df = load_dataset(path)
    df = clean_dataset(df)
    X, y, groups = split_features_target_groups(df, dataset=dataset)
    return group_train_test_split_scaled(X, y, groups, test_size=test_size, random_state=random_state)


def load_raw_Xyg(path: str = None, dataset: str = "sakar"):
    """Return unscaled features, target, and subject groups with no split applied.
    Used by the nested-CV harness, which must fit scaling/selection inside each
    outer fold rather than once globally."""
    path = path or DATASET_REGISTRY[dataset]["path"]
    df = clean_dataset(load_dataset(path))
    return split_features_target_groups(df, dataset=dataset)


if __name__ == "__main__":
    for name in DATASET_REGISTRY:
        X_train, X_test, y_train, y_test, scaler = load_and_prepare(dataset=name)
        print(f"[{name}] Train: {X_train.shape} Test: {X_test.shape}")
        print(f"[{name}] Train class balance:\n{y_train.value_counts(normalize=True)}\n")
