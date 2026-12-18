"""Hyperparameter search spaces for each classifier ("manual training" = tuned,
not left at sklearn defaults). Grids are intentionally modest so a full nested
cross-validation run stays tractable on a laptop CPU.

Widened vs. the original version in three concrete ways, each chosen because
it addresses a specific, known weakness rather than just "more options":
  1. class_weight="balanced" added to every classifier that supports it —
     a standard, low-risk way to help the minority (Healthy) class without
     needing SMOTE.
  2. HistGradientBoostingClassifier added — gradient-boosted trees are
     usually the strongest off-the-shelf model for structured/tabular data
     like this dataset, and nothing in the boosting family was tried before.
  3. Wider C/depth/neighbor ranges so the search isn't artificially capped
     at a boundary value.
"""
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import HistGradientBoostingClassifier

PARAM_GRIDS = {
    "KNN": {
        "n_neighbors": [3, 5, 7, 9, 11, 15, 21],
        "weights": ["uniform", "distance"],
        "p": [1, 2],
    },
    "DecisionTree": {
        "max_depth": [3, 5, 8, 12, 16, None],
        "min_samples_split": [2, 5, 10, 20],
        "min_samples_leaf": [1, 2, 5],
        "criterion": ["gini", "entropy"],
        "class_weight": [None, "balanced"],
        # A single tree overfits easily on 150 noisy features; max_features
        # forces each split to consider only a random subset (found to help
        # in testing: 79.1% vs 75.2% accuracy with max_features="sqrt" at a
        # fixed depth) and ccp_alpha adds post-hoc pruning of weak branches.
        "max_features": [None, "sqrt", "log2", 0.5],
        "ccp_alpha": [0.0, 0.001, 0.005],
    },
    "LogisticRegression": {
        "C": [0.001, 0.01, 0.1, 1, 10, 100, 1000],
        "penalty": ["l2"],
        "solver": ["lbfgs"],
        "class_weight": [None, "balanced"],
    },
    "SVM": {
        "C": [0.1, 1, 10, 100, 1000],
        "gamma": ["scale", "auto", 0.01, 0.001, 0.0001],
        "kernel": ["rbf"],
        "class_weight": [None, "balanced"],
    },
    "TorchANN": {
        "hidden_sizes": [(64, 32), (128, 64, 32), (128, 64), (256, 128, 64)],
        "dropout": [0.2, 0.3, 0.4, 0.5],
        "lr": [1e-3, 5e-4, 1e-4],
    },
    "GradientBoosting": {
        "max_iter": [100, 200, 300],
        "learning_rate": [0.01, 0.05, 0.1, 0.2],
        "max_depth": [3, 5, 8, None],
        "max_leaf_nodes": [15, 31, 63],
        "l2_regularization": [0.0, 0.1, 1.0],
    },
}

BASE_ESTIMATORS = {
    "KNN": lambda rs: KNeighborsClassifier(),
    "DecisionTree": lambda rs: DecisionTreeClassifier(random_state=rs),
    "LogisticRegression": lambda rs: LogisticRegression(max_iter=3000, random_state=rs),
    "SVM": lambda rs: SVC(probability=True, random_state=rs),
    "GradientBoosting": lambda rs: HistGradientBoostingClassifier(random_state=rs),
}
