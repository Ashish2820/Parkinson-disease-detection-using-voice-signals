"""Classifier definitions for NEUROVOICE."""
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC


def get_classifiers(random_state: int = 42) -> dict:
    return {
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "DecisionTree": DecisionTreeClassifier(random_state=random_state),
        "ANN": MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=1000, random_state=random_state),
        "LogisticRegression": LogisticRegression(max_iter=2000, random_state=random_state),
        "SVM": SVC(kernel="rbf", probability=True, random_state=random_state),
    }
