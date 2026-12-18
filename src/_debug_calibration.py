"""Isolate which base learner's predict_proba breaks CalibratedClassifierCV."""
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler

from src.preprocessing import load_raw_Xyg
from src.feature_selection import get_ranking
from src.tuning import PARAM_GRIDS, BASE_ESTIMATORS
from src.torch_ann import BaggedTorchANNClassifier

K = 150
RANDOM_STATE = 42
BAGGED_ANN_PARAMS = dict(hidden_sizes=(128, 64, 32), dropout=0.5, lr=0.0005, n_estimators=5)


def tune(name, X, y, groups):
    estimator = BASE_ESTIMATORS[name](RANDOM_STATE)
    grid = PARAM_GRIDS[name]
    cv = list(GroupKFold(n_splits=3).split(X, y, groups))
    search = RandomizedSearchCV(estimator, param_distributions=grid, n_iter=10, cv=cv,
                                 scoring="f1", random_state=RANDOM_STATE, n_jobs=1)
    search.fit(X, y)
    return search.best_estimator_


X, y, groups = load_raw_Xyg()
splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
train_idx, test_idx = next(splitter.split(X, y, groups))
X_tr_raw = X.iloc[train_idx]
y_tr = y.iloc[train_idx]
groups_tr = groups.iloc[train_idx]

scaler = StandardScaler()
X_tr = pd.DataFrame(scaler.fit_transform(X_tr_raw), columns=X.columns, index=X_tr_raw.index)
ranking = get_ranking("mrmr", X_tr, y_tr, k=K)
feats = ranking[:K]
Xtr = X_tr[feats].values

knn = tune("KNN", Xtr, y_tr.values, groups_tr.values)
dt = tune("DecisionTree", Xtr, y_tr.values, groups_tr.values)
lr = tune("LogisticRegression", Xtr, y_tr.values, groups_tr.values)
svm = tune("SVM", Xtr, y_tr.values, groups_tr.values)
gb = tune("GradientBoosting", Xtr, y_tr.values, groups_tr.values)
bagged_ann = BaggedTorchANNClassifier(random_state=RANDOM_STATE, **BAGGED_ANN_PARAMS)
bagged_ann.fit(Xtr, y_tr.values)

inner_cv = list(GroupKFold(n_splits=3).split(Xtr, y_tr.values, groups_tr.values))
for name, est in [("KNN", knn), ("DecisionTree", dt), ("LogisticRegression", lr),
                   ("SVM", svm), ("GradientBoosting", gb), ("BaggedANN", bagged_ann)]:
    try:
        cal = CalibratedClassifierCV(est, method="sigmoid", cv=inner_cv)
        cal.fit(Xtr, y_tr.values)
        print(f"{name}: OK, classes_={cal.classes_}")
    except Exception as e:
        print(f"{name}: FAILED - {type(e).__name__}: {e}")

for tr_idx, te_idx in inner_cv:
    print("fold class counts (train):", pd.Series(y_tr.values[tr_idx]).value_counts().to_dict(),
          "(test):", pd.Series(y_tr.values[te_idx]).value_counts().to_dict())
