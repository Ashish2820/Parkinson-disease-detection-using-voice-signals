"""Quick check (single subject-grouped 80/20 split): three untried,
individually-targeted improvements for the weakest standalone models
(KNN 80.8%, SVM 84.0%, Decision Tree 78.3% -- current best honest numbers).

1. KNN: bagged at its OWN best k=30 (the existing bagged-KNN check,
   src/check_bagged_knn.py, only tested bagging at k=150, not KNN's actual
   best feature count -- an apples-to-oranges gap worth closing).
2. SVM: linear and polynomial kernels, tested on Sakar directly (previously
   only tested on the Oxford dataset, for the base-paper comparison).
3. Decision Tree: Random Forest as a standalone replacement (not as a
   stacking member, which was already tested and rejected -- this asks a
   different question: is RF just a better single model than DT here).
"""
import time
import pandas as pd
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler

from src.preprocessing import load_raw_Xyg
from src.feature_selection import get_ranking
from src.tuning import PARAM_GRIDS, BASE_ESTIMATORS
from src.evaluate import evaluate_predictions

RANDOM_STATE = 42
KNN_K = 30       # KNN's own established best k
DT_K = 150       # Decision Tree's own established best k
SVM_K = 300      # SVM's own established best k (with chi2 selector)

RF_GRID = {
    "n_estimators": [200, 400, 600],
    "max_depth": [None, 5, 10, 20],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
    "max_features": ["sqrt", "log2", 0.3],
    "class_weight": [None, "balanced"],
}
SVM_LINPOLY_GRID = {
    "kernel": ["linear", "poly"],
    "C": [0.1, 1, 10, 100],
    "degree": [2, 3],
    "gamma": ["scale", "auto"],
    "class_weight": [None, "balanced"],
}


def tune(estimator, grid, X, y, groups, n_iter=12):
    cv = list(GroupKFold(n_splits=3).split(X, y, groups))
    search = RandomizedSearchCV(estimator, param_distributions=grid, n_iter=n_iter, cv=cv,
                                 scoring="f1", random_state=RANDOM_STATE, n_jobs=1)
    search.fit(X, y)
    return search.best_estimator_, search.best_params_


def run():
    X, y, groups = load_raw_Xyg()
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
    train_idx, test_idx = next(splitter.split(X, y, groups))
    X_tr_raw, X_te_raw = X.iloc[train_idx], X.iloc[test_idx]
    y_tr, y_te = y.iloc[train_idx], y.iloc[test_idx]
    groups_tr = groups.iloc[train_idx]

    scaler = StandardScaler()
    X_tr = pd.DataFrame(scaler.fit_transform(X_tr_raw), columns=X.columns, index=X_tr_raw.index)
    X_te = pd.DataFrame(scaler.transform(X_te_raw), columns=X.columns, index=X_te_raw.index)

    rows = []

    # --- 1. KNN: bagged at its own best k=30 ---
    t0 = time.time()
    ranking = get_ranking("mrmr", X_tr, y_tr, k=KNN_K)
    Xtr_k, Xte_k = X_tr[ranking].values, X_te[ranking].values
    knn_single, knn_params = tune(BASE_ESTIMATORS["KNN"](RANDOM_STATE), PARAM_GRIDS["KNN"],
                                   Xtr_k, y_tr.values, groups_tr.values)
    pred = knn_single.predict(Xte_k)
    m = evaluate_predictions(y_te, pred)
    rows.append({"model": "KNN", "variant": f"single_k{KNN_K}", **m})
    print(f"KNN single (k={KNN_K}, params={knn_params}): acc={m['accuracy']:.3f} f1={m['f1']:.3f} ({time.time()-t0:.1f}s)")

    bagged_knn = BaggingClassifier(estimator=KNeighborsClassifier(**knn_params), n_estimators=10,
                                    random_state=RANDOM_STATE)
    bagged_knn.fit(Xtr_k, y_tr.values)
    pred = bagged_knn.predict(Xte_k)
    m = evaluate_predictions(y_te, pred)
    rows.append({"model": "KNN", "variant": f"bagged10_k{KNN_K}", **m})
    print(f"KNN bagged10 (k={KNN_K}): acc={m['accuracy']:.3f} f1={m['f1']:.3f} ({time.time()-t0:.1f}s total)")

    # --- 2. SVM: linear/poly kernels on Sakar, at its own best k=300 (chi2) ---
    t0 = time.time()
    ranking = get_ranking("chi2", X_tr, y_tr, k=SVM_K)
    Xtr_k, Xte_k = X_tr[ranking].values, X_te[ranking].values
    svm_rbf, svm_rbf_params = tune(BASE_ESTIMATORS["SVM"](RANDOM_STATE), PARAM_GRIDS["SVM"],
                                    Xtr_k, y_tr.values, groups_tr.values)
    pred = svm_rbf.predict(Xte_k)
    m = evaluate_predictions(y_te, pred)
    rows.append({"model": "SVM", "variant": f"rbf_k{SVM_K}_chi2", **m})
    print(f"SVM RBF (k={SVM_K}, chi2, params={svm_rbf_params}): acc={m['accuracy']:.3f} f1={m['f1']:.3f} ({time.time()-t0:.1f}s)")

    svm_linpoly, svm_linpoly_params = tune(SVC(probability=True, random_state=RANDOM_STATE), SVM_LINPOLY_GRID,
                                            Xtr_k, y_tr.values, groups_tr.values)
    pred = svm_linpoly.predict(Xte_k)
    m = evaluate_predictions(y_te, pred)
    rows.append({"model": "SVM", "variant": f"linpoly_k{SVM_K}_chi2", **m})
    print(f"SVM linear/poly (k={SVM_K}, chi2, params={svm_linpoly_params}): acc={m['accuracy']:.3f} f1={m['f1']:.3f} ({time.time()-t0:.1f}s total)")

    # --- 3. Decision Tree vs Random Forest (standalone), at DT's own best k=150 ---
    t0 = time.time()
    ranking = get_ranking("mrmr", X_tr, y_tr, k=DT_K)
    Xtr_k, Xte_k = X_tr[ranking].values, X_te[ranking].values
    dt_single, dt_params = tune(BASE_ESTIMATORS["DecisionTree"](RANDOM_STATE), PARAM_GRIDS["DecisionTree"],
                                 Xtr_k, y_tr.values, groups_tr.values)
    pred = dt_single.predict(Xte_k)
    m = evaluate_predictions(y_te, pred)
    rows.append({"model": "DecisionTree", "variant": f"single_k{DT_K}", **m})
    print(f"DecisionTree single (k={DT_K}, params={dt_params}): acc={m['accuracy']:.3f} f1={m['f1']:.3f} ({time.time()-t0:.1f}s)")

    rf, rf_params = tune(RandomForestClassifier(random_state=RANDOM_STATE), RF_GRID,
                          Xtr_k, y_tr.values, groups_tr.values)
    pred = rf.predict(Xte_k)
    m = evaluate_predictions(y_te, pred)
    rows.append({"model": "DecisionTree", "variant": f"RandomForest_k{DT_K}", **m})
    print(f"RandomForest (k={DT_K}, params={rf_params}): acc={m['accuracy']:.3f} f1={m['f1']:.3f} ({time.time()-t0:.1f}s total)")

    df = pd.DataFrame(rows)
    df.to_csv("results/check_individual_models.csv", index=False)
    print("\n=== Quick single-split comparison (needs full nested-CV verification if promising) ===")
    print(df[["model", "variant", "accuracy", "f1"]].to_string(index=False))
    return df


if __name__ == "__main__":
    run()
