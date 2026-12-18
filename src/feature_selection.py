"""Feature selection methods: Chi-squared, ANOVA F-test, and mRMR.

All rankers return a list of feature names ordered from most to least relevant,
so the incremental-selection loop can take the top-k prefix of any ranking.
"""
import pandas as pd
from sklearn.feature_selection import chi2, f_classif
from sklearn.preprocessing import MinMaxScaler


def rank_chi2(X: pd.DataFrame, y: pd.Series) -> list:
    """Chi-squared requires non-negative features, so we min-max scale a copy
    of X just for the ranking (the model itself trains on the standardized X)."""
    X_nonneg = pd.DataFrame(MinMaxScaler().fit_transform(X), columns=X.columns, index=X.index)
    scores, _ = chi2(X_nonneg, y)
    ranked = pd.Series(scores, index=X.columns).sort_values(ascending=False)
    return ranked.index.tolist()


def rank_anova(X: pd.DataFrame, y: pd.Series) -> list:
    scores, _ = f_classif(X, y)
    ranked = pd.Series(scores, index=X.columns).fillna(0).sort_values(ascending=False)
    return ranked.index.tolist()


def rank_mrmr(X: pd.DataFrame, y: pd.Series, k: int = None) -> list:
    """Minimum Redundancy Maximum Relevance via the `mrmr-selection` package."""
    from mrmr import mrmr_classif
    k = k or X.shape[1]
    selected = mrmr_classif(X=X, y=y, K=k, show_progress=False)
    return selected


RANKERS = {
    "chi2": rank_chi2,
    "anova": rank_anova,
    "mrmr": rank_mrmr,
}


def get_ranking(method: str, X: pd.DataFrame, y: pd.Series, k: int = None) -> list:
    if method not in RANKERS:
        raise ValueError(f"Unknown method '{method}'. Choose from {list(RANKERS)}")
    if method == "mrmr":
        return rank_mrmr(X, y, k=k)
    return RANKERS[method](X, y)


if __name__ == "__main__":
    from src.preprocessing import load_and_prepare

    X_train, X_test, y_train, y_test, scaler = load_and_prepare()
    for method in ["chi2", "anova"]:
        ranking = get_ranking(method, X_train, y_train)
        print(f"{method}: top 10 -> {ranking[:10]}")
