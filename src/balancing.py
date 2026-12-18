"""SMOTE-based class balancing. Must only ever be fit on the training split."""
from imblearn.over_sampling import SMOTE


def balance_with_smote(X_train, y_train, random_state: int = 42):
    smote = SMOTE(random_state=random_state)
    X_bal, y_bal = smote.fit_resample(X_train, y_train)
    return X_bal, y_bal
