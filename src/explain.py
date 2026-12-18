"""SHAP-based explainability for the best NEUROVOICE model."""
import shap
import numpy as np


def make_explainer(model, X_background):
    """Pick a SHAP explainer appropriate for the model type."""
    model_type = type(model).__name__
    if model_type in ("DecisionTreeClassifier", "RandomForestClassifier",
                       "HistGradientBoostingClassifier", "GradientBoostingClassifier"):
        return shap.TreeExplainer(model)
    if model_type in ("LogisticRegression", "SVC"):
        # KernelExplainer works for any model but is slow; cap background size.
        bg = shap.sample(X_background, min(50, len(X_background)))
        predict_fn = model.predict_proba if hasattr(model, "predict_proba") else model.decision_function
        return shap.KernelExplainer(predict_fn, bg)
    # KNN, MLP, and anything else: KernelExplainer fallback.
    bg = shap.sample(X_background, min(50, len(X_background)))
    return shap.KernelExplainer(model.predict_proba, bg)


def shap_values_for(explainer, X, nsamples=None):
    """nsamples caps KernelExplainer's per-row permutation budget. TreeExplainer
    doesn't take this argument at all (it computes exact values directly from
    the tree structure, so there's no sampling budget to cap) — passing it
    raises a TypeError, so it's only forwarded when the explainer actually
    supports it."""
    supports_nsamples = isinstance(explainer, shap.KernelExplainer)
    kwargs = {"nsamples": nsamples} if (nsamples is not None and supports_nsamples) else {}
    values = explainer.shap_values(X, **kwargs)
    # Normalize to a single 2D array corresponding to the positive ("PD") class.
    if isinstance(values, list):
        return values[1] if len(values) > 1 else values[0]
    if isinstance(values, np.ndarray) and values.ndim == 3:
        return values[:, :, 1]
    return values
