"""SHAP and LIME wrappers shared by the offline pipeline and the API."""
from __future__ import annotations

import numpy as np
import shap
from lime.lime_tabular import LimeTabularExplainer

from .config import FEATURES, LIME_NUM_SAMPLES, TOP_K


# ---------- SHAP ----------
class ShapExplainer:
    """Exact, deterministic TreeSHAP (path-dependent) for a tree ensemble."""

    def __init__(self, model):
        self.model = model
        self.explainer = shap.TreeExplainer(model)
        self.base_value = float(np.ravel(self.explainer.expected_value)[0])

    def explain(self, X) -> np.ndarray:
        """SHAP values, shape (n, n_features)."""
        return np.asarray(self.explainer.shap_values(np.asarray(X, dtype=float)))

    def explanation(self, X):
        """shap.Explanation object, for SHAP's own plots."""
        return self.explainer(np.asarray(X, dtype=float))


# ---------- LIME ----------
class LimeExplainer:
    """LIME tabular in regression mode, with the training data as background."""

    def __init__(self, model, training_data: np.ndarray, discretize: bool = True):
        self.model = model
        self.training_data = np.asarray(training_data, dtype=float)
        self.discretize = discretize
        self._lime = LimeTabularExplainer(
            self.training_data,
            feature_names=FEATURES,
            mode="regression",
            discretize_continuous=self.discretize,
            random_state=0,
        )

    def _explainer(self, seed: int) -> LimeTabularExplainer:
        """Reset every random generator LIME uses, so (input, seed) always gives the same answer,
        whatever was explained before."""
        rs = np.random.RandomState(seed)
        self._lime.random_state = rs
        self._lime.base.random_state = rs
        if self._lime.discretizer is not None:
            self._lime.discretizer.random_state = rs
        return self._lime

    def explain_one(self, x, seed: int = 0, num_samples: int = LIME_NUM_SAMPLES):
        """Returns (weights aligned to FEATURES, details dict)."""
        exp = self._explainer(seed).explain_instance(
            np.asarray(x, dtype=float),
            self._predict,
            num_features=len(FEATURES),
            num_samples=num_samples,
        )
        # Regression mode: LIME keeps the real weights under label 1 (what as_list() shows);
        # label 0 holds the same weights negated.
        local = exp.local_exp[1]
        weights = np.zeros(len(FEATURES))
        for idx, w in local:
            weights[idx] = w
        conditions = {FEATURES[i]: cond for (cond, _), (i, _) in zip(exp.as_list(), local)}
        details = {
            "intercept": _scalar(exp.intercept),
            "local_prediction": _scalar(exp.local_pred),
            "score": float(exp.score),
            "conditions": conditions,
        }
        return weights, details

    def _predict(self, X):
        """LIME passes plain arrays; give the model its column names back (no sklearn warning)."""
        if hasattr(self.model, "feature_names_in_"):
            import pandas as pd
            X = pd.DataFrame(X, columns=self.model.feature_names_in_)
        return self.model.predict(X)

    def explain_many(self, X, seed: int = 0, num_samples: int = LIME_NUM_SAMPLES) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        return np.vstack([self.explain_one(x, seed, num_samples)[0] for x in X])


# ---------- helpers ----------
def _scalar(v) -> float:
    """LIME stores some values per label (dict) or as 1-element arrays."""
    if isinstance(v, dict):
        v = next(iter(v.values()))
    return float(np.ravel(v)[0])


def top_k(weights, k: int = TOP_K) -> list[int]:
    """Indices of the k features with the largest |weight|, largest first."""
    w = np.abs(np.asarray(weights))
    return [int(i) for i in np.argsort(-w, kind="stable")[:k]]
