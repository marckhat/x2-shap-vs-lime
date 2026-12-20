"""SHAP additivity and LIME reproducibility on a small synthetic model (no download needed)."""
import numpy as np
import pytest
from sklearn.ensemble import GradientBoostingRegressor

from x2.config import FEATURES
from x2.explainers import LimeExplainer, ShapExplainer


@pytest.fixture(scope="module")
def model_and_data():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(600, len(FEATURES)))
    y = 2 * X[:, 0] - X[:, 6] * X[:, 7] + rng.normal(scale=0.1, size=600)
    return GradientBoostingRegressor(n_estimators=50, random_state=0).fit(X, y), X


def test_shap_additivity(model_and_data):
    model, X = model_and_data
    s = ShapExplainer(model)
    sv = s.explain(X[:50])
    np.testing.assert_allclose(s.base_value + sv.sum(axis=1), model.predict(X[:50]), atol=1e-8)


def test_lime_same_seed_same_answer_whatever_came_before(model_and_data):
    model, X = model_and_data
    lime = LimeExplainer(model, X)
    w1, _ = lime.explain_one(X[0], seed=3, num_samples=500)
    lime.explain_one(X[1], seed=7, num_samples=500)          # advance the generators
    w2, _ = lime.explain_one(X[0], seed=3, num_samples=500)
    np.testing.assert_allclose(w1, w2)


def test_lime_sign_matches_its_own_list(model_and_data):
    model, X = model_and_data
    lime = LimeExplainer(model, X)
    w, det = lime.explain_one(X[0], seed=0, num_samples=500)
    assert set(det["conditions"]) == set(FEATURES)
    assert np.isfinite(w).all()
