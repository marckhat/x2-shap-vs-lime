"""API smoke test against a throwaway local MLflow store."""
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sklearn.ensemble import GradientBoostingRegressor


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    import mlflow
    from mlflow.tracking import MlflowClient

    store = tmp_path_factory.mktemp("mlflow")
    mlflow.set_tracking_uri(f"sqlite:///{store}/db.sqlite")
    from x2 import api
    from x2.config import FEATURES, MODEL_ALIAS, MODEL_NAME

    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, len(FEATURES)))
    y = X[:, 0] + rng.normal(scale=0.1, size=400)
    model = GradientBoostingRegressor(n_estimators=30, random_state=0).fit(X, y)
    with mlflow.start_run():
        info = mlflow.sklearn.log_model(model, name="model", registered_model_name=MODEL_NAME,
                                        skops_trusted_types=["sklearn.tree._tree.Tree"])
        np.save(store / "lime_training_data.npy", X)
        mlflow.log_artifact(str(store / "lime_training_data.npy"), "explainer")
    MlflowClient().set_registered_model_alias(MODEL_NAME, MODEL_ALIAS, info.registered_model_version)
    api.state.loaded = False
    return TestClient(api.app)


DISTRICT = {"MedInc": 1.0, "HouseAge": 0.2, "AveRooms": 0.1, "AveBedrms": 0.0,
            "Population": 0.3, "AveOccup": -0.1, "Latitude": 0.5, "Longitude": -0.5}


def test_explain_shap(client):
    r = client.post("/explain", json=DISTRICT)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["method"] == "shap" and body["additivity_error"] < 1e-6
    assert body["top3"][0] == "MedInc"
    total = body["base_value"] + sum(c["contribution"] for c in body["contributions"])
    assert total == pytest.approx(body["prediction"])
    assert body["compute_ms"] >= 0


def test_explain_lime(client):
    r = client.post("/explain?method=lime&seed=1&num_samples=500", json=DISTRICT)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["method"] == "lime" and body["seed"] == 1
    assert all(c["condition"] for c in body["contributions"])
