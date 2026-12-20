import pickle

import pandas as pd
import pytest
from fastapi.testclient import TestClient

import app as api


@pytest.fixture
def client(fitted_pipeline, tmp_path, monkeypatch):
    model_path = tmp_path / "model.pkl"
    with open(model_path, "wb") as file:
        pickle.dump(fitted_pipeline, file)
    # app.py загружает модель из MODEL_PATH, подменила путь на временный файл
    monkeypatch.setattr(api, "MODEL_PATH", model_path)
    with TestClient(api.app) as test_client:
        yield test_client


def test_predict(client, valid_row, fitted_pipeline):
    response = client.post("/predict", json=valid_row)

    expected = fitted_pipeline.predict(pd.DataFrame([valid_row]))[0]
    assert response.status_code == 200
    assert response.json() == {"price_gbp": round(float(expected), 2)}


def test_predict_without_room_type(client, valid_row):
    del valid_row["room_type"]

    response = client.post("/predict", json=valid_row)

    assert response.status_code == 422
