import pickle

import numpy as np

from airbnb_common import FEATURES


def test_preprocessing_fills_missing(sample_data, fitted_pipeline):
    features = sample_data[FEATURES]

    transformed = fitted_pipeline.named_steps["prepare"].transform(features)

    assert transformed.shape[0] == len(features)
    assert np.isfinite(transformed).all()


def test_one_prediction_per_row(sample_data, fitted_pipeline):
    features = sample_data[FEATURES].head(5)

    predictions = fitted_pipeline.predict(features)

    assert predictions.shape == (5,)
    assert np.isfinite(predictions).all()


def test_pickle_keeps_predictions(sample_data, fitted_pipeline, tmp_path):
    path = tmp_path / "model.pkl"

    with open(path, "wb") as file:
        pickle.dump(fitted_pipeline, file)
    with open(path, "rb") as file:
        restored = pickle.load(file)

    assert path.is_file()
    np.testing.assert_allclose(
        restored.predict(sample_data[FEATURES]),
        fitted_pipeline.predict(sample_data[FEATURES]),
    )
