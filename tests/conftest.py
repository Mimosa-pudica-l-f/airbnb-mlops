import numpy as np
import pandas as pd
import pytest

from airbnb_common import FEATURES, build_pipeline


@pytest.fixture
def sample_data():
    # перечислила, чтобы не читать полный датсет
    return pd.DataFrame({
        "latitude": [51.51, 51.60, 51.37, 51.39, 51.52, 51.50, 51.55, 51.45],
        "longitude": [-0.20, -0.06, -0.10, -0.27, -0.12, -0.15, -0.08, -0.30],
        "accommodates": [2, 6, 2, 2, 4, 1, 3, 5],
        "bathrooms": [1.0, 1.5, 1.0, 1.0, 2.0, 1.0, 1.0, 2.0],
        "bedrooms": [1.0, 3.0, np.nan, 1.0, 2.0, 1.0, 1.0, 2.0],
        "beds": [1.0, 4.0, 1.0, 1.0, 2.0, 1.0, 2.0, 3.0],
        "minimum_nights": [4.0, 2.0, 1.0, 3.0, 2.0, 1.0, 5.0, 2.0],
        "neighbourhood_cleansed": ["Kensington and Chelsea", "Haringey", "Croydon", "Kingston upon Thames",
                                   "Westminster", "Camden", "Hackney", "Ealing"],
        "property_type": ["Entire rental unit", "Entire home", "Private room in rental unit", "Entire rental unit",
                          "Entire rental unit", "Private room in home", "Entire rental unit", "Entire home"],
        "room_type": ["Entire home/apt", "Entire home/apt", "Private room", "Entire home/apt",
                      "Entire home/apt", "Private room", "Entire home/apt", "Entire home/apt"],
        "price": [251.75, 201.6, 73.0, 126.0, 320.0, 60.0, 150.0, 210.0],
    })


@pytest.fixture
def fitted_pipeline(sample_data):
    return build_pipeline().fit(sample_data[FEATURES], sample_data["price"])


@pytest.fixture
def valid_row():
    return {
        "latitude": 51.5111,
        "longitude": -0.19825,
        "accommodates": 2,
        "bathrooms": 1.0,
        "bedrooms": 1.0,
        "beds": 1.0,
        "minimum_nights": 3,
        "neighbourhood_cleansed": "Kensington and Chelsea",
        "property_type": "Entire rental unit",
        "room_type": "Entire home/apt",
    }
