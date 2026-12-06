import os
from pathlib import Path

import boto3
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_COLUMNS = ["latitude", "longitude", "accommodates", "bathrooms", "bedrooms", "beds", "minimum_nights"]
CATEGORY_COLUMNS = ["neighbourhood_cleansed", "property_type", "room_type"]
FEATURES = NUMERIC_COLUMNS + CATEGORY_COLUMNS
TARGET = "price"

TRAIN_SNAPSHOT = "2026-03-21"
TEST_SNAPSHOT = "2026-09-17"

MODEL_PATH = Path(os.environ.get("MODEL_PATH", "artifacts/model.pkl"))


def read_s3_csv():
    s3 = boto3.client(
        "s3",
        endpoint_url=os.environ["S3_ENDPOINT_URL"],
        region_name=os.environ["AWS_DEFAULT_REGION"],
    )
    response = s3.get_object(Bucket=os.environ["S3_BUCKET"], Key=os.environ["S3_KEY"])
    return pd.read_csv(response["Body"])


def build_pipeline():
    numeric_pipeline = Pipeline([
        ("fill", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    category_pipeline = Pipeline([
        ("fill", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=20, sparse_output=False)),
    ])
    preprocessor = ColumnTransformer([
        ("numbers", numeric_pipeline, NUMERIC_COLUMNS),
        ("categories", category_pipeline, CATEGORY_COLUMNS),
    ])
    return Pipeline([
        ("prepare", preprocessor),
        ("model", TransformedTargetRegressor(
            regressor=HistGradientBoostingRegressor(random_state=42),
            func=np.log1p,
            inverse_func=np.expm1,
        )),
    ])
