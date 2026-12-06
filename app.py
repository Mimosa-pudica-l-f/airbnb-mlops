import pickle
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

from airbnb_common import FEATURES, MODEL_PATH


@asynccontextmanager
async def lifespan(app):
    with MODEL_PATH.open("rb") as file:
        app.state.model = pickle.load(file)
    yield


app = FastAPI(title="Airbnb London price API", lifespan=lifespan)


class ListingInput(BaseModel):
    latitude: float
    longitude: float
    accommodates: int
    bathrooms: float | None = None
    bedrooms: float | None = None
    beds: float | None = None
    minimum_nights: float | None = None
    neighbourhood_cleansed: str
    property_type: str
    room_type: str


@app.post("/predict")
def predict(listing: ListingInput):
    row = pd.DataFrame([listing.model_dump()], columns=FEATURES)
    price = app.state.model.predict(row)[0]
    return {"price_gbp": round(float(price), 2)}
