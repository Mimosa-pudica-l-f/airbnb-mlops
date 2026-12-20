import io

import airbnb_common
from airbnb_common import FEATURES


class FakeS3:
    def __init__(self, csv_bytes):
        self.csv_bytes = csv_bytes
        self.requested = None

    def get_object(self, Bucket, Key):
        self.requested = (Bucket, Key)
        return {"Body": io.BytesIO(self.csv_bytes)}


def test_read_s3_csv_with_fake_client(sample_data, monkeypatch):
    fake_s3 = FakeS3(sample_data.to_csv(index=False).encode("utf-8"))

    def fake_client(service_name, endpoint_url, region_name):
        return fake_s3

    # поставла заглушку через monkeypatch, как в лекции
    monkeypatch.setattr(airbnb_common.boto3, "client", fake_client)
    monkeypatch.setenv("S3_ENDPOINT_URL", "https://storage.example.com")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "ru-central1")
    monkeypatch.setenv("S3_BUCKET", "test-bucket")
    monkeypatch.setenv("S3_KEY", "prepared/listings.csv")

    result = airbnb_common.read_s3_csv()

    assert fake_s3.requested == ("test-bucket", "prepared/listings.csv")
    assert result.shape == sample_data.shape
    assert result.columns.tolist() == sample_data.columns.tolist()
    assert result["price"].dtype == "float64"
    assert result["room_type"].dtype == "object"


def test_features_without_target_and_ids():
    assert "price" not in FEATURES
    assert "listing_id" not in FEATURES
    assert "snapshot_date" not in FEATURES
