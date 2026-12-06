import pickle

from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from airbnb_common import FEATURES, MODEL_PATH, TARGET, TEST_SNAPSHOT, TRAIN_SNAPSHOT, build_pipeline, read_s3_csv


def main():
    df = read_s3_csv()
    print("Прочитано из S3:", df.shape)

    train = df[df["snapshot_date"] == TRAIN_SNAPSHOT]
    test = df[df["snapshot_date"] == TEST_SNAPSHOT]

    model_pipeline = build_pipeline()
    model_pipeline.fit(train[FEATURES], train[TARGET])

    test_pred = model_pipeline.predict(test[FEATURES])
    metrics = {
        "mae": round(mean_absolute_error(test[TARGET], test_pred), 2),
        "rmse": round(root_mean_squared_error(test[TARGET], test_pred), 2),
        "r2": round(r2_score(test[TARGET], test_pred), 3),
    }
    print("Метрики на test:", metrics)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with MODEL_PATH.open("wb") as file:
        pickle.dump(model_pipeline, file)
    print("Модель сохранена:", MODEL_PATH)


if __name__ == "__main__":
    main()
