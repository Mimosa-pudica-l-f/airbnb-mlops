# Airbnb MLOps

## Задача

Регрессия: предсказать цену за ночь `price` (GBP) объявления Airbnb в Лондоне.

## Данные

Inside Airbnb London, `s3://mlops26-course-bucket/prepared/listings.csv`.
Три снимка: март — train, июнь — validation, сентябрь — test.

## Структура

```
01_read_data.ipynb   чтение CSV из S3 с запасной локальной копией
01_training.ipynb    обучение модели
02_pipeline.ipynb    sklearn Pipeline, сохранение в model.pkl
airbnb_common.py     общий код для train.py и app.py
train.py             обучение для Docker
app.py               FastAPI, POST /predict
Dockerfile.train
Dockerfile.api
compose.yaml
requirements.txt
request.json         пример запроса
.env.example         нужные переменные окружения
```

## Настройка S3

```bash
cp .env.example .env
```

В `.env` указать ключи. Переменные: `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_DEFAULT_REGION`, `S3_ENDPOINT_URL`, `S3_BUCKET`, `S3_KEY`.

## Запуск

Ноутбуки:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt ipykernel
```

Docker:

```bash
docker compose up --build
```

Запрос к API:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  --data-binary @request.json
```
