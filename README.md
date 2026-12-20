# Airbnb MLOps

Курсовой проект ML/DLOps.

## Задача

Регрессия: предсказать цену за ночь `price` (GBP) объявления Airbnb в Лондоне.

## Данные

Inside Airbnb London, `s3://mlops26-course-bucket/prepared/listings.csv`.
Три снимка: март - train, июнь - validation, сентябрь - test.

## Структура

```
01_read_data.ipynb     чтение CSV из S3 с запасной локальной копией
01_training.ipynb      обучение модели
02_pipeline.ipynb      sklearn Pipeline, сохранение в model.pkl
03_mlflow.ipynb        MLflow: запуски с разными параметрами и их сравнение
04_predictions.ipynb   CSV с предсказаниями для Streamlit
05_bootstrap.ipynb     доп. задание: сравнение двух моделей bootstrap
airbnb_common.py       общий код для train.py и app.py
train.py               обучение для Docker
app.py                 FastAPI, POST /predict
streamlit_app.py       анализ предсказаний
tests/                 тесты pytest
.github/workflows/     CI: pytest на push и pull_request
predictions/           june.csv (базовая выборка) и september.csv (новая)
Dockerfile.train
Dockerfile.api
compose.yaml
requirements.txt       зависимости приложения и Docker
requirements-dev.txt   + pytest, httpx, mlflow, streamlit
request.json           пример запроса
.env.example           нужные переменные окружения
```

## Настройка S3

```bash
cp .env.example .env
```

В `.env` указать ключи. Переменные: `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_DEFAULT_REGION`, `S3_ENDPOINT_URL`, `S3_BUCKET`, `S3_KEY`.

## Запуск

Окружение:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt ipykernel
```

Ноутбуки выполнять по порядку. `03_mlflow.ipynb` пишет запуски в `mlflow.db`.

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

Тесты (без S3, Docker и полного обучения):

```bash
python -m pytest
```

Streamlit:

```bash
streamlit run streamlit_app.py
```

В приложении загрузить `predictions/june.csv` и `predictions/september.csv`.

Дополнительное задание (статистика): `05_bootstrap.ipynb`. Модель A (параметры по умолчанию) и модель B (лучший запуск MLflow) сравниваются на test парным bootstrap: 95% интервалы MAE и их разности, p-value.
