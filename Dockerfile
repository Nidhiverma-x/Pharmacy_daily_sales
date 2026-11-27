FROM python:3.12-slim

WORKDIR /app

RUN mkdir -p /Users/nidhiverma/Desktop/Pharmacy_daily_sales && ln -s /app/mlruns /Users/nidhiverma/Desktop/Pharmacy_daily_sales/mlruns


COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY mlflow.db .
COPY mlruns/ ./mlruns/
COPY data/cleaned/ ./data/cleaned/

ENV MLFLOW_TRACKING_URI=sqlite:////app/mlflow.db
ENV PYTHONUNBUFFERED=1

EXPOSE 8000

CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
