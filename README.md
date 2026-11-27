# Pharmacy Daily Sales Prediction – MP015

## Project Information

- **Group ID:** G023
- **Problem ID:** MP015
- **Project:** Pharmacy Daily Sales Prediction (Lucknow)
- **Faculty:** Amit Soni
- **Batch:** 68

## Team Members

| Name | Enrollment Number |
|---|---|
| Amit Singh Kumar | S24CSEU2554 |
| Aditya Raj | S24CSEU2548 |
| Sudarshan Tanwar | S24CSEU2566 |
| Afroj Khan | S24CSEU2568 |
| Nidhi Verma | S24CSEU2553 |

## Project Overview

This project develops a machine learning pipeline to predict daily pharmacy sales using features such as reported flu cases, temperature, nearby clinics, discounts, stock levels, distance to hospitals, shop type and locality.

## Technologies Used

- Python 3.12
- Pandas and NumPy
- Scikit-learn
- MLflow
- FastAPI and Uvicorn
- Docker
- Kubernetes
- Git and GitHub

## Project Pipeline

1. Analyze the original dataset and identify data quality issues.
2. Clean duplicate records, sentinel values, inconsistent categories and stuck sensor readings.
3. Train and evaluate the initial Random Forest model.
4. Track experiments and register model versions using MLflow.
5. Monitor feature drift and model performance.
6. Train and compare a second model using later data.
7. Generate predictions for the holdout dataset.
8. Serve predictions through a FastAPI application.
9. Containerize the API using Docker and deploy it on Kubernetes.

## Model Results

| Metric | Result |
|---|---:|
| V1 MAE on check set | 129.6795 |
| V2 MAE on check set | 56.3885 |
| Model decision | Promote V2 |
| Champion version | 2 |

## API Endpoints

- `GET /health` – checks API health.
- `POST /predict` – returns a pharmacy sales prediction.

The prediction endpoint validates incoming input and returns the predicted sales value.

## Docker

Build the API image:

```bash
docker build -t mp015-api:1.1 .

```

## Kubernetes

The API is deployed using Kubernetes with three replicas and a ClusterIP service.

Apply the configuration:

```bash
kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/service.yaml
```

## Output

Final holdout predictions are saved in `predictions/holdout_predictions.csv` with record IDs and predicted sales values.
