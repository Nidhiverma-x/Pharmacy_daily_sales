# G023 — MP015 Pharmacy Daily Sales (Lucknow)

**Group ID:** G023  
**Problem ID:** MP015  
**Course:** SCSE3040 MLOps  
**Faculty:** Amit Soni | **Batch:** 68  

---

## What this project is about

We are building a machine learning pipeline for the Lucknow Chemists Association.
The goal is to predict how many medicine units a pharmacy will sell on a given day,
so shops can order stock a day in advance and avoid shortages during flu season.

This is a regression problem. We measure our model using MAE (Mean Absolute Error).

---

## Team Members

| Enrolment No. | Name |
|---|---|
| S24CSEU2554 | AmitSinghKumar |
| S24CSEU2548 | AdityaRaj |
| S24CSEU2566 | SudarshanTanwar |
| S24CSEU2568 | Afrojkhan |
| S24CSEU2553 | NidhiVerma |

---

## Project Structure

```
data/raw/          raw CSVs (train & later tracked by DVC)
src/pharmacy_sales/ all Python modules
app/main.py        FastAPI service
tests/             pytest tests
models/            saved model file
k8s/               Kubernetes deployment and service
reports/           findings.yaml (data quality report)
predictions/       holdout predictions output
```

---

## How to run

Install dependencies:
```
pip install -r requirements.txt
```

Run data checks:
```
python src/pharmacy_sales/data_checks.py
```

Train the model:
```
python src/pharmacy_sales/train.py
```

Start the API:
```
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Run tests:
```
pytest tests/
```

---

## Data

| File | Rows | Description |
|---|---|---|
| data/raw/train.csv | 1,048 | Jan–Jun 2026, training data (messy, DVC tracked) |
| data/raw/later.csv | 300 | Jul–Aug 2026, used for drift monitoring (DVC tracked) |
| data/raw/holdout_features.csv | 250 | Sep 2026, final blind prediction set |

---

## API Rules

- `stock_lines` must be 5000 or below (client rule)
- `temp_c` must be 2.5 or above (client rule)
- Bad input returns HTTP 422 automatically
