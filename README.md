# Medical Insurance Charge Estimator

A regression model that predicts annual medical insurance charges from
patient attributes, served through a FastAPI backend with a small web UI.

**Live demo:** [Medical Insurance Charge Estimator](https://insurance-charge-estimator-kgum.onrender.com)

![Medical Insurance Charge Estimator](./docs/cover/cover.png)

## Stack

- **Model:** scikit-learn `Pipeline` — `ColumnTransformer` (StandardScaler +
  OneHotEncoder) feeding a `TransformedTargetRegressor`-wrapped
  `RandomForestRegressor`, tuned with `RandomizedSearchCV`.
- **API:** FastAPI, Pydantic-validated request/response schemas.
- **UI:** plain HTML/CSS/JS, served via Jinja2 — no frontend framework.
- **Data:** [Medical Cost Personal Datasets](https://www.kaggle.com/datasets/mirichoi0218/insurance) (1,338 rows).

Test RMSE: **$4,361** (mean target ≈ $13,270 — roughly 33% of the mean).

## Project structure

```
insurance-service/
├── train_model.py      # trains and saves the pipeline
├── app.py               # FastAPI service (/, /predict, /health)
├── model/                # saved pipeline (.pkl)
├── templates/index.html  # UI
└── requirements.txt
```

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python train_model.py           # only needed if model/ is empty or you want to retrain
uvicorn app:app --reload --port 8000
```

Open `http://127.0.0.1:8000/`.

## API

```
POST /predict
Content-Type: application/json

{
  "age": 35,
  "sex": "male",
  "bmi": 28.5,
  "children": 2,
  "smoker": "no",
  "region": "northeast"
}

-> {"predicted_charges": 7931.23}
```

`GET /health` returns `{"status": "ok", "model_loaded": true}` for uptime checks.

## Notes on the model

- Split is stratified on `smoker`, since it's the dominant predictor of
  `charges` and imbalanced (~80/20) in the raw data.
- Target is log-transformed (`TransformedTargetRegressor`, `log1p`/`expm1`)
  because `charges` is right-skewed — a small number of high-cost patients
  would otherwise dominate the loss.
- No imputation step — the dataset has zero missing values, confirmed
  before building the pipeline rather than added defensively.
