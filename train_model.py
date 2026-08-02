"""
train_model.py

Direct translation of the training notebook (Steps 1-7) into a script.
Runs the full RandomizedSearchCV on every execution — matches the
notebook exactly, no hardcoded "best params" shortcut.

Run once to produce model/medical_insurance_charges.pkl, which
app.py loads at startup.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import randint
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import (
    RandomizedSearchCV,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

DATA_URL = (
    "https://raw.githubusercontent.com/stedy/"
    "Machine-Learning-with-R-datasets/master/insurance.csv"
)
MODEL_PATH = Path(__file__).parent / "model" / "medical_insurance_charges.pkl"


def main() -> None:
    # --- Step 1 — Load ---
    medical_insurance = pd.read_csv(DATA_URL)

    # --- Step 2 — Train/test split, stratified on smoker ---
    train_set, test_set = train_test_split(
        medical_insurance,
        test_size=0.2,
        stratify=medical_insurance["smoker"],
        random_state=42,
    )
    medical_insurance_X_train = train_set.drop("charges", axis=1)
    medical_insurance_y_train = train_set["charges"].copy()

    # --- Step 3 — Preprocessing ---
    num_attribs = medical_insurance_X_train.select_dtypes(
        include=[np.number]
    ).columns.tolist()
    cat_attribs = medical_insurance_X_train.select_dtypes(
        exclude=[np.number]
    ).columns.tolist()

    num_pipeline = Pipeline(steps=[("scale", StandardScaler())])
    cat_pipeline = Pipeline(
        steps=[("encode", OneHotEncoder(handle_unknown="ignore"))]
    )

    preprocessing = ColumnTransformer([
        ("num", num_pipeline, num_attribs),
        ("cat", cat_pipeline, cat_attribs),
    ])

    # --- Step 4 — Model selection ---
    models = {
        "LinearRegression": LinearRegression(),
        "DecisionTree": DecisionTreeRegressor(random_state=42),
        "RandomForest": RandomForestRegressor(random_state=42, n_jobs=-1),
    }

    transformed_models = {}
    for name, model in models.items():
        transformed_models[name + "Transformed"] = TransformedTargetRegressor(
            regressor=model,
            func=np.log1p,
            inverse_func=np.expm1,
        )

    for name, model in transformed_models.items():
        full_pipeline = Pipeline(
            steps=[("preprocessing", preprocessing), ("model", model)]
        )
        rmses = -cross_val_score(
            full_pipeline,
            medical_insurance_X_train,
            medical_insurance_y_train,
            scoring="neg_root_mean_squared_error",
            cv=10,
        )
        print(f"{name:15s}  mean RMSE = {rmses.mean():>10,.0f} std = {rmses.std():>8,.0f}")

    # --- Step 5 — Fine-tune the winner (RandomForest) ---
    full_pipeline = Pipeline(steps=[
        ("preprocessing", preprocessing),
        ("model", transformed_models["RandomForestTransformed"]),
    ])

    param_distribs = {
        "model__regressor__n_estimators": randint(low=50, high=300),
        "model__regressor__max_features": randint(low=2, high=8),
        "model__regressor__max_depth": randint(low=5, high=30),
    }

    rnd_search = RandomizedSearchCV(
        full_pipeline,
        param_distributions=param_distribs,
        n_iter=20,
        cv=5,
        scoring="neg_root_mean_squared_error",
        random_state=42,
        n_jobs=-1,
    )
    rnd_search.fit(medical_insurance_X_train, medical_insurance_y_train)

    print("Best params:", rnd_search.best_params_)
    print("Best CV RMSE:", -rnd_search.best_score_)

    # --- Step 6 — Test set evaluation ---
    final_model = rnd_search.best_estimator_

    medical_insurance_X_test = test_set.drop("charges", axis=1)
    medical_insurance_y_test = test_set["charges"].copy()

    final_predictions = final_model.predict(medical_insurance_X_test)
    final_mse = mean_squared_error(medical_insurance_y_test, final_predictions)
    final_rmse = np.sqrt(final_mse)
    print(f"Final test RMSE: {final_rmse:,.0f}")

    # --- Step 7 — Save ---
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, MODEL_PATH)
    print(f"Saved model to {MODEL_PATH}")


if __name__ == "__main__":
    main()
