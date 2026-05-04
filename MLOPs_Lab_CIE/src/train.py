import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import mlflow
import json
import os

# Create results folder if not exists
os.makedirs("results", exist_ok=True)

# Load data
df = pd.read_csv("data/training_data.csv")

X = df.drop("outbreak_risk_score", axis=1)
y = df["outbreak_risk_score"]

# Train-test split (MANDATORY)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Metrics function
def compute_metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    return mae, rmse, r2, mape

mlflow.set_experiment("commuhealth-outbreak-risk-score")

results = []

models = {
    "LinearRegression": LinearRegression(),
    "Ridge": Ridge(alpha=1.0)
}

for name, model in models.items():
    with mlflow.start_run():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        mae, rmse, r2, mape = compute_metrics(y_test, preds)

        # Log params + metrics
        mlflow.log_param("model_name", name)
        if name == "Ridge":
            mlflow.log_param("alpha", 1.0)

        mlflow.log_metric("mae", mae)
        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("r2", r2)
        mlflow.log_metric("mape", mape)

        mlflow.set_tag("experiment_type", "baseline_comparison")
        mlflow.sklearn.log_model(model, "model")

        results.append({
            "name": name,
            "mae": mae,
            "rmse": rmse,
            "r2": r2,
            "mape": mape
        })

# Select best model by MAE
best_model = min(results, key=lambda x: x["mae"])
best_model_name = best_model["name"]

if best_model_name == "LinearRegression":
    final_model = LinearRegression()
else:
    final_model = Ridge(alpha=1.0)

final_model.fit(X, y)

import joblib
os.makedirs("models", exist_ok=True)
joblib.dump(final_model, "models/model.pkl")

output = {
    "experiment_name": "commuhealth-outbreak-risk-score",
    "models": results,
    "best_model": best_model["name"],
    "best_metric_name": "mae",
    "best_metric_value": best_model["mae"]
}

# Save JSON
with open("results/step1_s1.json", "w") as f:
    json.dump(output, f, indent=4)

print("Task 1 completed. Results saved.")
