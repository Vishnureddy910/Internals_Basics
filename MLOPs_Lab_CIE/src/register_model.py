import mlflow
from mlflow.tracking import MlflowClient
import json
import os

os.makedirs("results", exist_ok=True)

client = MlflowClient()

experiment_name = "commuhealth-outbreak-risk-score"
experiment = client.get_experiment_by_name(experiment_name)

# Get runs sorted by MAE (ascending)
runs = client.search_runs(
    experiment_ids=[experiment.experiment_id],
    order_by=["metrics.mae ASC"]
)

best_run = runs[0]
run_id = best_run.info.run_id
mae = best_run.data.metrics["mae"]

# Register model from this run
model_name = "commuhealth-outbreak-risk-score-predictor"
model_uri = f"models:/{model_name}/1"

result = mlflow.register_model(model_uri, model_name)

output = {
    "registered_model_name": model_name,
    "version": result.version,
    "run_id": run_id,
    "source_metric": "mae",
    "source_metric_value": mae
}

with open("results/step4_s6.json", "w") as f:
    json.dump(output, f, indent=4)

print("Task 4 completed")
