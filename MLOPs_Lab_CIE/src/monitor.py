import json
import pandas as pd

# Load training data
train = pd.read_csv("data/training_data.csv")

train_pd_mean = train["population_density"].mean()
train_vac_mean = train["vaccination_pct"].mean()

# Load logs
records = []
with open("logs/predictions.jsonl") as f:
    for line in f:
        records.append(json.loads(line))

live_df = pd.DataFrame([r["input"] for r in records])

live_pd_mean = live_df["population_density"].mean()
live_vac_mean = live_df["vaccination_pct"].mean()

alerts = []

# Population density check
pd_shift = abs(live_pd_mean - train_pd_mean)
if pd_shift > 2512.8:
    alerts.append({
        "feature": "population_density",
        "train_mean": train_pd_mean,
        "live_mean": live_pd_mean,
        "shift": pd_shift,
        "threshold": 2512.8,
        "status": "ALERT"
    })

# Vaccination check
vac_shift = abs(live_vac_mean - train_vac_mean)
if vac_shift > 13.18:
    alerts.append({
        "feature": "vaccination_pct",
        "train_mean": train_vac_mean,
        "live_mean": live_vac_mean,
        "shift": vac_shift,
        "threshold": 13.18,
        "status": "ALERT"
    })

output = {
    "total_predictions": len(records),
    "mean_prediction": sum(r["prediction"] for r in records) / len(records),
    "drift_detected": len(alerts) > 0,
    "alerts": alerts
}

with open("results/step3_s5.json", "w") as f:
    json.dump(output, f, indent=4)

print("Task 3 completed")
