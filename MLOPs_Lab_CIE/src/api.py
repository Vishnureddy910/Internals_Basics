import json
from datetime import datetime
import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import joblib
import pandas as pd

app = FastAPI()

# Load model (we’ll save Ridge model soon)
model = None

class InputData(BaseModel):
    population_density: int = Field(..., ge=100)
    vaccination_pct: float = Field(..., ge=30)
    sanitation_index: float = Field(..., ge=1, le=10)
    rainfall_mm: float = Field(..., ge=50, le=500)

@app.on_event("startup")
def load_model():
    global model
    model = joblib.load("models/model.pkl")

@app.get("/heartbeat")
def heartbeat():
    return {
        "alive": True,
        "service": "CommuHealth outbreak_risk_score API"
    }

@app.post("/infer")
def infer(data: InputData):
    try:
        df = pd.DataFrame([data.dict()])
        prediction = model.predict(df)[0]

        # Create logs folder
        os.makedirs("logs", exist_ok=True)

        log_entry = {
            "timestamp": datetime.utcnow().isoformat(),
            "input": data.dict(),
            "prediction": float(prediction)
        }

        with open("logs/predictions.jsonl", "a") as f:
            f.write(json.dumps(log_entry) + "\n")

        return {"prediction": float(prediction)}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
