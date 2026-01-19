import pandas as pd
import joblib
from fastapi import FastAPI, BackgroundTasks
from pydantic import BaseModel
from contextlib import asynccontextmanager
import datetime
import os

LOG_FILE_NAME = "forecast_api_logs.csv"
MODEL_FILE = "forecast_model.pkl"

model = None
model_features = None
last_known_data = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, model_features, last_known_data
    try:
        if os.path.exists(MODEL_FILE):
            artifacts = joblib.load(MODEL_FILE)
            model = artifacts['model']
            model_features = artifacts['features']
            last_known_data = pd.DataFrame(artifacts['last_data']) 
            print("Model & Artifacts loaded successfully.")
        else:
            print("WARNING: Model file not found. API will not predict.")
    except Exception as e:
        print(f"FATAL: Error loading model: {e}")
    yield

app = FastAPI(lifespan=lifespan)

class ForecastRequest(BaseModel):
    months_ahead: int = 1

def save_log_local(log_df):
    try:
        header = not os.path.exists(LOG_FILE_NAME)
        log_df.to_csv(LOG_FILE_NAME, mode='a', header=header, index=False)
        print("Log saved locally.")
    except Exception as e:
        print(f"Failed to save log: {e}")

@app.get("/")
def root():
    return {"status": "Forecasting API is running (Local Mode)"}

@app.post("/predict")
def predict_sales(req: ForecastRequest, background_tasks: BackgroundTasks):
    if model is None:
        return {"error": "Model not loaded"}
    
    try:
        last_row = last_known_data.iloc[-1]
        
        input_vector = []
        for feature in model_features:
            if feature == 'time_trend':
                input_vector.append(last_row['time_trend'] + req.months_ahead)
            elif feature == 'month':
                next_month = (last_row['month'] + req.months_ahead - 1) % 12 + 1
                input_vector.append(next_month)
            else:
                input_vector.append(last_row.get(feature, 0))
        
        input_df = pd.DataFrame([input_vector], columns=model_features)
        
        prediction = model.predict(input_df)[0]
        
        # Logging
        log_data = pd.DataFrame({
            'timestamp': [datetime.datetime.now().isoformat()],
            'Quantity': [last_row['Quantity']], 
            'Discount': [last_row['Discount']], 
            'Predicted_Sales': [prediction]
        })
        
        background_tasks.add_task(save_log_local, log_data)

        return {
            "forecast_month_ahead": req.months_ahead,
            "predicted_sales": float(prediction),
            "model_type": "Linear Regression"
        }
        
    except Exception as e:
        return {"error": str(e)}