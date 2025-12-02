import pandas as pd
import joblib
from fastapi import FastAPI, BackgroundTasks
from pydantic import BaseModel
import os
from contextlib import asynccontextmanager
from google.cloud import storage
import io
import datetime

# --- Konfigurasi GCS ---
BUCKET_NAME = "churn_api_logs" # Pastikan bucket ini ada
LOG_FILE_NAME = "forecast_api_logs.csv"

# Global variables
model = None
model_features = None
last_known_data = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load model saat startup
    global model, model_features, last_known_data
    try:
        # Pastikan file ini ada (hasil dari train.py)
        artifacts = joblib.load('forecast_model.pkl')
        model = artifacts['model']
        model_features = artifacts['features']
        last_known_data = pd.DataFrame(artifacts['last_data']) 
        print("Model & Artifacts loaded successfully.")
    except Exception as e:
        print(f"FATAL: Error loading model: {e}")
    yield

app = FastAPI(lifespan=lifespan)

class ForecastRequest(BaseModel):
    months_ahead: int = 1

def save_log_to_gcs(log_df):
    """Fungsi untuk menyimpan log ke GCS tanpa mengganggu respon API"""
    try:
        storage_client = storage.Client()
        bucket = storage_client.bucket(BUCKET_NAME)
        blob = bucket.blob(LOG_FILE_NAME)

        # Cek apakah file log sudah ada
        if blob.exists():
            # Download, append, upload ulang
            existing_data = blob.download_as_text()
            # Append tanpa header
            new_data = log_df.to_csv(index=False, header=False)
            updated_content = existing_data + new_data
        else:
            # Buat file baru dengan header
            updated_content = log_df.to_csv(index=False)

        blob.upload_from_string(updated_content, content_type='text/csv')
        print("Log saved to GCS.")
    except Exception as e:
        print(f"Failed to save log: {e}")

@app.get("/")
def root():
    return {"status": "Forecasting API is running"}

@app.post("/predict")
def predict_sales(req: ForecastRequest, background_tasks: BackgroundTasks):
    if model is None:
        return {"error": "Model not loaded"}
    
    try:
        # 1. Siapkan Data Input
        last_row = last_known_data.iloc[-1]
        
        # Mock input: Menggunakan rata-rata/nilai terakhir untuk fitur lag
        # Di production nyata, ini harus diquery dari database transaksi live
        input_vector = []
        for feature in model_features:
            if feature == 'time_trend':
                # Lanjutkan trend waktu
                input_vector.append(last_row['time_trend'] + req.months_ahead)
            elif feature == 'month':
                # Hitung bulan depan (sederhana)
                next_month = (last_row['month'] + req.months_ahead - 1) % 12 + 1
                input_vector.append(next_month)
            else:
                # Untuk lag features (sales_lag_12 dll), gunakan nilai terakhir yang diketahui
                input_vector.append(last_row.get(feature, 0))
        
        input_df = pd.DataFrame([input_vector], columns=model_features)
        
        # 2. Prediksi
        prediction = model.predict(input_df)[0]
        
        # 3. Logging (PENTING untuk Drift Detection)
        # Kita catat fitur utama (Quantity, Discount) dan Hasil Prediksi
        log_data = pd.DataFrame({
            'timestamp': [datetime.datetime.now().isoformat()],
            'Quantity': [last_row['Quantity']], # Asumsi Quantity terakhir
            'Discount': [last_row['Discount']], # Asumsi Discount terakhir
            'Predicted_Sales': [prediction]
        })
        
        # Kirim ke GCS di background agar API tetap cepat
        background_tasks.add_task(save_log_to_gcs, log_data)

        return {
            "forecast_month_ahead": req.months_ahead,
            "predicted_sales": float(prediction),
            "model_type": "Linear Regression"
        }
        
    except Exception as e:
        return {"error": str(e)}