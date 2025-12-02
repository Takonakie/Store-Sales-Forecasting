import pandas as pd
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset
from google.cloud import storage
import io
import os

BUCKET_NAME = "churn_api_logs"
LOG_FILE = "forecast_api_logs.csv" 
REFERENCE_FILE = "stores_sales_forecasting.csv" 

def load_data():
    print("Loading data dari GCS...")
    client = storage.Client()
    bucket = client.bucket(BUCKET_NAME)

    # 1. Reference (Training Data)
    blob_ref = bucket.blob(REFERENCE_FILE)
    data_ref = blob_ref.download_as_bytes()
    # Perlu agregasi yang sama dengan training agar apple-to-apple
    ref_df = pd.read_csv(io.BytesIO(data_ref), encoding='latin-1')
    ref_df['Order Date'] = pd.to_datetime(ref_df['Order Date'])
    ref_df = ref_df.set_index('Order Date')
    ref_df = ref_df.resample('MS').agg({'Quantity': 'sum', 'Discount': 'mean', 'Sales': 'sum'})
    
    # 2. Current (Logs)
    blob_curr = bucket.blob(LOG_FILE)
    if not blob_curr.exists():
        print("Log file tidak ditemukan.")
        return None, None
    
    data_curr = blob_curr.download_as_bytes()
    curr_df = pd.read_csv(io.BytesIO(data_curr))
    
    return ref_df, curr_df

def run_monitoring():
    ref_df, curr_df = load_data()
    
    if ref_df is None or curr_df is None:
        return

    print("Menganalisis drift...")
    
    # Kita bandingkan distribusi fitur Quantity dan Discount
    # (Sales di Reference vs Predicted_Sales di Logs bisa jadi indikator juga)
    
    # Mapping kolom log ke kolom reference
    # Logs: Quantity, Discount, Predicted_Sales
    # Ref: Quantity, Discount, Sales
    
    # Cek Drift pada Fitur Input (Quantity & Discount)
    drift_report = Report(metrics=[DataDriftPreset()])
    
    # Pilih kolom yang sama untuk dibandingkan
    columns = ['Quantity', 'Discount']
    
    drift_report.run(
        reference_data=ref_df[columns], 
        current_data=curr_df[columns]
    )
    
    drift_report.save_html("forecast_drift_report.html")
    print("Laporan drift disimpan: forecast_drift_report.html")
    
    # Logic Alerting
    results = drift_report.as_dict()
    drift_detected = results['metrics'][0]['result']['dataset_drift']
    
    if drift_detected:
        print("ALERT: Terdeteksi Data Drift pada pola Quantity/Discount!")
        exit(1) # Signal failure ke GitHub Actions
    else:
        print("Data stabil.")

if __name__ == "__main__":
    run_monitoring()