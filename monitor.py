import pandas as pd
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset
import os

# Konfigurasi Lokal
LOG_FILE = "forecast_api_logs.csv" 
REFERENCE_FILE = "data/stores_sales_forecasting.csv" 

def load_data():
    print("Loading data lokal...")
    
    if not os.path.exists(REFERENCE_FILE):
        print(f"Reference file {REFERENCE_FILE} tidak ditemukan.")
        return None, None

    # 1. Reference (Training Data)
    ref_df = pd.read_csv(REFERENCE_FILE, encoding='latin-1')
    ref_df['Order Date'] = pd.to_datetime(ref_df['Order Date'])
    ref_df = ref_df.set_index('Order Date')
    ref_df = ref_df.resample('MS').agg({'Quantity': 'sum', 'Discount': 'mean', 'Sales': 'sum'})
    
    # 2. Current (Logs)
    if not os.path.exists(LOG_FILE):
        print(f"Log file {LOG_FILE} belum terbentuk (belum ada request).")
        return ref_df, None
    
    curr_df = pd.read_csv(LOG_FILE)
    
    return ref_df, curr_df

def run_monitoring():
    ref_df, curr_df = load_data()
    
    if ref_df is None:
        return
    if curr_df is None or curr_df.empty:
        print("Data Log kosong, skip monitoring.")
        return

    print("Menganalisis drift...")
    
    drift_report = Report(metrics=[DataDriftPreset()])
    
    # Pastikan kolom yang dibandingkan ada di kedua dataframe
    columns = ['Quantity', 'Discount']
    
    drift_report.run(
        reference_data=ref_df[columns], 
        current_data=curr_df[columns]
    )
    
    drift_report.save_html("forecast_drift_report.html")
    print("Laporan drift disimpan: forecast_drift_report.html")
    
    results = drift_report.as_dict()
    drift_detected = results['metrics'][0]['result']['dataset_drift']
    
    if drift_detected:
        print("ALERT: Terdeteksi Data Drift!")
        # Di pipeline CI/CD, kita bisa exit(1) jika ingin menggagalkan build
        # exit(1) 
    else:
        print("Data stabil.")

if __name__ == "__main__":
    run_monitoring()