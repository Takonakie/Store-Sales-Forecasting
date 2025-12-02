import pandas as pd
from sklearn.linear_model import LinearRegression
import joblib
from google.cloud import storage
import io
import os

# Konfigurasi
BUCKET_NAME = "churn_api_logs" 
DATA_FILE = "stores_sales_forecasting.csv"
MODEL_FILE = "forecast_model.pkl"

def load_data():
    print("Mengunduh data dari GCS...")
    try:
        client = storage.Client()
        bucket = client.bucket(BUCKET_NAME)
        blob = bucket.blob(DATA_FILE)
        data = blob.download_as_bytes()
        df = pd.read_csv(io.BytesIO(data), encoding='latin-1')
        return df
    except Exception as e:
        print(f"Gagal download dari GCS: {e}")
        # Fallback lokal untuk testing
        if os.path.exists(DATA_FILE):
            return pd.read_csv(DATA_FILE, encoding='latin-1')
        raise

def preprocess_data(df):
    print("Preprocessing & Feature Engineering...")
    # Cleaning
    df.drop(['Row ID', 'Order ID', 'Ship Date', 'Customer ID', 'Customer Name', 
             'Country', 'City', 'Postal Code', 'Product ID', 'Category', 
             'Product Name', 'Profit', 'Ship Mode', 'Segment', 'State', 
             'Region', 'Sub-Category'], axis=1, inplace=True, errors='ignore')
    
    df.drop_duplicates(inplace=True)
    df['Order Date'] = pd.to_datetime(df['Order Date'])
    df = df.set_index('Order Date')

    # Resample Bulanan
    df_monthly = df.resample('MS').agg({'Sales': 'sum', 'Quantity': 'sum', 'Discount': 'mean'})

    # Feature Engineering (Lags)
    df_monthly['month'] = df_monthly.index.month
    
    # Lag Features
    for col in ['Sales', 'Quantity', 'Discount']:
        df_monthly[f'{col.lower()}_lag_12'] = df_monthly[col].shift(12)
    
    df_monthly['sales_lag_1'] = df_monthly['Sales'].shift(1)
    df_monthly['sales_rolling_mean_3'] = df_monthly['Sales'].shift(1).rolling(window=3).mean()
    
    # Hapus NaN
    df_model = df_monthly.dropna()
    df_model['time_trend'] = range(len(df_model))
    
    return df_model

def train():
    df = load_data()
    df_model = preprocess_data(df)
    
    target = 'Sales'
    # Gunakan semua kolom kecuali target dan raw features (Quantity/Discount saat ini tidak diketahui di masa depan)
    features = [c for c in df_model.columns if c not in [target, 'Quantity', 'Discount']]
    
    print(f"Melatih model dengan fitur: {features}")
    
    X = df_model[features]
    y = df_model[target]
    
    model = LinearRegression()
    model.fit(X, y)
    
    print("Training selesai.")
    
    # Simpan artifact lengkap
    artifacts = {
        'model': model,
        'features': features,
        'last_data': df_model.iloc[-12:].to_dict() # Simpan 12 bulan terakhir untuk lag
    }
    joblib.dump(artifacts, MODEL_FILE)
    print(f"Artifacts disimpan ke {MODEL_FILE}")

if __name__ == "__main__":
    train()