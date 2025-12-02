FROM python:3.10-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
# Jalankan training dulu saat build image agar model masuk ke dalam image
# Atau lebih baik training di luar Docker (GitHub Actions), tapi cara ini paling simpel untuk pemula.
RUN python train.py 

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8080"]