import pandas as pd
import json
import urllib.request

CSV_PATH = "multiple_linear_regression_dataset.csv"
API_URL = "http://localhost:1235/v1/chat/completions"
MODEL = "qwen2.5-coder-7b-instruct"

# 1. Baca dataset lokal
df = pd.read_csv(CSV_PATH)

# 2. Siapkan informasi dataset
summary = df.describe().to_string()
correlation = df.corr(numeric_only=True).to_string()
data = df.to_string(index=False)

prompt = f"""
Kamu adalah asisten analisis data statistik.

Analisis dataset berikut secara objektif.

INFORMASI DATASET:
Jumlah baris: {len(df)}
Jumlah kolom: {len(df.columns)}
Nama kolom: {list(df.columns)}
Missing values:
{df.isnull().sum().to_string()}

STATISTIK DESKRIPTIF:
{summary}

KORELASI:
{correlation}

SELURUH DATA:
{data}

TUGAS:
1. Identifikasi variabel dependen dan independen yang mungkin.
2. Jelaskan karakteristik dataset.
3. Interpretasikan statistik deskriptif.
4. Jelaskan hubungan korelasi antarvariabel.
5. Berikan rekomendasi analisis statistik lanjutan.
6. Sebutkan keterbatasan analisis ini.

Jangan mengarang hasil pengujian statistik yang belum dilakukan.
Bedakan korelasi dan hubungan sebab-akibat.
"""

# 3. Kirim ke Qwen melalui API lokal
payload = {
    "model": MODEL,
    "messages": [
        {
            "role": "user",
            "content": prompt
        }
    ],
    "temperature": 0.1,
    "max_tokens": 1500
}

request = urllib.request.Request(
    API_URL,
    data=json.dumps(payload).encode("utf-8"),
    headers={"Content-Type": "application/json"},
    method="POST"
)

print("Mengirim dataset ke Qwen melalui LM Studio...")
print("Jumlah baris:", len(df))

with urllib.request.urlopen(request, timeout=240) as response:
    result = json.loads(response.read().decode("utf-8"))

print("\n========== HASIL ANALISIS QWEN ==========\n")
print(result["choices"][0]["message"]["content"])
print("\n=========================================")
