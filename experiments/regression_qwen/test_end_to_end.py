import json
import urllib.request
import pandas as pd
import statsmodels.api as sm

from scipy.stats import shapiro
from statsmodels.stats.diagnostic import (
    het_breuschpagan,
    linear_reset
)
from statsmodels.stats.outliers_influence import OLSInfluence

# ==================================================
# 1. KONFIGURASI
# ==================================================

CSV_FILE = "multiple_linear_regression_dataset.csv"
MODEL = "qwen2.5-coder-7b-instruct"
URL = "http://localhost:1235/v1/chat/completions"

# ==================================================
# 2. BACA DATA MENTAH
# ==================================================

df = pd.read_csv(CSV_FILE)

if not {"age", "experience", "income"}.issubset(df.columns):
    raise ValueError("Kolom dataset tidak sesuai.")

if df.empty:
    raise ValueError("Dataset kosong.")

if df[["age", "experience", "income"]].isnull().any().any():
    raise ValueError("Terdapat missing values. Periksa dataset.")

# ==================================================
# 3. PERHITUNGAN PEMBANDING PYTHON
# ==================================================

X = sm.add_constant(df[["age", "experience"]])
y = df["income"]

model = sm.OLS(y, X).fit()

shapiro_result = shapiro(model.resid)

bp_result = het_breuschpagan(
    model.resid,
    model.model.exog
)

reset_result = linear_reset(
    model,
    power=2,
    use_f=True
)

influence = OLSInfluence(model)
cooks = influence.cooks_distance[0]

threshold = 4 / len(df)

reference = {
    "data_quality": {
        "rows": int(len(df)),
        "columns": list(df.columns),
        "missing_values": int(df.isnull().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum())
    },
    "descriptive_statistics": df.describe().to_dict(),
    "correlations": df.corr(numeric_only=True).to_dict(),
    "regression": {
        "dependent_variable": "income",
        "independent_variables": ["age", "experience"],
        "coefficients": model.params.to_dict(),
        "p_values": model.pvalues.to_dict(),
        "r_squared": float(model.rsquared),
        "adjusted_r_squared": float(model.rsquared_adj),
        "f_statistic": float(model.fvalue),
        "f_p_value": float(model.f_pvalue)
    },
    "diagnostics": {
        "shapiro_p_value": float(shapiro_result.pvalue),
        "breusch_pagan_p_value": float(bp_result[1]),
        "reset_p_value": float(reset_result.pvalue),
        "cooks_threshold_4_over_n": threshold,
        "influential_observations": [
            {
                "observation": int(i + 1),
                "cooks_distance": float(value)
            }
            for i, value in enumerate(cooks)
            if value > threshold
        ]
    }
}

with open(
    "end_to_end_reference.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(reference, f, indent=4, ensure_ascii=False)

# ==================================================
# 4. SIAPKAN DATA MENTAH UNTUK QWEN
# ==================================================

raw_data = df.to_csv(index=False)

prompt = f"""
Kamu adalah asisten analis statistik profesional.

Analisis dataset CSV berikut dari awal.

DATASET:
{raw_data}

TUGAS ANALISIS:

1. Identifikasi jumlah observasi dan variabel.
2. Tentukan variabel yang paling masuk akal sebagai Y,
   X1, dan X2. Jelaskan alasannya.
3. Periksa missing values dan kemungkinan duplikasi.
4. Berikan statistik deskriptif setiap variabel:
   mean, median, standar deviasi, minimum, maksimum.
5. Analisis hubungan antarvariabel menggunakan korelasi.
6. Bangun model regresi linear berganda:
   income sebagai Y, age dan experience sebagai X.
7. Tuliskan persamaan regresi.
8. Interpretasikan setiap koefisien.
9. Interpretasikan R-squared dan signifikansi model.
10. Jelaskan keterbatasan analisis dan rekomendasi lanjutan.

ATURAN PENTING:

- Gunakan hanya data yang diberikan.
- Jangan mengarang angka.
- Tunjukkan angka hasil perhitungan.
- Bedakan korelasi dan kausalitas.
- Jangan menyebut R-squared sebagai akurasi prediksi.
- Jangan menyatakan bahwa p-value besar membuktikan
  suatu asumsi pasti terpenuhi.
- Jangan menghapus observasi tanpa alasan substantif.
- Jika tidak yakin dengan suatu angka, nyatakan demikian.
- Gunakan bahasa Indonesia yang jelas.
- Jangan mengklaim telah menjalankan Python atau software
  statistik lainnya.

Berikan laporan dengan struktur:
A. Ringkasan data
B. Pemeriksaan kualitas data
C. Statistik deskriptif
D. Analisis korelasi
E. Regresi linear berganda
F. Interpretasi dan keterbatasan
G. Kesimpulan
"""

# ==================================================
# 5. KIRIM KE QWEN LOKAL
# ==================================================

payload = {
    "model": MODEL,
    "messages": [
        {
            "role": "user",
            "content": prompt
        }
    ],
    "temperature": 0.1,
    "max_tokens": 3000
}

request = urllib.request.Request(
    URL,
    data=json.dumps(payload).encode("utf-8"),
    headers={"Content-Type": "application/json"},
    method="POST"
)

print("=" * 65)
print("END-TO-END STATISTICAL ANALYSIS")
print("=" * 65)

print(f"Dataset       : {CSV_FILE}")
print(f"Jumlah baris  : {len(df)}")
print(f"Model         : {MODEL}")
print("Server        : LM Studio lokal")
print("\nMengirim data mentah ke Qwen...")

with urllib.request.urlopen(request, timeout=300) as response:
    result = json.loads(response.read().decode("utf-8"))

answer = result["choices"][0]["message"]["content"]

# ==================================================
# 6. SIMPAN LAPORAN
# ==================================================

with open(
    "end_to_end_qwen_report.txt",
    "w",
    encoding="utf-8"
) as f:
    f.write(answer)

print("\n" + "=" * 65)
print("LAPORAN ANALISIS QWEN")
print("=" * 65)
print(answer)

print("\n" + "=" * 65)
print("FILE YANG BERHASIL DIBUAT")
print("=" * 65)
print("- end_to_end_qwen_report.txt")
print("- end_to_end_reference.json")

print("\nAnalisis selesai.")
