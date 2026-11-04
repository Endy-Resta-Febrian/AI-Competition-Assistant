import pandas as pd
import statsmodels.api as sm
import json
import urllib.request
from scipy.stats import shapiro
from statsmodels.stats.diagnostic import linear_reset
from statsmodels.stats.outliers_influence import OLSInfluence

df = pd.read_csv("multiple_linear_regression_dataset.csv")

def fit_model(data):
    X = sm.add_constant(data[["age", "experience"]])
    return sm.OLS(data["income"], X).fit()

# Model penuh
full = fit_model(df)
influence = OLSInfluence(full)
cooks = influence.cooks_distance[0]

# Observasi yang melewati batas referensi 4/n
threshold = 4 / len(df)
flagged = [int(i + 1) for i, value in enumerate(cooks) if value > threshold]

# Sensitivity analysis: bukan rekomendasi menghapus data
sensitivity = {}

for name, excluded in {
    "Model penuh": [],
    "Tanpa observasi 11": [11],
    "Tanpa observasi 17": [17],
    "Tanpa observasi 11 dan 17": [11, 17]
}.items():
    subset = df.drop(index=[i - 1 for i in excluded])
    model = fit_model(subset)

    sensitivity[name] = {
        "n": int(model.nobs),
        "const": float(model.params["const"]),
        "age": float(model.params["age"]),
        "experience": float(model.params["experience"]),
        "R_squared": float(model.rsquared)
    }

shapiro_result = shapiro(full.resid)
reset_result = linear_reset(full, power=2, use_f=True)

diagnostics = {
    "n": len(df),
    "Shapiro_Wilk_p": float(shapiro_result.pvalue),
    "RESET_p": float(reset_result.pvalue),
    "Cook_threshold_4_over_n": threshold,
    "Flagged_observations": flagged,
    "Flagged_rows": df.iloc[[i - 1 for i in flagged]].to_dict(orient="records"),
    "Sensitivity_analysis": sensitivity
}

print("=== DATA PEMERIKSAAN ===")
print(json.dumps(diagnostics, indent=4))

prompt = f"""
Kamu adalah auditor analisis statistik.

Evaluasi hasil diagnostik regresi berikut:
{json.dumps(diagnostics, indent=4)}

Jawab:
1. Interpretasikan Shapiro-Wilk dan RESET.
2. Jelaskan arti Cook's Distance observasi yang melewati 4/n.
3. Apakah observasi tersebut otomatis harus dihapus? Jelaskan.
4. Bandingkan koefisien model penuh dan model sensitivitas.
5. Apakah arah dan besarnya koefisien berubah secara berarti?
6. Apakah kesimpulan statistik sensitif terhadap observasi tersebut?
7. Berikan rekomendasi pemeriksaan lanjutan.

Aturan:
- Gunakan angka yang tersedia.
- Jangan mengarang hasil.
- Batas 4/n adalah aturan praktis, bukan batas mutlak.
- Jangan menyarankan penghapusan observasi tanpa alasan substantif.
- Perubahan koefisien tidak otomatis membuktikan adanya kesalahan data.
- Ingat bahwa ukuran sampel kecil.
"""

payload = {
    "model": "qwen2.5-coder-7b-instruct",
    "messages": [{"role": "user", "content": prompt}],
    "temperature": 0.1,
    "max_tokens": 1800
}

request = urllib.request.Request(
    "http://localhost:1235/v1/chat/completions",
    data=json.dumps(payload).encode("utf-8"),
    headers={"Content-Type": "application/json"},
    method="POST"
)

print("\nMengirim hasil diagnostik ke Qwen...")

with urllib.request.urlopen(request, timeout=300) as response:
    result = json.loads(response.read().decode("utf-8"))

print("\n=== AUDIT DIAGNOSTIK OLEH QWEN ===\n")
print(result["choices"][0]["message"]["content"])
