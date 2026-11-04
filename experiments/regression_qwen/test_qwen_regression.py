import pandas as pd
import statsmodels.api as sm
import json
import urllib.request
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.diagnostic import het_breuschpagan

# 1. Baca dataset
df = pd.read_csv("multiple_linear_regression_dataset.csv")

X = df[["age", "experience"]]
y = df["income"]

# 2. Regresi linear berganda
X_sm = sm.add_constant(X)
model = sm.OLS(y, X_sm).fit()

# 3. VIF
vif = pd.DataFrame({
    "Variabel": X_sm.columns[1:],
    "VIF": [
        variance_inflation_factor(X_sm.values, i)
        for i in range(1, X_sm.shape[1])
    ]
})

# 4. Breusch-Pagan
bp = het_breuschpagan(model.resid, model.model.exog)

# 5. Susun hasil statistik aktual
results = {
    "Jumlah observasi": int(model.nobs),
    "Koefisien": model.params.to_dict(),
    "P-value": model.pvalues.to_dict(),
    "R-squared": float(model.rsquared),
    "Adjusted R-squared": float(model.rsquared_adj),
    "F-statistic": float(model.fvalue),
    "Prob (F-statistic)": float(model.f_pvalue),
    "VIF": vif.to_dict(orient="records"),
    "Breusch-Pagan LM": float(bp[0]),
    "Breusch-Pagan p-value": float(bp[1])
}

print("=== HASIL PERHITUNGAN STATSMODELS ===")
print(json.dumps(results, indent=4))

# 6. Kirim hasil aktual ke Qwen
prompt = f"""
Kamu adalah analis statistik.

Interpretasikan hasil regresi linear berganda berikut:

{json.dumps(results, indent=4)}

Tugas:
1. Tuliskan persamaan regresi.
2. Interpretasikan setiap koefisien.
3. Interpretasikan R-squared dan Adjusted R-squared.
4. Jelaskan hasil uji t menggunakan alpha 0.05.
5. Jelaskan hasil uji F menggunakan alpha 0.05.
6. Evaluasi multikolinearitas berdasarkan VIF.
7. Interpretasikan uji Breusch-Pagan.
8. Berikan kesimpulan dan keterbatasan analisis.

Aturan:
- Gunakan angka yang diberikan, jangan mengubahnya.
- Jangan mengarang hasil pengujian.
- p-value < 0.05 berarti signifikan pada taraf 5%.
- p-value >= 0.05 berarti belum cukup bukti untuk menyatakan signifikan.
- Jangan menyimpulkan sebab-akibat hanya dari regresi.
- Jelaskan keterbatasan ukuran sampel 20 observasi.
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

print("\nMengirim hasil regresi ke Qwen...")

with urllib.request.urlopen(request, timeout=300) as response:
    answer = json.loads(response.read().decode("utf-8"))

print("\n=== INTERPRETASI QWEN ===\n")
print(answer["choices"][0]["message"]["content"])
