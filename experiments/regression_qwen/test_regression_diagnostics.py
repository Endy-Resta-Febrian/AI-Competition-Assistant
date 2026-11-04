import pandas as pd
import statsmodels.api as sm
from scipy.stats import shapiro
from statsmodels.stats.diagnostic import linear_reset
from statsmodels.stats.outliers_influence import OLSInfluence

df = pd.read_csv("multiple_linear_regression_dataset.csv")

X = sm.add_constant(df[["age", "experience"]])
y = df["income"]

model = sm.OLS(y, X).fit()
influence = OLSInfluence(model)

# Normalitas residual
shapiro_stat, shapiro_p = shapiro(model.resid)

# Pemeriksaan spesifikasi/linearitas tambahan
reset = linear_reset(model, power=2, use_f=True)

# Cook's Distance
cooks_d = influence.cooks_distance[0]

print("=== DIAGNOSTIK REGRESI ===")
print(f"Shapiro-Wilk statistic : {shapiro_stat:.6f}")
print(f"Shapiro-Wilk p-value   : {shapiro_p:.6f}")
print(f"RESET statistic        : {float(reset.fvalue):.6f}")
print(f"RESET p-value          : {float(reset.pvalue):.6f}")

print("\n=== COOK'S DISTANCE ===")
print(pd.DataFrame({
    "Observasi": range(1, len(df) + 1),
    "Cooks_Distance": cooks_d
}).to_string(index=False))

print("\nBatas referensi Cook's Distance:", 4 / len(df))
