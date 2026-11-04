import pandas as pd
import statsmodels.api as sm

df = pd.read_csv("multiple_linear_regression_dataset.csv")

scenarios = {
    "Model penuh": [],
    "Tanpa observasi 11": [11],
    "Tanpa observasi 17": [17],
    "Tanpa observasi 11 dan 17": [11, 17]
}

for name, excluded in scenarios.items():
    data = df.drop(index=[i - 1 for i in excluded])

    X = sm.add_constant(data[["age", "experience"]])
    y = data["income"]

    model = sm.OLS(y, X).fit()

    print("\n" + "=" * 65)
    print(name)
    print("=" * 65)

    results = pd.DataFrame({
        "Koefisien": model.params,
        "Std_Error": model.bse,
        "t_statistic": model.tvalues,
        "p_value": model.pvalues
    })

    print(results.to_string(float_format=lambda x: f"{x:.6f}"))
    print(f"\nJumlah observasi : {int(model.nobs)}")
    print(f"R-squared        : {model.rsquared:.6f}")
    print(f"Adjusted R²      : {model.rsquared_adj:.6f}")
    print(f"F-statistic      : {model.fvalue:.6f}")
    print(f"Prob (F-stat)    : {model.f_pvalue:.8g}")
