# Role 9 (part 1): Compare all models and run error analysis
# Reads : results/role*_results.csv, models/role*_best.joblib, data/model/*
# Writes: results/final_comparison.csv, models/final_model.joblib, figures/final_*.png

# Make paths work from any folder: jump to the project root (the folder that contains data/)
try:
    import os as _os
    from pathlib import Path as _Path
    _here = _Path(__file__).resolve().parent
    for _p in [_here, *_here.parents]:
        if (_p / "data").is_dir():
            _os.chdir(_p)
            break
except NameError:   # running in Colab/Jupyter: stay in the current folder
    pass

# %% 1. Imports and data
import os
import glob
import shutil
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

for d in ("results", "models", "figures"):
    os.makedirs(d, exist_ok=True)

X_test = pd.read_csv("data/model/X_test.csv")
y_test = pd.read_csv("data/model/y_test.csv").squeeze()

# %% 2. Combine every role's results table
frames = []
for path in sorted(glob.glob("results/role*_results.csv")):
    df = pd.read_csv(path)
    df.insert(0, "role", os.path.basename(path).split("_")[0])
    frames.append(df)
allres = pd.concat(frames, ignore_index=True).sort_values("RMSE").reset_index(drop=True)
allres.to_csv("results/final_comparison.csv", index=False)
print(allres.round(3).to_string(index=False))

# %% 3. Chart the best variant of each model
best_each = allres.sort_values("RMSE").groupby("model", as_index=False).first().sort_values("RMSE")
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].barh(best_each["model"], best_each["RMSE"], color="steelblue")
ax[0].set_title("Test RMSE (lower is better)")
ax[0].invert_yaxis()
ax[1].barh(best_each["model"], best_each["R2"], color="seagreen")
ax[1].set_title("Test R2 (higher is better)")
ax[1].invert_yaxis()
plt.tight_layout()
plt.savefig("figures/final_model_comparison.png", dpi=150)
plt.show()

# %% 4. Re-score every saved model on the same test set (confirms the tables are honest)
def predict(art, X):
    p = art["model"].predict(X)
    return np.exp(p) if art["log_target"] else p

arts, rows = {}, []
for path in sorted(glob.glob("models/role*_best.joblib")):
    art = joblib.load(path)
    p = predict(art, X_test)
    arts[path] = (art, p)
    rows.append({"file": os.path.basename(path), "model": art["name"],
                 "MAE": mean_absolute_error(y_test, p),
                 "RMSE": np.sqrt(mean_squared_error(y_test, p)),
                 "R2": r2_score(y_test, p)})
check = pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)
print("\nRe-scored saved models:\n", check.round(3).to_string(index=False))

# %% 5. Pick the winner and keep it as the final model for the demo app
winner_file = "models/" + check.iloc[0]["file"]
shutil.copy(winner_file, "models/final_model.joblib")
art, pred = arts[winner_file]
print("\nFinal model:", art["name"])

# %% 6. Error analysis on the winner
err = pd.DataFrame({"actual": y_test.values, "predicted": pred})
err["error"] = err["actual"] - err["predicted"]
err["abs_pct_error"] = (err["error"].abs() / err["actual"] * 100).round(1)
print(f"\nMedian absolute % error: {err['abs_pct_error'].median():.1f}%")
print(f"Share of predictions within 10%: {(err['abs_pct_error'] <= 10).mean() * 100:.0f}%")
print(f"Share of predictions within 20%: {(err['abs_pct_error'] <= 20).mean() * 100:.0f}%")

# Which price range is hardest?
err["price_band"] = pd.qcut(err["actual"], q=4, labels=["Cheapest 25%", "Lower mid", "Upper mid", "Priciest 25%"])
print("\nError by price band:\n", err.groupby("price_band", observed=True)["abs_pct_error"].median().round(1))

# Biggest misses with their features
if os.path.exists("data/model/names_test.csv"):
    err.insert(0, "laptop", pd.read_csv("data/model/names_test.csv").squeeze().values)
worst = err.sort_values("abs_pct_error", ascending=False).head(10)
print("\n10 worst predictions:\n", pd.concat([worst, X_test.loc[worst.index]], axis=1).round(2).to_string())

# %% 7. Plots for the report
plt.figure(figsize=(6, 6))
plt.scatter(err["actual"], err["predicted"], alpha=0.5)
lims = [err[["actual", "predicted"]].min().min(), err[["actual", "predicted"]].max().max()]
plt.plot(lims, lims, "r--")
plt.xlabel("Actual price"); plt.ylabel("Predicted price")
plt.title(f"Final model: {art['name']}")
plt.tight_layout()
plt.savefig("figures/final_actual_vs_pred.png", dpi=150)
plt.show()

plt.figure(figsize=(6, 4))
plt.hist(err["error"], bins=40, color="steelblue")
plt.axvline(0, color="r", linestyle="--")
plt.xlabel("Error (actual - predicted)")
plt.title("Error distribution")
plt.tight_layout()
plt.savefig("figures/final_error_distribution.png", dpi=150)
plt.show()

# %% 8. Write your conclusions for role 10
print("""
TODO for the report:
1. Which model won and by how much over the baseline (role 6)?
2. Did the log transform help? Did tuning help?
3. Where does the model struggle (price band, brand, spec)?
4. Any sign of overfitting (compare train vs test, or CV vs test)?
""")
