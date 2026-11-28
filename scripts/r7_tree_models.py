# Role 7: Tree-Based Models (Random Forest, Gradient Boosting)
# Reads : data/model/*
# Writes: results/role7_results.csv, models/role7_best.joblib, figures/role7_*.png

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

# %% 1. Config and imports
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.model_selection import cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

for d in ("results", "models", "figures"):
    os.makedirs(d, exist_ok=True)

X_train = pd.read_csv("data/model/X_train.csv")
X_test = pd.read_csv("data/model/X_test.csv")
y_train = pd.read_csv("data/model/y_train.csv").squeeze()
y_test = pd.read_csv("data/model/y_test.csv").squeeze()
print("Train:", X_train.shape, "Test:", X_test.shape)

# %% 2. Helper
def evaluate(name, model, log_target):
    model.fit(X_train, np.log(y_train) if log_target else y_train)
    pred = model.predict(X_test)
    if log_target:
        pred = np.exp(pred)
    row = {"model": name, "log_target": log_target,
           "MAE": mean_absolute_error(y_test, pred),
           "RMSE": np.sqrt(mean_squared_error(y_test, pred)),
           "R2": r2_score(y_test, pred)}
    return row, pred, model

# %% 3. Train
candidates = {
    "Random Forest": lambda: RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1),
    "Gradient Boosting": lambda: GradientBoostingRegressor(n_estimators=300, learning_rate=0.05, max_depth=3, random_state=42),
    "HistGradientBoosting": lambda: HistGradientBoostingRegressor(random_state=42),
}

results, preds, fitted = [], {}, {}
for name, make in candidates.items():
    for use_log in (False, True):
        row, pred, m = evaluate(name, make(), use_log)
        results.append(row)
        preds[(name, use_log)], fitted[(name, use_log)] = pred, m

res = pd.DataFrame(results).sort_values("RMSE").reset_index(drop=True)
print(res.round(3).to_string(index=False))
res.to_csv("results/role7_results.csv", index=False)

# %% 4. Cross-validation on the best variant
best = res.iloc[0]
best_key = (best["model"], bool(best["log_target"]))
y_cv = np.log(y_train) if best_key[1] else y_train
cv = cross_val_score(candidates[best_key[0]](), X_train, y_cv, cv=5, scoring="r2")
print(f"\nBest: {best_key}. 5-fold CV R2: {cv.mean():.3f} +/- {cv.std():.3f}")

# %% 5. Save best model for role 9
joblib.dump({"name": f"{best_key[0]} (log={best_key[1]})", "model": fitted[best_key],
             "log_target": best_key[1]}, "models/role7_best.joblib")

# %% 6. Feature importance (top 15). HistGradientBoosting has none, so use the best Random Forest / Gradient Boosting
imp_rows = res[res["model"].isin(["Random Forest", "Gradient Boosting"])]
imp_key = (imp_rows.iloc[0]["model"], bool(imp_rows.iloc[0]["log_target"]))
imp = pd.Series(fitted[imp_key].feature_importances_, index=X_train.columns).sort_values().tail(15)
plt.figure(figsize=(7, 6))
imp.plot(kind="barh", color="seagreen")
plt.title(f"Top 15 feature importances: {imp_key[0]}")
plt.tight_layout()
plt.savefig("figures/role7_feature_importance.png", dpi=150)
plt.show()

# %% 7. Actual vs predicted
plt.figure(figsize=(6, 6))
plt.scatter(y_test, preds[best_key], alpha=0.5)
lims = [min(y_test.min(), preds[best_key].min()), max(y_test.max(), preds[best_key].max())]
plt.plot(lims, lims, "r--")
plt.xlabel("Actual price"); plt.ylabel("Predicted price")
plt.title(f"Actual vs Predicted: {best_key[0]}")
plt.tight_layout()
plt.savefig("figures/role7_actual_vs_pred.png", dpi=150)
plt.show()
