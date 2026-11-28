# Role 6: Baseline models for the Used Laptop Price Estimator
# Works in VS Code, Jupyter, or Google Colab (each "# %%" is a cell).
# Install: pip install pandas numpy scikit-learn matplotlib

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

# %% 1. Config: edit these to match role 5's files
TARGET = "price"                 # name of the price column
DATA_FILE = "data/model/laptops_encoded.csv"  # only used if role 5's split files are missing

# If role 5 shares a ready-made split, set these and they will be used instead.
X_TRAIN, X_TEST = "data/model/X_train.csv", "data/model/X_test.csv"
Y_TRAIN, Y_TEST = "data/model/y_train.csv", "data/model/y_test.csv"

# %% 2. Imports
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

for d in ("results", "models", "figures"):
    os.makedirs(d, exist_ok=True)

# %% 3. Load data (use role 5's split whenever possible)
if all(os.path.exists(f) for f in [X_TRAIN, X_TEST, Y_TRAIN, Y_TEST]):
    X_train = pd.read_csv(X_TRAIN)
    X_test = pd.read_csv(X_TEST)
    y_train = pd.read_csv(Y_TRAIN).squeeze()
    y_test = pd.read_csv(Y_TEST).squeeze()
    print("Using role 5's train/test split.")
else:
    # Fallback for testing only. Do NOT report results from this split.
    df = pd.read_csv(DATA_FILE)
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print("WARNING: using my own split. Switch to role 5's split before reporting.")

print("Train:", X_train.shape, "Test:", X_test.shape)

# %% 4. Helper: train, predict, evaluate
def evaluate(name, model, log_target=False):
    """Fit model, return metrics in the ORIGINAL price units."""
    y_fit = np.log(y_train) if log_target else y_train
    model.fit(X_train, y_fit)
    pred = model.predict(X_test)
    if log_target:
        pred = np.exp(pred)
    return {
        "model": name,
        "log_target": log_target,
        "MAE": mean_absolute_error(y_test, pred),
        "RMSE": np.sqrt(mean_squared_error(y_test, pred)),
        "R2": r2_score(y_test, pred),
    }, pred, model

# %% 5. Train all baseline variants
candidates = {
    "Linear Regression": lambda: make_pipeline(StandardScaler(), LinearRegression()),
    "Ridge (alpha=1)": lambda: make_pipeline(StandardScaler(), Ridge(alpha=1)),
    "Ridge (alpha=10)": lambda: make_pipeline(StandardScaler(), Ridge(alpha=10)),
    "Lasso (alpha=0.01)": lambda: make_pipeline(StandardScaler(), Lasso(alpha=0.01, max_iter=10000)),
    "Lasso (alpha=0.1)": lambda: make_pipeline(StandardScaler(), Lasso(alpha=0.1, max_iter=10000)),
}

results, preds, models = [], {}, {}
for name, make in candidates.items():
    for use_log in (False, True):
        row, pred, fitted = evaluate(name, make(), log_target=use_log)
        results.append(row)
        key = f"{name} | log={use_log}"
        preds[key], models[key] = pred, fitted

results_df = pd.DataFrame(results).sort_values("RMSE").reset_index(drop=True)
print(results_df.round(3).to_string(index=False))

# %% 6. Save results table (send this to role 9)
results_df.to_csv("results/role6_results.csv", index=False)
best = results_df.iloc[0]
best_key = f"{best['model']} | log={best['log_target']}"
print("\nBest variant:", best_key)

# %% 7. Cross-validation on the best variant (more reliable than one split)
from sklearn.model_selection import cross_val_score

best_model = candidates[best["model"]]()
y_cv = np.log(y_train) if best["log_target"] else y_train
cv_r2 = cross_val_score(best_model, X_train, y_cv, cv=5, scoring="r2")
print(f"5-fold CV R2 (train set): {cv_r2.mean():.3f} +/- {cv_r2.std():.3f}")

# %% 8. Plot: actual vs predicted
plt.figure(figsize=(6, 6))
plt.scatter(y_test, preds[best_key], alpha=0.5)
lims = [min(y_test.min(), preds[best_key].min()), max(y_test.max(), preds[best_key].max())]
plt.plot(lims, lims, "r--", label="Perfect prediction")
plt.xlabel("Actual price")
plt.ylabel("Predicted price")
plt.title(f"Actual vs Predicted: {best_key}")
plt.legend()
plt.tight_layout()
plt.savefig("figures/role6_actual_vs_pred.png", dpi=150)
plt.show()

# %% 9. Plot: top coefficients (what pushes price up or down)
# Coefficients are on standardized features, so sizes are comparable.
final = models[best_key]
coefs = pd.Series(final[-1].coef_, index=X_train.columns)
top = coefs.reindex(coefs.abs().sort_values(ascending=False).head(15).index)

plt.figure(figsize=(7, 6))
top.sort_values().plot(kind="barh", color=["tomato" if c < 0 else "seagreen" for c in top.sort_values()])
plt.title("Top 15 features by coefficient size")
plt.xlabel("Coefficient (standardized)")
plt.tight_layout()
plt.savefig("figures/role6_coefficients.png", dpi=150)
plt.show()

if best["log_target"]:
    print("Note: the model predicts log(price), so a coefficient is roughly a "
          "percentage change in price per 1 std-dev increase in that feature.")

# %% 10. Residual check (is the linear assumption holding?)
resid = y_test - preds[best_key]
plt.figure(figsize=(6, 4))
plt.scatter(preds[best_key], resid, alpha=0.5)
plt.axhline(0, color="r", linestyle="--")
plt.xlabel("Predicted price")
plt.ylabel("Residual (actual - predicted)")
plt.title("Residuals")
plt.tight_layout()
plt.savefig("figures/role6_residuals.png", dpi=150)
plt.show()

# %% 11. Save the best model for role 9
joblib.dump({"name": f"{best['model']} (log={bool(best['log_target'])})",
             "model": models[best_key], "log_target": bool(best["log_target"])},
            "models/role6_best.joblib")
print("Saved models/role6_best.joblib")
