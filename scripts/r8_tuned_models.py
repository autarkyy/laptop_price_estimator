# Role 8: KNN and SVR, plus Hyperparameter Tuning and Cross-Validation
# Reads : data/model/*
# Writes: results/role8_results.csv, results/role8_best_params.json,
#         models/role8_best.joblib, figures/role8_*.png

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
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

for d in ("results", "models", "figures"):
    os.makedirs(d, exist_ok=True)

X_train = pd.read_csv("data/model/X_train.csv")
X_test = pd.read_csv("data/model/X_test.csv")
y_train = pd.read_csv("data/model/y_train.csv").squeeze()
y_test = pd.read_csv("data/model/y_test.csv").squeeze()

# %% 2. Models. TransformedTargetRegressor trains on log(price) and returns real prices.
def logged(pipe):
    return TransformedTargetRegressor(regressor=pipe, func=np.log, inverse_func=np.exp)

def score(name, tuned, model):
    pred = model.predict(X_test)   # already in original price units
    return {"model": name, "tuned": tuned, "log_target": True,
            "MAE": mean_absolute_error(y_test, pred),
            "RMSE": np.sqrt(mean_squared_error(y_test, pred)),
            "R2": r2_score(y_test, pred)}

models = {
    "KNN": (logged(Pipeline([("scale", StandardScaler()), ("knn", KNeighborsRegressor())])),
            {"regressor__knn__n_neighbors": [2, 3, 4, 5, 7, 9, 15],
             "regressor__knn__weights": ["uniform", "distance"],
             "regressor__knn__p": [1, 2]}),
    "SVR": (logged(Pipeline([("scale", StandardScaler()), ("svr", SVR())])),
            {"regressor__svr__C": [0.1, 0.3, 1, 3, 10, 100],
             "regressor__svr__gamma": ["scale", 0.001, 0.003, 0.01, 0.03, 0.1],
             "regressor__svr__epsilon": [0.01, 0.1]}),
}

# %% 3. Untuned baseline, then grid search with 5-fold CV
cv = KFold(n_splits=5, shuffle=True, random_state=42)
results, best_params, searches = [], {}, {}

for name, (est, grid) in models.items():
    est.fit(X_train, y_train)
    results.append(score(name, False, est))

    gs = GridSearchCV(est, grid, cv=cv, scoring="neg_root_mean_squared_error", n_jobs=-1)
    gs.fit(X_train, y_train)
    searches[name] = gs
    best_params[name] = gs.best_params_
    results.append(score(name, True, gs.best_estimator_))
    print(f"{name}: best params {gs.best_params_}, CV RMSE {-gs.best_score_:.2f}")

res = pd.DataFrame(results).sort_values("RMSE").reset_index(drop=True)
print("\n", res.round(3).to_string(index=False))
res.to_csv("results/role8_results.csv", index=False)
with open("results/role8_best_params.json", "w") as f:
    json.dump(best_params, f, indent=2, default=str)

# %% 4. Save best tuned model for role 9 (log handled inside the model, so log_target=False here)
tuned = res[res["tuned"]].iloc[0]
joblib.dump({"name": f"{tuned['model']} (tuned)", "model": searches[tuned["model"]].best_estimator_,
             "log_target": False}, "models/role8_best.joblib")

# %% 5. Before vs after tuning
pivot = res.pivot(index="model", columns="tuned", values="RMSE")
pivot.columns = ["Untuned", "Tuned"]
pivot.plot(kind="bar", figsize=(6, 4), color=["lightgray", "seagreen"])
plt.ylabel("Test RMSE (lower is better)")
plt.title("Effect of hyperparameter tuning")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("figures/role8_tuning_effect.png", dpi=150)
plt.show()

# %% 6. Top 5 parameter combinations (for the report)
for name, gs in searches.items():
    top = pd.DataFrame(gs.cv_results_).sort_values("rank_test_score").head(5)
    print(f"\n{name}: top 5 settings")
    print(top[["params", "mean_test_score", "std_test_score"]].to_string(index=False))
