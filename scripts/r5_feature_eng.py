# Role 5: Feature Engineering and Train/Test Split
# Reads : data/clean/laptops_clean.csv
# Writes: data/model/X_train.csv, X_test.csv, y_train.csv, y_test.csv, laptops_encoded.csv,
#         feature_columns.json, app_options.json
# IMPORTANT: you are the ONLY person who splits the data. Do NOT scale features here
# (roles 6 and 8 scale inside their own pipelines).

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

# %% 1. Config and load
import os
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

TARGET = "price"
RARE_THRESHOLD = 0.01   # categories below 1% of rows become "Other"
TEST_SIZE = 0.2
SEED = 42
os.makedirs("data/model", exist_ok=True)

df = pd.read_csv("data/clean/laptops_clean.csv")
print("Loaded:", df.shape)

# Laptop names are for reference only (too unique to learn from): set them aside before training
names = df["model_name"] if "model_name" in df.columns else None
df = df.drop(columns=["model_name"], errors="ignore")

# %% 2. Extra features (add your own ideas here)
if {"ssd_gb", "hdd_gb"} <= set(df.columns):
    df["total_storage_gb"] = df["ssd_gb"] + df["hdd_gb"]
    df["has_ssd"] = (df["ssd_gb"] > 0).astype(int)
if {"res_width", "res_height"} <= set(df.columns):
    df["megapixels"] = (df["res_width"] * df["res_height"] / 1e6).round(2)

# %% 3. Group rare categories
cat_cols = df.select_dtypes(exclude="number").columns.tolist()
for c in cat_cols:
    freq = df[c].value_counts(normalize=True)
    rare = freq[freq < RARE_THRESHOLD].index
    if c == "cpu_family":   # keep every Apple chip (M1, M2, M3, Pro, Max) as its own option
        rare = [r for r in rare if not str(r).startswith("Apple M")]
    df[c] = df[c].where(~df[c].isin(rare), "Other")

# %% 4. Save the dropdown options for role 9's demo app
# Reference table (after grouping rare categories) so the demo app only offers real combinations
df.to_csv("data/model/app_reference.csv", index=False)
num_cols = [c for c in df.select_dtypes(include="number").columns if c != TARGET]
binary = [c for c in num_cols if set(df[c].dropna().unique()) <= {0, 1}]
options = {
    "numeric": {c: {"min": float(df[c].min()), "max": float(df[c].max()), "median": float(df[c].median())}
                for c in num_cols},
    "binary": binary,
    "categorical": {c: sorted(df[c].unique().tolist()) for c in cat_cols},
}
with open("data/model/app_options.json", "w") as f:
    json.dump(options, f, indent=2)

# %% 5. One-hot encode categoricals
X = pd.get_dummies(df.drop(columns=[TARGET]), columns=cat_cols, drop_first=True, dtype=int)
y = df[TARGET]
print("Encoded features:", X.shape[1])

# %% 6. Split (stratified on price bands so train and test have similar price ranges)
bands = pd.qcut(y, q=5, labels=False, duplicates="drop")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=SEED, stratify=bands
)
print("Train:", X_train.shape, "Test:", X_test.shape)

# %% 7. Save everything
if names is not None:
    names.loc[X_test.index].to_csv("data/model/names_test.csv", index=False)  # same row order as X_test.csv
X_train.to_csv("data/model/X_train.csv", index=False)
X_test.to_csv("data/model/X_test.csv", index=False)
y_train.to_csv("data/model/y_train.csv", index=False)
y_test.to_csv("data/model/y_test.csv", index=False)
pd.concat([X, y], axis=1).to_csv("data/model/laptops_encoded.csv", index=False)
with open("data/model/feature_columns.json", "w") as f:
    json.dump(X.columns.tolist(), f)

print("Saved to data/model/. Tell roles 6, 7, 8, 9 the files are ready.")
print("Document for the report: which features you created, how you encoded, why 80/20, why stratified.")
