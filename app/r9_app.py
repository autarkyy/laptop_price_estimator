# Role 9 (part 2): Demo app.  Run from the project root:  streamlit run app/r9_app.py
# Needs: models/final_model.joblib (from the role 9 comparison script)
#        data/model/feature_columns.json and data/model/app_reference.csv (from role 5's script)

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

import json
import numpy as np
import pandas as pd
import joblib
import streamlit as st

NGN_PER_USD = 1363.23   # official rate, 18 Nov 2026. Update on the day you present.

st.set_page_config(page_title="Laptop Price Estimator", page_icon="💻")


@st.cache_resource
def load_assets():
    art = joblib.load("models/final_model.joblib")
    columns = json.load(open("data/model/feature_columns.json"))
    ref = pd.read_csv("data/model/app_reference.csv")
    return art, columns, ref


art, columns, ref = load_assets()

# Guard: the saved model must have been trained on exactly the features in feature_columns.json
trained_on = getattr(art["model"], "feature_names_in_", None)
if trained_on is not None and list(trained_on) != list(columns):
    st.error("The saved model is out of date: it was trained on different features than the current data. "
             "Retrain it by running r5_feature_eng.py, r6, r7, r8 and then r9_compare_and_error_analysis.py, "
             "then restart this app.")
    st.stop()


# ---------- helpers ----------
def cat_sorted(values):
    return sorted(values, key=lambda v: (str(v) == "Other", str(v)))

def most_common(series):
    return series.mode().iloc[0]

def gb_label(v):
    v = int(v)
    if v == 0:
        return "None"
    return f"{v} GB" if v < 1000 else f"{v / 1000:g} TB"

def pick(label, options, default=None, fmt=str, container=st):
    options = list(options)
    idx = options.index(default) if default in options else 0
    return container.selectbox(label, options, index=idx, format_func=fmt)


# ---------- inputs: every dropdown only offers combinations that exist in the data ----------
st.title("💻 Laptop Price Estimator")
st.write("Choose the specs. Options update to match what really exists for the brand you pick.")

left, right = st.columns(2)

brand = pick("Brand", cat_sorted(ref["brand"].unique()), "HP", container=left)
b = ref[ref["brand"] == brand]

cpu_family = pick("Processor", cat_sorted(b["cpu_family"].unique()), most_common(b["cpu_family"]), container=right)

gpu_combos = [(g, int(d)) for g, d in b[["gpu_brand", "dedicated_gpu"]].drop_duplicates().itertuples(index=False)]
gpu_combos = sorted(gpu_combos, key=lambda t: (t[1], t[0]))
gpu_counts = b.groupby(["gpu_brand", "dedicated_gpu"]).size()
default_gpu = (gpu_counts.idxmax()[0], int(gpu_counts.idxmax()[1]))   # most common real combination
gpu_brand, dedicated = pick("Graphics", gpu_combos, default_gpu,
                            fmt=lambda t: f"{t[0]} ({'dedicated' if t[1] else 'integrated'})", container=left)

os_name = pick("Operating system", cat_sorted(b["os"].unique()), most_common(b["os"]), container=right)

screens = sorted(b["screen_inches"].unique())
screen = pick("Screen size", screens, most_common(b["screen_inches"]), fmt=lambda v: f'{v:g}"', container=left)

res_pool = b[b["screen_inches"] == screen]
res_pairs = sorted({(int(w), int(h)) for w, h in res_pool[["res_width", "res_height"]].itertuples(index=False)},
                   key=lambda t: t[0] * t[1])
res_counts = res_pool.groupby(["res_width", "res_height"]).size()
default_res = (int(res_counts.idxmax()[0]), int(res_counts.idxmax()[1]))   # most common real resolution
res_w, res_h = pick("Screen resolution", res_pairs, default_res, fmt=lambda t: f"{t[0]} x {t[1]}", container=right)

ram_opts = sorted({int(x) for x in b["ram_gb"].unique()})
if len(ram_opts) < 3:
    ram_opts = sorted(set(ram_opts) | {4, 8, 16, 32})
ram = pick("RAM", ram_opts, 16 if 16 in ram_opts else most_common(b["ram_gb"]), fmt=gb_label, container=left)

ssd_opts = sorted({int(x) for x in b["ssd_gb"].unique()})
if len(ssd_opts) < 3:
    ssd_opts = sorted(set(ssd_opts) | {256, 512, 1000})
ssd = pick("SSD storage", ssd_opts, 512 if 512 in ssd_opts else most_common(b["ssd_gb"]), fmt=gb_label, container=right)

hdd_opts = sorted({int(x) for x in b["hdd_gb"].unique()} | {0})
hdd = pick("Extra storage (HDD / eMMC)", hdd_opts, 0, fmt=gb_label, container=left)

touch = right.checkbox("Touchscreen", value=False)

# ---------- derived specs (computed, not typed, so they can never contradict the other inputs) ----------
cpu_brand = most_common(ref.loc[ref["cpu_family"] == cpu_family, "cpu_brand"])
numeric = {
    "ram_gb": ram, "ssd_gb": ssd, "hdd_gb": hdd,
    "screen_inches": screen, "res_width": res_w, "res_height": res_h,
    "ppi": round(float(np.sqrt(res_w ** 2 + res_h ** 2) / screen), 1),
    "touchscreen": int(touch), "dedicated_gpu": dedicated,
    "total_storage_gb": ssd + hdd, "has_ssd": int(ssd > 0),
    "megapixels": round(res_w * res_h / 1e6, 2),
}
categorical = {"brand": brand, "cpu_brand": cpu_brand, "cpu_family": cpu_family,
               "gpu_brand": gpu_brand, "os": os_name}

# ---------- predict ----------
row = pd.DataFrame(0.0, index=[0], columns=columns)
for name, value in numeric.items():
    if name in row.columns:
        row[name] = float(value)
for name, value in categorical.items():
    key = f"{name}_{value}"
    if key in row.columns:       # the reference category has no column: all zeros means "this one"
        row[key] = 1.0

pred = float(art["model"].predict(row)[0])
if art["log_target"]:
    pred = float(np.exp(pred))
pred = max(pred, 0.0)

if brand == "Apple":
    st.caption("Apple data covers M-series MacBooks only (M1 to M3 Max). Intel-based Macs are not in the data, so they cannot be estimated.")

st.divider()
st.metric("Estimated price", f"₦{pred:,.0f}")
st.caption(f"About ${pred / NGN_PER_USD:,.0f} at ₦{NGN_PER_USD:,.0f} per $1 (official rate, 18 Nov 2026).")

# ---------- reliability check ----------
sim = ref[(ref["brand"] == brand) & (ref["cpu_family"] == cpu_family) & (ref["ram_gb"] == ram)]
if len(sim) >= 5:
    lo, hi = sim["price"].quantile([0.25, 0.75])
    st.info(f"{len(sim)} similar laptops in the data (same brand, processor and RAM) cost between "
            f"₦{lo:,.0f} and ₦{hi:,.0f}.")
elif len(sim) == 0:
    st.warning("No laptop in the data matches this brand, processor and RAM together, so treat this estimate as rough.")
else:
    st.info(f"Only {len(sim)} similar laptops in the data, so the estimate is less certain.")

with st.expander("Specs the model sees"):
    st.write(f"Pixel density: {numeric['ppi']} PPI · Total storage: {gb_label(numeric['total_storage_gb'])} · "
             f"Megapixels: {numeric['megapixels']} · CPU brand: {cpu_brand}")

st.caption(f"Model: {art['name']}. Trained on 2023+ new-laptop listings, so actual used prices will be lower. "
           "This is an estimate, not a guaranteed market price.")
