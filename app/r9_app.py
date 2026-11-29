# Demo app. Run from the project root:  streamlit run app/r9_app.py
# Needs: models/final_model.joblib (from the role 9 comparison script)
#        data/model/feature_columns.json and data/model/app_reference.csv (from role 5's script)
# Optional: copy streamlit_config.toml to .streamlit/config.toml in the project root for the matching theme.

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

st.set_page_config(page_title="Laptop price estimator", page_icon="💻", layout="wide")

# ---------- design: a shop price tag on a cool grey page ----------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,600;12..96,800&family=Public+Sans:wght@400;600&display=swap');
:root{--bg:#EEF1F4;--surface:#FFFFFF;--ink:#12202F;--tag:#F2C230;--slate:#5B6B7C;--line:#D3DAE2;--alert:#B3402E}
.stApp{background:var(--bg);color:var(--ink);font-family:'Public Sans',system-ui,sans-serif}
#MainMenu,footer{visibility:hidden}
header[data-testid="stHeader"]{background:transparent}
.block-container{max-width:1120px;padding-top:3rem;padding-bottom:4rem}
h1.hero{font-family:'Bricolage Grotesque',system-ui,sans-serif;font-weight:800;font-size:clamp(2.2rem,5vw,3.6rem);line-height:1.02;letter-spacing:-0.02em;margin:0 0 .6rem;padding:0;color:var(--ink)}
p.lede{font-size:1.1rem;line-height:1.5;color:var(--slate);max-width:34rem;margin:0 0 2.4rem}
h3.sec{font-family:'Bricolage Grotesque',system-ui,sans-serif;font-weight:600;font-size:1.3rem;margin:1.6rem 0 .8rem;padding:1.1rem 0 0;border-top:1px solid var(--line);color:var(--ink)}
h3.sec.first{border-top:0;padding-top:0;margin-top:0}
[data-testid="stWidgetLabel"] p{font-size:.95rem;font-weight:600;color:var(--ink)}
div[data-baseweb="select"]>div{background:var(--surface);border-color:var(--line);border-radius:8px;min-height:2.9rem}
.tagwrap{position:sticky;top:1.5rem}
.tag{position:relative;background:var(--tag);color:var(--ink);padding:2.4rem 2rem 1.9rem 2.6rem;clip-path:polygon(36px 0,100% 0,100% 100%,0 100%,0 36px)}
.tag::before{content:"";position:absolute;left:22px;top:22px;width:14px;height:14px;border-radius:50%;background:var(--bg)}
.tag .lab{font-weight:600;font-size:1rem;margin:0}
.tag .price{font-family:'Bricolage Grotesque',system-ui,sans-serif;font-weight:800;font-size:clamp(2.6rem,6vw,4.2rem);line-height:1;letter-spacing:-0.02em;margin:.5rem 0 .7rem}
.tag .usd{font-size:1.05rem;margin:0}
.fit{margin-top:1.6rem}
.fit .fithead{font-weight:600;font-size:1rem;margin:0 0 .8rem}
.track{position:relative;height:10px;background:var(--line);border-radius:5px;margin:0 0 .9rem}
.band{position:absolute;top:0;height:10px;background:var(--ink);border-radius:5px}
.mark{position:absolute;top:-6px;width:6px;height:22px;margin-left:-3px;border-radius:3px;background:var(--tag);box-shadow:0 0 0 2px var(--ink)}
.note{border-left:3px solid var(--alert);padding:.15rem 0 .15rem .9rem;margin:1.6rem 0 0;line-height:1.5}
.note.plain{border-left-color:var(--slate)}
.fine{font-size:.92rem;line-height:1.5;color:var(--slate);margin:0 0 .6rem}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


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

def section(title, first=False):
    st.markdown(f'<h3 class="sec{" first" if first else ""}">{title}</h3>', unsafe_allow_html=True)


# ---------- header ----------
st.markdown('<h1 class="hero">What should this laptop cost?</h1>'
            '<p class="lede">Choose the specs. The estimate updates as you go.</p>', unsafe_allow_html=True)

main, side = st.columns([1.4, 1], gap="large")

# ---------- inputs: every dropdown only offers combinations that exist in the data ----------
with main:
    section("The machine", first=True)
    c1, c2 = st.columns(2)
    brand = pick("Brand", cat_sorted(ref["brand"].unique()), "HP", container=c1)
    b = ref[ref["brand"] == brand]
    cpu_family = pick("Processor", cat_sorted(b["cpu_family"].unique()), most_common(b["cpu_family"]), container=c2)

    gpu_combos = [(g, int(d)) for g, d in b[["gpu_brand", "dedicated_gpu"]].drop_duplicates().itertuples(index=False)]
    gpu_combos = sorted(gpu_combos, key=lambda t: (t[1], t[0]))
    gpu_counts = b.groupby(["gpu_brand", "dedicated_gpu"]).size()
    default_gpu = (gpu_counts.idxmax()[0], int(gpu_counts.idxmax()[1]))   # most common real combination
    gpu_brand, dedicated = pick("Graphics", gpu_combos, default_gpu,
                                fmt=lambda t: f"{t[0]} ({'dedicated' if t[1] else 'integrated'})", container=c1)
    os_name = pick("Operating system", cat_sorted(b["os"].unique()), most_common(b["os"]), container=c2)

    section("Screen")
    c3, c4 = st.columns(2)
    screens = sorted(b["screen_inches"].unique())
    screen = pick("Size", screens, most_common(b["screen_inches"]), fmt=lambda v: f'{v:g}"', container=c3)
    res_pool = b[b["screen_inches"] == screen]
    res_pairs = sorted({(int(w), int(h)) for w, h in res_pool[["res_width", "res_height"]].itertuples(index=False)},
                       key=lambda t: t[0] * t[1])
    res_counts = res_pool.groupby(["res_width", "res_height"]).size()
    default_res = (int(res_counts.idxmax()[0]), int(res_counts.idxmax()[1]))   # most common real resolution
    res_w, res_h = pick("Resolution", res_pairs, default_res, fmt=lambda t: f"{t[0]} x {t[1]}", container=c4)
    touch = c3.checkbox("Touchscreen", value=False)

    section("Memory and storage")
    c5, c6 = st.columns(2)
    ram_opts = sorted({int(x) for x in b["ram_gb"].unique()})
    if len(ram_opts) < 3:
        ram_opts = sorted(set(ram_opts) | {4, 8, 16, 32})
    ram = pick("RAM", ram_opts, 16 if 16 in ram_opts else most_common(b["ram_gb"]), fmt=gb_label, container=c5)
    ssd_opts = sorted({int(x) for x in b["ssd_gb"].unique()})
    if len(ssd_opts) < 3:
        ssd_opts = sorted(set(ssd_opts) | {256, 512, 1000})
    ssd = pick("SSD", ssd_opts, 512 if 512 in ssd_opts else most_common(b["ssd_gb"]), fmt=gb_label, container=c6)
    hdd_opts = sorted({int(x) for x in b["hdd_gb"].unique()} | {0})
    hdd = pick("Extra storage (HDD or eMMC)", hdd_opts, 0, fmt=gb_label, container=c5)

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

# ---------- reliability: how many similar laptops stand behind this number ----------
sim = ref[(ref["brand"] == brand) & (ref["cpu_family"] == cpu_family) & (ref["ram_gb"] == ram)]
fit_html = ""
if len(sim) >= 5:
    q1, q3 = (float(x) for x in sim["price"].quantile([0.25, 0.75]))
    lo, hi = min(q1, pred) * 0.8, max(q3, pred) * 1.2
    at = lambda x: max(0.0, min(100.0, (x - lo) / (hi - lo) * 100))
    fit_html = (f'<div class="fit"><p class="fithead">{len(sim)} similar laptops in the data</p>'
                f'<div class="track"><div class="band" style="left:{at(q1):.1f}%;width:{at(q3) - at(q1):.1f}%"></div>'
                f'<div class="mark" style="left:{at(pred):.1f}%"></div></div>'
                f'<p class="fine">The dark band is where the middle half of laptops with the same brand, processor and RAM sit: '
                f'₦{q1:,.0f} to ₦{q3:,.0f}. The yellow marker is this estimate.</p></div>')
elif len(sim) == 0:
    fit_html = ('<p class="note">No laptop in the data has this brand, processor and RAM together. '
                'Treat this number as a rough guess.</p>')
else:
    fit_html = (f'<p class="note">Only {len(sim)} similar laptop{"s" if len(sim) > 1 else ""} in the data, '
                'so this estimate is less certain.</p>')

apple_html = ('<p class="note plain">The data only covers M-series MacBooks (M1 to M3 Max). '
              'Intel-based Macs are not included, so they can’t be estimated.</p>') if brand == "Apple" else ""

# ---------- the price tag ----------
with side:
    st.markdown(
        '<div class="tagwrap"><div class="tag"><p class="lab">Estimated price</p>'
        f'<p class="price">₦{pred:,.0f}</p>'
        f'<p class="usd">About ${pred / NGN_PER_USD:,.0f} at ₦{NGN_PER_USD:,.0f} to the dollar</p></div>'
        f'{fit_html}{apple_html}</div>', unsafe_allow_html=True)

    st.markdown('<p class="fine" style="margin-top:1.6rem">Learned from a 2023 to 2024 snapshot of Indian laptop listings, '
                'converted to naira. It shows what these specs listed for there, not what a Nigerian shop will charge. '
                'Used laptops cost less.</p>', unsafe_allow_html=True)

    with st.expander("Worked out from your choices"):
        st.markdown(f"Pixel density: **{numeric['ppi']} PPI**  \n"
                    f"Total storage: **{gb_label(numeric['total_storage_gb'])}**  \n"
                    f"Megapixels: **{numeric['megapixels']}**  \n"
                    f"Processor maker: **{cpu_brand}**")
    st.markdown(f'<p class="fine">Model: {art["name"]}</p>', unsafe_allow_html=True)
