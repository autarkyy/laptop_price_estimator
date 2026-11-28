# Laptop Price Estimator

A machine learning course project (Software Engineering || Group: 5, Babcock University, BU-COS 325).
It estimates the price of a laptop, in naira, from its specs: brand, processor, RAM, storage, screen, graphics and operating system.

## Read this first: what this project is and is not

**It is** a working demonstration of a regression pipeline: data cleaning, feature engineering, five model families compared fairly, error analysis and a small web app.

**It is not** a reliable tool for pricing a laptop in Nigeria today. Please read the limitations below before trusting any number it shows.

| Question | Honest answer |
|---|---|
| Does it predict *current* prices? | No. It learned from a single snapshot of listings that has no date column. From the hardware in it (12th/13th gen Intel, Ryzen 5000/7000, RTX 40-series, Apple M1 to M3 Max) the snapshot is probably from 2023 to 2024. Nothing adjusts for price changes since. |
| Are these Nigerian prices? | No. The listings are **Indian retail prices in rupees**. They were converted to naira at one exchange rate, so the numbers look like naira but carry Indian market pricing. |
| Does it estimate *used* prices? | No. The data is new-laptop listings. Used laptops will usually sell for less. |
| Does it know new hardware? | No. Anything released after the snapshot (for example M4 Macs, Core Ultra Series 2, RTX 50-series) is outside what it learned. |
| How accurate is it? | On held-out laptops from the same dataset, the typical error is about 13%. See Results. That is the best case, because real-world use adds the gaps above on top. |

## Data

**Main dataset: `laptop.csv`** (Indian laptop listings, prices in rupees).
- Source and download date: _[fill in: where the group obtained it]_. The file itself does not document its origin.
- 920 raw rows. After cleaning and removing duplicates: **877 laptops**.
- About 24 rows had values in the wrong columns (for example the operating system sitting in the warranty column). They were repaired by recognising each value's format. A few rows were dropped because the price or key specs could not be read.
- There is no date, condition or seller information.

**Second dataset: `laptop_data.csv`** (2017-18 Kaggle laptops). **Not used for the final model.** In testing, adding it did not help predictions on current laptops (the error got slightly worse), so the final model trains on `laptop.csv` only. Its prices were also originally euros multiplied by a fixed factor, so they do not reflect real prices of any year. The comparison is a result we can report; the combined file (`laptops_clean_combined.csv`) is kept for that experiment only.

**Currency conversion.**
- Rupees converted to naira at ₦14.61 per ₹1, built from ₹93.28 per $1 and ₦1,363.23 per $1 (the official rate, around 18-19 November 2026).
- The parallel-market rate at the time was about ₦1,440 to ₦1,460 per $1, roughly 6% higher than the official rate. We used the official one.
- Exchange rates move. The rates are set at the top of `scripts/combine_datasets.py`.

## Method

1. **Cleaning** (`combine_datasets.py`): turn text such as "16 GB DDR5 RAM" and "1 TB SSD" into numbers, repair shifted rows, remove duplicates, convert prices.
2. **Exploration** (`r4_eda.py`): price distributions, correlations, price by brand and spec.
3. **Feature engineering** (`r5_feature_eng.py`):
   - adds total storage, a has-SSD flag and megapixels;
   - groups categories below 1% of rows into "Other" (Apple chips are kept separate);
   - one-hot encodes categories, giving **46 features**;
   - makes one **80/20 train/test split** (701 / 176 laptops, fixed seed, stratified by price band). Every model uses this same split.
4. **Models**, each trained on raw price and on log(price):
   - Baseline (`r6`): Linear, Ridge and Lasso Regression.
   - Trees (`r7`): Random Forest, Gradient Boosting, HistGradientBoosting.
   - KNN and SVR with grid search and 5-fold cross-validation (`r8`).
5. **Comparison and error analysis** (`r9_compare_and_error_analysis.py`): rescore every saved model on the same test set, pick the one with the lowest RMSE and analyse its mistakes.
6. **App** (`app/r9_app.py`): a Streamlit form. Dropdowns only offer combinations that exist in the data, and derived values (pixel density, total storage) are computed rather than typed.

## Results

Test set: 176 laptops the models never saw. Errors are in naira. Rows are the best variant of each model.

| Model | Average error (MAE) | RMSE | R² |
|---|---|---|---|
| **Linear Regression (log price)** | ₦219,932 | 394,132 | **0.872** |
| SVR (tuned) | ₦206,509 | 411,914 | 0.860 |
| HistGradientBoosting | ₦238,216 | 438,147 | 0.842 |
| Gradient Boosting | ₦224,614 | 477,487 | 0.812 |
| KNN | ₦251,011 | 528,750 | 0.769 |
| Random Forest | ₦254,411 | 533,343 | 0.765 |

- **Final model: Linear Regression on log(price)**, chosen by lowest RMSE. 5-fold cross-validation on the training set gave R² 0.858 ± 0.027, consistent with the test score.
- Typical error is about **13%** of the price. About 37% of predictions land within 10% of the true price and about 69% within 20%.
- A simple linear model beating boosted trees is plausible here. The dataset is small (701 training rows) and price depends on specs in a fairly smooth, multiplicative way, which log(price) captures.
- The three best models are close. With only 176 test laptops, small ranking differences (for example Linear Regression vs tuned SVR) may not hold on different data. SVR actually has the lower average error.
- Tuning made KNN worse on the test set (R² 0.769 to 0.689) even though cross-validation preferred the tuned settings. That is a sign of how noisy a 176-row test set is.

## Known weaknesses

- **Where it fails most:** very cheap laptops (Chromebooks and no-name budget models) and premium business laptops. Several of the worst misses were off by 50% to 100%.
- **Apple is thin.** There are only 18 Apple laptops, all Apple Silicon: M1 (1), M2 (3), M3 (7), M3 Pro (4), M3 Max (3). Apple estimates are rough, and **Intel-based Macs are not in the data at all** and cannot be estimated.
- **Rare brands** (under 1% of rows each) are merged into "Other".
- **Features the model cannot see:** condition, age, battery health, seller, warranty and build quality all affect real prices and are absent.
- **Prices spread over a wide range** (about ₦117,000 to ₦8.8 million), and relative error is larger at the extremes.
- The model estimates what a laptop with these specs *listed for in India*, not what someone will actually pay.

## How to run

Requires Python 3.10+. From the project root:

```
pip install -r requirements.txt
python3 scripts/r5_feature_eng.py
python3 scripts/r6_baseline_model.py
python3 scripts/r7_tree_models.py
python3 scripts/r8_tuned_models.py
python3 scripts/r9_compare_and_error_analysis.py
streamlit run app/r9_app.py
```

- Run the scripts in this order. The last comparison script creates `models/final_model.joblib`, which the app loads. If you change the data or features, rerun the whole chain or the app will show an "out of date" message.
- Add `MPLBACKEND=Agg` before `python3` to stop chart windows from popping up.
- The first run of the cleaning script (`scripts/combine_datasets.py`) needs `laptop.csv` (and optionally `laptop_data.csv`) in `data/raw/sources/`.

## Folder structure

```
app/            Streamlit app
data/raw/       original files (not edited)
data/clean/     cleaned data: laptops_clean.csv is the one used for modelling
data/model/     train/test split, feature list, reference table for the app
scripts/        cleaning, EDA, feature engineering, models, comparison
models/         saved models (final_model.joblib is what the app uses)
results/        score tables for every model
figures/        charts for the report
report/         report and slides
```

## How it could be improved

1. Collect 30 to 50 current **Nigerian** listings (Jumia, Jiji or local retailers), compare them with the model's estimates, and add them to the training data or fit a correction factor.
2. Add a date to the data and retrain regularly.
3. Gather more Apple and rare-brand listings, including Intel Macs.
4. Use a larger test set or repeated cross-validation before claiming one model beats another.

## Team

| Role | Member |
|---|---|
| 1 Project lead | OGUNKOYA DAVID| |
| 2 Data collection | NOSIKE CHIOMA  | |
| 3 Data cleaning | OGUNBODEDE LATIFAH| |
| 4 EDA | OBI MAKUACHUKWU| |
| 5 Feature engineering | OBASI JAMES| |
| 6 Baseline models | OGBEDO JOSHUA| |
| 7 Tree-based models | DEMILADE| |
| 8 KNN, SVR and tuning | EREGARE OGHENEMARO| |
| 9 Evaluation and app | OSINACHI HILARY| 
| 10 Report and slides |OGUNJEMIYO OREOLUWA VIVIAN | 

## Acknowledgements and AI assistance

During writing and debugging the project code. The team is responsible for coding, understanding and crosschecking the results. AI was used where necessary to aid knowledge.  
