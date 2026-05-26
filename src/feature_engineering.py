# ============================================================
# PHASE 5: FEATURE ENGINEERING (UPDATED)
# File: src/feature_engineering.py
# Purpose: Transform clean data into ML-ready feature matrix
# Change log: Now encodes 'pricetype' as a feature column
#             alongside commodity and market.
# ============================================================

import pandas as pd
import numpy as np
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

# ── 0. Configuration ─────────────────────────────────────────
CLEAN_DATA_PATH  = "data/cleaned_food_prices.csv"
OUTPUT_DATA_PATH = "data/featured_food_prices.csv"
ENCODERS_PATH    = "models/label_encoders.pkl"

os.makedirs("models", exist_ok=True)

print("=" * 65)
print("   PHASE 5: FEATURE ENGINEERING")
print("=" * 65)

# ── 1. Load Clean Data ────────────────────────────────────────
df = pd.read_csv(CLEAN_DATA_PATH, parse_dates=['date'])
print(f"\n✅ Clean data loaded: {len(df):,} rows")
print(f"   Columns: {df.columns.tolist()}")

# ── 2. Sort Data (Critical for Lag Features) ─────────────────
# Why sort? Lag features look BACKWARDS in time.
# If rows are not in date order, lag values will be wrong.
# We sort by commodity + market + pricetype + date so that
# lags are calculated within the same price-type group.
df = df.sort_values(
    ['commodity', 'market', 'pricetype', 'year', 'month']
)
df = df.reset_index(drop=True)
print(f"\n📅 STEP 1 — Data sorted by commodity → market → "
      f"pricetype → date")

# ── 3. Label Encoding ─────────────────────────────────────────
# Why Label Encoding?
# 'commodity' = ['Teff', 'Wheat', 'Maize', ...]
# ML model needs  [  0,      1,      2,   ...]
# We build a dictionary so we can always convert back:
#   name   → number  (for model input)
#   number → name    (for UI display)
#
# We encode THREE categorical columns:
#   commodity  → which food item
#   market     → which city
#   pricetype  → Retail (0) or Wholesale (1)

print(f"\n🔢 STEP 2 — Label Encoding for categorical columns")

encoders = {}

for col in ['commodity', 'market', 'pricetype']:
    unique_vals = sorted(df[col].dropna().unique().tolist())
    mapping     = {name: idx for idx, name in enumerate(unique_vals)}
    reverse_map = {idx: name for name, idx in mapping.items()}

    encoders[col] = {
        'mapping'    : mapping,
        'reverse'    : reverse_map,
        'categories' : unique_vals
    }

    encoded_col     = f"{col}_encoded"
    df[encoded_col] = df[col].map(mapping)

    print(f"\n   [{col}] — {len(unique_vals)} unique values encoded")
    for name, code in list(mapping.items())[:8]:
        print(f"      '{name}' → {code}")
    if len(unique_vals) > 8:
        print(f"      ... and {len(unique_vals) - 8} more")

# ── 4. Time-Based Lag Features ────────────────────────────────
# The price of Teff THIS month is strongly related to:
#   → price LAST month           (short-term momentum)
#   → price 3 months ago         (medium-term trend)
#   → price SAME MONTH LAST YEAR (seasonal + inflation signal)
# Group by commodity + market + pricetype so lags never
# bleed across different food items, cities, or price types.

print(f"\n⏳ STEP 3 — Creating lag features (time-based)")

group_keys = ['commodity', 'market', 'pricetype']

df['price_lag_1']  = df.groupby(group_keys)['price'].shift(1)
df['price_lag_3']  = df.groupby(group_keys)['price'].shift(3)
df['price_lag_12'] = df.groupby(group_keys)['price'].shift(12)

print(f"   ✅ price_lag_1  — "
      f"non-null: {df['price_lag_1'].notna().sum():,}")
print(f"   ✅ price_lag_3  — "
      f"non-null: {df['price_lag_3'].notna().sum():,}")
print(f"   ✅ price_lag_12 — "
      f"non-null: {df['price_lag_12'].notna().sum():,}")

# ── 5. Rolling Mean Features ──────────────────────────────────
# 3-month rolling average smooths random price spikes and
# gives the model a sense of the recent price TREND direction.
# shift(1) ensures we never include the current month's price
# in the rolling window (that would be data leakage).

print(f"\n📊 STEP 4 — Creating rolling mean features")

df['rolling_mean_3'] = (
    df.groupby(group_keys)['price']
      .transform(lambda x: x.shift(1).rolling(3, min_periods=1).mean())
)
df['rolling_mean_6'] = (
    df.groupby(group_keys)['price']
      .transform(lambda x: x.shift(1).rolling(6, min_periods=1).mean())
)

print(f"   ✅ rolling_mean_3 — "
      f"non-null: {df['rolling_mean_3'].notna().sum():,}")
print(f"   ✅ rolling_mean_6 — "
      f"non-null: {df['rolling_mean_6'].notna().sum():,}")

# ── 6. Cyclical Month Encoding ────────────────────────────────
# Month 12 and Month 1 are only 1 month apart but numerically
# look 11 apart. Sine/cosine encoding wraps the calendar into
# a circle so Dec and Jan appear close to each other.

print(f"\n🔄 STEP 5 — Cyclical encoding for month")

df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)

print(f"   ✅ month_sin and month_cos created")
print(f"   Example month=1  → "
      f"sin={df[df['month']==1]['month_sin'].iloc[0]:.3f}, "
      f"cos={df[df['month']==1]['month_cos'].iloc[0]:.3f}")
print(f"   Example month=12 → "
      f"sin={df[df['month']==12]['month_sin'].iloc[0]:.3f}, "
      f"cos={df[df['month']==12]['month_cos'].iloc[0]:.3f}")

# ── 7. Drop Rows Where Lag_1 Is NaN ──────────────────────────
# The first row in every group has no previous month to look
# back at — lag_1 is NaN. We drop these rows cleanly.

print(f"\n🧹 STEP 6 — Drop rows with missing lag_1 values")
before = len(df)
df     = df.dropna(subset=['price_lag_1'])
after  = len(df)
print(f"   Dropped  : {before - after:,} rows (no lag history yet)")
print(f"   Remaining: {after:,} rows")

# ── 8. Final Feature Set ──────────────────────────────────────
FEATURE_COLUMNS = [
    'commodity_encoded',   # which food item (encoded)
    'market_encoded',      # which market city (encoded)
    'pricetype_encoded',   # Retail=0 / Wholesale=1
    'year',                # calendar year (inflation trend)
    'month_sin',           # cyclical month — sine component
    'month_cos',           # cyclical month — cosine component
    'price_lag_1',         # price last month
    'price_lag_3',         # price 3 months ago
    'price_lag_12',        # price same month last year
    'rolling_mean_3',      # 3-month smoothed average
    'rolling_mean_6',      # 6-month smoothed average
]

TARGET_COLUMN = 'price'

encoders['feature_columns'] = FEATURE_COLUMNS
encoders['target_column']   = TARGET_COLUMN

print(f"\n📋 STEP 7 — Final feature set defined")
print(f"   Features ({len(FEATURE_COLUMNS)}):")
for f in FEATURE_COLUMNS:
    print(f"      ✅ {f}")
print(f"   Target : {TARGET_COLUMN}")

# ── 9. Verify No NaNs in Feature Columns ─────────────────────
print(f"\n🔍 STEP 8 — Checking for remaining NaN values")
check_cols  = FEATURE_COLUMNS + [TARGET_COLUMN]
nan_counts  = df[check_cols].isnull().sum()
problematic = nan_counts[nan_counts > 0]

if problematic.empty:
    print(f"   ✅ Zero NaN values in all feature columns!")
else:
    print(f"   ⚠️  NaN values found — filling with column median")
    for col in problematic.index:
        median_val  = df[col].median()
        df[col]     = df[col].fillna(median_val)
        print(f"      {col}: filled {problematic[col]} NaNs "
              f"with median={median_val:.2f}")

# ── 10. Addis Ababa Teff Confirmation ────────────────────────
print(f"\n🔍 ADDIS ABABA TEFF CONFIRMATION")
print("-" * 50)
aa_teff = df[
    (df['market'] == 'Addis Ababa') &
    (df['commodity'].str.contains('Teff', case=False, na=False))
]
if len(aa_teff) > 0:
    print(f"   ✅ Addis Ababa Teff in featured data: {len(aa_teff)} rows")
    print(f"   Varieties   : {aa_teff['commodity'].unique().tolist()}")
    print(f"   Price range : {aa_teff['price'].min():,.0f} → "
          f"{aa_teff['price'].max():,.0f} ETB")
    print(f"   Year range  : {aa_teff['year'].min()} → "
          f"{aa_teff['year'].max()}")
else:
    print(f"   ⚠️  Still not found — re-check data_cleaning.py")

# ── 11. Sample Feature Matrix ─────────────────────────────────
print(f"\n📊 SAMPLE OF FINAL FEATURE MATRIX (5 rows)")
print("-" * 65)
sample_cols = (['commodity', 'market', 'pricetype', 'year', 'month']
               + FEATURE_COLUMNS + [TARGET_COLUMN])
print(df[sample_cols].head(5).to_string(index=False))

# ── 12. Save Featured Dataset ─────────────────────────────────
df.to_csv(OUTPUT_DATA_PATH, index=False)
print(f"\n💾 Featured dataset saved → {OUTPUT_DATA_PATH}")

# ── 13. Save Encoders & Metadata ─────────────────────────────
joblib.dump(encoders, ENCODERS_PATH)
print(f"💾 Encoders saved       → {ENCODERS_PATH}")

# ── 14. Final Summary ─────────────────────────────────────────
print("\n" + "=" * 65)
print("   PHASE 5 SUMMARY")
print("=" * 65)
print(f"""
   Rows in featured dataset : {len(df):,}
   Feature columns          : {len(FEATURE_COLUMNS)}
   Commodities encoded      : {len(encoders['commodity']['categories'])}
   Markets encoded          : {len(encoders['market']['categories'])}
   Price types encoded      : {encoders['pricetype']['categories']}

   Files created:
   ├─ data/featured_food_prices.csv   ← ML-ready dataset
   └─ models/label_encoders.pkl       ← name↔number mappings

   What each feature tells the model:
   ├─ commodity_encoded  → WHAT food item is being priced
   ├─ market_encoded     → WHERE it is being sold
   ├─ pricetype_encoded  → Retail or Wholesale price
   ├─ year               → Long-term inflation trend
   ├─ month_sin / cos    → Seasonal calendar position
   ├─ price_lag_1        → Last month price (momentum)
   ├─ price_lag_3        → 3-month price trend
   ├─ price_lag_12       → Year-over-year inflation signal
   ├─ rolling_mean_3     → Smoothed short-term average
   └─ rolling_mean_6     → Smoothed medium-term average
""")

print("=" * 65)
print("✅  Phase 5 Complete — Ready for Phase 6: Model Training")
print("=" * 65)