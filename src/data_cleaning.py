# ============================================================
# PHASE 3: DATA CLEANING (UPDATED)
# File: src/data_cleaning.py
# Purpose: Clean raw data and produce a model-ready dataset
# Change log: Now includes Wholesale + aggregate prices so that
#             Addis Ababa Teff (and similar markets) are kept.
# ============================================================

import pandas as pd
import numpy as np
import os
import warnings
warnings.filterwarnings('ignore')

# ── 0. Configuration ─────────────────────────────────────────
DATA_PATH    = "data/wfp_food_prices_eth.csv"
OUTPUT_PATH  = "data/cleaned_food_prices.csv"

print("=" * 65)
print("   PHASE 3: DATA CLEANING — Ethiopian Food Prices")
print("=" * 65)

# ── 1. Load Raw Data ─────────────────────────────────────────
df = pd.read_csv(DATA_PATH)
print(f"\n✅ Raw data loaded: {df.shape[0]:,} rows × {df.shape[1]} columns")

# ── 2. Drop Rows With Missing Critical Values ────────────────
# admin1 had 5 missing rows — safe to drop (tiny loss)
before = len(df)
df = df.dropna(subset=['admin1', 'market', 'commodity', 'price'])
after = len(df)
print(f"\n🧹 STEP 1 — Drop rows with missing critical fields")
print(f"   Removed  : {before - after} rows")
print(f"   Remaining: {after:,} rows")

# ── 3. Convert Date & Extract Year / Month ───────────────────
# Why? ML models cannot process "2020-01-15" as text.
# We extract year and month as separate integer columns.
print(f"\n📅 STEP 2 — Parse dates and extract year & month")
df['date']  = pd.to_datetime(df['date'])
df['year']  = df['date'].dt.year
df['month'] = df['date'].dt.month
print(f"   ✅ 'year'  column range : {df['year'].min()} → {df['year'].max()}")
print(f"   ✅ 'month' column range : {df['month'].min()} → {df['month'].max()}")

# ── 4. Keep Retail AND Wholesale Prices ──────────────────────
# Why both? Addis Ababa records Teff ONLY as Wholesale.
# Keeping both price types means no major market is lost.
# We add 'pricetype' as a model feature so it learns the
# difference between wholesale and retail prices.
print(f"\n🏷️  STEP 3 — Keep Retail AND Wholesale prices")
print(f"   Price types before: {df['pricetype'].value_counts().to_dict()}")
df = df[df['pricetype'].isin(['Retail', 'Wholesale'])]
print(f"   ✅ Kept Retail + Wholesale : {len(df):,} rows remaining")

# ── 5. Keep 'actual' AND 'aggregate' Price Flags ─────────────
# Why aggregate too? The 3 Addis Ababa Retail Teff records
# are flagged as 'aggregate'. Dropping them loses AA entirely.
# 'aggregate' = average of multiple sources — still reliable.
print(f"\n🚩 STEP 4 — Keep 'actual' and 'aggregate' price flags")
print(f"   Price flags before: {df['priceflag'].value_counts().to_dict()}")
df = df[df['priceflag'].isin(['actual', 'aggregate'])]
print(f"   ✅ Kept actual + aggregate : {len(df):,} rows remaining")

# ── 6. Select & Standardise Food Items ──────────────────────
# Why? 96 items is too many. Many are rarely recorded or
# are livestock/wages (not food prices). We keep the most
# commonly traded food staples relevant to Ethiopia.
print(f"\n🌾 STEP 5 — Select relevant food commodities")

SELECTED_COMMODITIES = [
    'Teff',
    'Teff (white)',
    'Teff (red)',
    'Teff (mixed)',
    'Teff (Sergegna)',
    'Wheat',
    'Wheat flour',
    'Maize (white)',
    'Sorghum (white)',
    'Sorghum (red)',
    'Rice (imported)',
    'Barley',
    'Oil (vegetable)',
    'Oil (palm)',
    'Sugar',
    'Lentils',
    'Beans (haricot)',
    'Chickpeas',
    'Milk',
    'Onions',
    'Tomatoes',
    'Potatoes',
    'Pasta',
]

df = df[df['commodity'].isin(SELECTED_COMMODITIES)]
print(f"   ✅ Filtered to {df['commodity'].nunique()} commodities")
print(f"   ✅ Rows remaining: {len(df):,}")

# ── 7. Standardise Commodity Names ───────────────────────────
# We create clean, human-readable display names for the UI.
print(f"\n✏️  STEP 6 — Standardise commodity display names")

NAME_MAP = {
    'Teff'              : 'Teff',
    'Teff (white)'      : 'Teff (White)',
    'Teff (red)'        : 'Teff (Red)',
    'Teff (mixed)'      : 'Teff (Mixed)',
    'Teff (Sergegna)'   : 'Teff (Sergegna)',
    'Wheat'             : 'Wheat',
    'Wheat flour'       : 'Wheat Flour',
    'Maize (white)'     : 'Maize',
    'Sorghum (white)'   : 'Sorghum (White)',
    'Sorghum (red)'     : 'Sorghum (Red)',
    'Rice (imported)'   : 'Rice',
    'Barley'            : 'Barley',
    'Oil (vegetable)'   : 'Vegetable Oil',
    'Oil (palm)'        : 'Palm Oil',
    'Sugar'             : 'Sugar',
    'Lentils'           : 'Lentils',
    'Beans (haricot)'   : 'Haricot Beans',
    'Chickpeas'         : 'Chickpeas',
    'Milk'              : 'Milk',
    'Onions'            : 'Onions',
    'Tomatoes'          : 'Tomatoes',
    'Potatoes'          : 'Potatoes',
    'Pasta'             : 'Pasta',
}

df['commodity'] = df['commodity'].map(NAME_MAP)
print(f"   ✅ All commodity names standardised")
print(f"   Final commodities: {sorted(df['commodity'].unique().tolist())}")

# ── 8. Select Only Needed Columns ────────────────────────────
# We now keep 'pricetype' as a feature so the model knows
# whether it is learning from a wholesale or retail price.
print(f"\n🗂️  STEP 7 — Keep only model-relevant columns")
df = df[['date', 'commodity', 'market', 'pricetype',
         'year', 'month', 'price']].copy()
print(f"   ✅ Columns kept: {df.columns.tolist()}")

# ── 9. Remove Price Outliers ─────────────────────────────────
# Extreme prices mislead the model. IQR method per commodity.
# 3× IQR is conservative — removes only genuine extremes.
print(f"\n📉 STEP 8 — Remove price outliers (IQR method per commodity)")

before_outlier = len(df)
clean_parts    = []

for commodity, group in df.groupby('commodity'):
    Q1    = group['price'].quantile(0.25)
    Q3    = group['price'].quantile(0.75)
    IQR   = Q3 - Q1
    lower = Q1 - 3.0 * IQR
    upper = Q3 + 3.0 * IQR
    filtered = group[
        (group['price'] >= lower) & (group['price'] <= upper)
    ]
    clean_parts.append(filtered)

df            = pd.concat(clean_parts, ignore_index=True)
after_outlier = len(df)
print(f"   Outliers removed : {before_outlier - after_outlier:,} rows")
print(f"   ✅ Rows remaining : {after_outlier:,}")

# ── 10. Remove Duplicate Rows ────────────────────────────────
# One price per commodity / market / pricetype / month combo.
print(f"\n🔁 STEP 9 — Remove duplicate rows")
before_dup = len(df)
df = df.drop_duplicates(
    subset=['commodity', 'market', 'pricetype', 'year', 'month']
)
after_dup = len(df)
print(f"   Duplicates removed: {before_dup - after_dup:,}")
print(f"   ✅ Rows remaining  : {after_dup:,}")

# ── 11. Reset Index ───────────────────────────────────────────
df = df.reset_index(drop=True)

# ── 12. Verify Addis Ababa Teff Is Now Present ───────────────
print(f"\n🔍 ADDIS ABABA TEFF CHECK")
print("-" * 50)
aa_teff = df[
    (df['market'] == 'Addis Ababa') &
    (df['commodity'].str.contains('Teff', case=False, na=False))
]
if len(aa_teff) > 0:
    print(f"   ✅ Addis Ababa Teff records found: {len(aa_teff)}")
    print(f"   Varieties  : {aa_teff['commodity'].unique().tolist()}")
    print(f"   Price types: {aa_teff['pricetype'].unique().tolist()}")
    print(f"   Year range : {aa_teff['year'].min()} → {aa_teff['year'].max()}")
else:
    print(f"   ⚠️  Still no Addis Ababa Teff — check raw data")

# ── 13. Final Quality Check ───────────────────────────────────
print(f"\n🔍 FINAL QUALITY CHECK")
print("-" * 50)
print(f"   Total rows          : {len(df):,}")
print(f"   Total columns       : {len(df.columns)}")
print(f"   Missing values      : {df.isnull().sum().sum()}")
print(f"   Unique commodities  : {df['commodity'].nunique()}")
print(f"   Unique markets      : {df['market'].nunique()}")
print(f"   Unique price types  : {df['pricetype'].unique().tolist()}")
print(f"   Year range          : {df['year'].min()} → {df['year'].max()}")
print(f"   Price min (ETB)     : {df['price'].min():,.2f}")
print(f"   Price max (ETB)     : {df['price'].max():,.2f}")
print(f"   Price mean (ETB)    : {df['price'].mean():,.2f}")
print()
print(f"   Sample rows:")
print(df.sample(5, random_state=42).to_string(index=False))

# ── 14. Save Cleaned Data ─────────────────────────────────────
df.to_csv(OUTPUT_PATH, index=False)
print(f"\n💾 Cleaned dataset saved → {OUTPUT_PATH}")

# ── 15. Summary Report ────────────────────────────────────────
print("\n" + "=" * 65)
print("   CLEANING SUMMARY")
print("=" * 65)

original_count = pd.read_csv(DATA_PATH).shape[0]
print(f"""
   Original rows     : {original_count:>8,}
   Final clean rows  : {len(df):>8,}
   Rows removed      : {original_count - len(df):>8,}

   What was kept / removed and why:
   ├─ Missing admin rows    → only 5, safe to drop
   ├─ Price types           → kept BOTH Retail + Wholesale
   │                          (fixes Addis Ababa Teff gap)
   ├─ Price flags           → kept 'actual' + 'aggregate'
   │                          (aggregate = multi-source avg)
   ├─ Irrelevant items      → kept 23 key Ethiopian staples
   ├─ Outlier prices        → removed via 3×IQR per commodity
   └─ Duplicate records     → one price per commodity/market/
                              pricetype/month combination

   Output file: data/cleaned_food_prices.csv
""")

print("=" * 65)
print("✅  Phase 3 Complete — Ready for Feature Engineering")
print("=" * 65)