# ============================================================
# PHASE 2: DATA UNDERSTANDING
# File: notebooks/data_understanding.py
# Purpose: Profile and understand the dataset before any ML work
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import warnings
warnings.filterwarnings('ignore')

# ── 0. Configuration ────────────────────────────────────────
DATA_PATH = "data/wfp_food_prices_eth.csv"
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 120)

print("=" * 65)
print("   PHASE 2: DATA UNDERSTANDING — Ethiopian Food Prices")
print("=" * 65)

# ── 1. Load Data ─────────────────────────────────────────────
df = pd.read_csv(DATA_PATH)
print(f"\n✅ Dataset loaded successfully.")

# ── 2. Basic Shape ───────────────────────────────────────────
print("\n📐 DATASET SHAPE")
print(f"   Rows    : {df.shape[0]:,}")
print(f"   Columns : {df.shape[1]}")

# ── 3. Column Data Types ─────────────────────────────────────
print("\n📋 COLUMN DATA TYPES")
print("-" * 40)
for col in df.columns:
    print(f"   {col:<20} {str(df[col].dtype):<12} | sample: {df[col].iloc[0]}")

# ── 4. Missing Values ────────────────────────────────────────
print("\n🔍 MISSING VALUES")
print("-" * 40)
missing = df.isnull().sum()
missing_pct = (missing / len(df) * 100).round(2)
missing_df = pd.DataFrame({'Missing Count': missing, 'Missing %': missing_pct})
missing_df = missing_df[missing_df['Missing Count'] > 0]
if missing_df.empty:
    print("   ✅ No missing values found!")
else:
    print(missing_df.to_string())

# ── 5. Date Range ────────────────────────────────────────────
df['date'] = pd.to_datetime(df['date'])
print(f"\n📅 DATE RANGE")
print(f"   Earliest : {df['date'].min().strftime('%B %d, %Y')}")
print(f"   Latest   : {df['date'].max().strftime('%B %d, %Y')}")
print(f"   Span     : {(df['date'].max() - df['date'].min()).days // 365} years")

# ── 6. Unique Values Summary ─────────────────────────────────
print(f"\n📊 UNIQUE VALUES SUMMARY")
print("-" * 40)
print(f"   Commodities (food items) : {df['commodity'].nunique()}")
print(f"   Markets                  : {df['market'].nunique()}")
print(f"   Regions (admin1)         : {df['admin1'].nunique()}")
print(f"   Price types              : {df['pricetype'].unique()}")
print(f"   Price flags              : {df['priceflag'].unique()}")
print(f"   Units                    : {df['unit'].unique()}")
print(f"   Currencies               : {df['currency'].unique()}")

# ── 7. All Food Items ────────────────────────────────────────
print(f"\n🌾 ALL FOOD ITEMS IN DATASET ({df['commodity'].nunique()} total)")
print("-" * 40)
commodity_counts = df['commodity'].value_counts()
for i, (name, count) in enumerate(commodity_counts.items(), 1):
    print(f"   {i:>3}. {name:<35} {count:>6,} records")

# ── 8. All Markets ───────────────────────────────────────────
print(f"\n🏪 ALL MARKETS ({df['market'].nunique()} total)")
print("-" * 40)
market_counts = df['market'].value_counts()
for name, count in market_counts.items():
    print(f"   {name:<25} {count:>6,} records")

# ── 9. Price Statistics ──────────────────────────────────────
print(f"\n💰 PRICE STATISTICS (ETB)")
print("-" * 40)
price_stats = df['price'].describe()
print(f"   Minimum   : {price_stats['min']:>12,.2f} ETB")
print(f"   Maximum   : {price_stats['max']:>12,.2f} ETB")
print(f"   Mean      : {price_stats['mean']:>12,.2f} ETB")
print(f"   Median    : {price_stats['50%']:>12,.2f} ETB")
print(f"   Std Dev   : {price_stats['std']:>12,.2f} ETB")

# ── 10. Price by Key Food Items ──────────────────────────────
key_foods = ['Teff', 'Wheat', 'Maize (white)', 'Rice (imported)',
             'Oil (vegetable)', 'Sugar', 'Sorghum (white)']
print(f"\n🍽️  AVERAGE PRICE BY KEY FOOD ITEMS (ETB)")
print("-" * 50)
for food in key_foods:
    subset = df[df['commodity'] == food]['price']
    if len(subset) > 0:
        print(f"   {food:<25} avg={subset.mean():>8,.1f}  "
              f"min={subset.min():>8,.1f}  max={subset.max():>8,.1f}  "
              f"n={len(subset):>5,}")

# ── 11. Records Per Year ─────────────────────────────────────
print(f"\n📆 RECORDS PER YEAR")
print("-" * 40)
df['year'] = df['date'].dt.year
year_counts = df['year'].value_counts().sort_index()
for year, count in year_counts.items():
    bar = "█" * (count // 200)
    print(f"   {year}: {count:>5,}  {bar}")

# ── 12. Visualisations ───────────────────────────────────────
print(f"\n📈 Generating visualisation charts...")

fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle("Phase 2 — Data Understanding: Ethiopian Food Prices",
             fontsize=16, fontweight='bold', y=0.98)

# Chart 1: Records per year
ax1 = axes[0, 0]
year_counts.plot(kind='bar', ax=ax1, color='steelblue', edgecolor='white')
ax1.set_title("Records per Year", fontweight='bold')
ax1.set_xlabel("Year")
ax1.set_ylabel("Number of Records")
ax1.tick_params(axis='x', rotation=45)
ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{int(x):,}'))

# Chart 2: Top 15 commodities by record count
ax2 = axes[0, 1]
top15 = commodity_counts.head(15)
top15.plot(kind='barh', ax=ax2, color='darkorange', edgecolor='white')
ax2.set_title("Top 15 Food Items by Record Count", fontweight='bold')
ax2.set_xlabel("Number of Records")
ax2.invert_yaxis()
ax2.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{int(x):,}'))

# Chart 3: Average price trend for key foods over time
ax3 = axes[1, 0]
key_foods_plot = ['Teff', 'Wheat', 'Maize (white)', 'Oil (vegetable)', 'Sugar']
yearly_avg = (df[df['commodity'].isin(key_foods_plot)]
              .groupby(['year', 'commodity'])['price']
              .mean()
              .unstack())
for col in yearly_avg.columns:
    ax3.plot(yearly_avg.index, yearly_avg[col], marker='o', markersize=3,
             linewidth=1.8, label=col)
ax3.set_title("Price Trend Over Years — Key Foods", fontweight='bold')
ax3.set_xlabel("Year")
ax3.set_ylabel("Average Price (ETB)")
ax3.legend(fontsize=8)
ax3.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{int(x):,}'))

# Chart 4: Records per market
ax4 = axes[1, 1]
market_counts.plot(kind='barh', ax=ax4, color='seagreen', edgecolor='white')
ax4.set_title("Records per Market", fontweight='bold')
ax4.set_xlabel("Number of Records")
ax4.invert_yaxis()
ax4.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{int(x):,}'))

plt.tight_layout()
chart_path = "notebooks/phase2_data_understanding.png"
plt.savefig(chart_path, dpi=150, bbox_inches='tight')
plt.show()
print(f"   ✅ Chart saved → {chart_path}")

# ── 13. Key Observations ─────────────────────────────────────
print("\n" + "=" * 65)
print("   KEY OBSERVATIONS FOR ML PLANNING")
print("=" * 65)
print("""
  1. TARGET VARIABLE  → 'price' (ETB) — continuous, so this is
                         a REGRESSION problem (not classification)

  2. KEY FEATURES     → commodity, market, year, month
                         (extracted from date)

  3. DATA QUALITY     → Only 5 missing rows (in admin/lat/lon)
                         Price column has ZERO missing values ✅

  4. PRICE RANGE      → Huge range due to mixing different units
                         (100 KG grains vs 1 litre oil vs livestock)
                         → We will filter by unit in cleaning phase

  5. PRICE TYPE MIX   → Both 'Wholesale' and 'Retail' prices exist
                         → We should separate or note this

  6. TIME SPAN        → ~24 years of data (2000–2024)
                         → Strong time series patterns expected

  7. 96 FOOD ITEMS    → Too many for a clean UI
                         → We will focus on the most common ones

  8. ENCODING NEEDED  → 'commodity' and 'market' are text (strings)
                         → ML models need numbers, so we will encode
                         → BUT the UI will ALWAYS show original names
""")

print("=" * 65)
print("✅  Phase 2 Complete — Ready for Phase 3: Data Cleaning")
print("=" * 65)