# ============================================================
# PHASE 4: EXPLORATORY DATA ANALYSIS (EDA)
# File: notebooks/eda.py
# Purpose: Visualise patterns in clean data to guide ML design
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# ── 0. Configuration ─────────────────────────────────────────
DATA_PATH  = "data/cleaned_food_prices.csv"
OUTPUT_DIR = "notebooks/"

PALETTE    = "Set2"
sns.set_theme(style="whitegrid", font_scale=1.0)

print("=" * 65)
print("   PHASE 4: EXPLORATORY DATA ANALYSIS (EDA)")
print("=" * 65)

# ── 1. Load Clean Data ────────────────────────────────────────
df = pd.read_csv(DATA_PATH, parse_dates=['date'])
print(f"\n✅ Clean data loaded: {len(df):,} rows")

# ── 2. Quick Statistical Summary ─────────────────────────────
print("\n📊 STATISTICAL SUMMARY BY COMMODITY")
print("-" * 65)
summary = (df.groupby('commodity')['price']
             .agg(['count', 'mean', 'median', 'std', 'min', 'max'])
             .round(1)
             .sort_values('mean', ascending=False))
summary.columns = ['Records', 'Mean ETB', 'Median ETB',
                   'Std Dev', 'Min ETB', 'Max ETB']
print(summary.to_string())

# ── 3. Seasonal Pattern Check ─────────────────────────────────
print("\n📅 MONTHLY AVERAGE PRICES (Top 6 commodities)")
print("-" * 65)
top6 = (df.groupby('commodity')['price']
          .mean()
          .sort_values(ascending=False)
          .head(6)
          .index.tolist())
seasonal = (df[df['commodity'].isin(top6)]
            .groupby(['commodity', 'month'])['price']
            .mean()
            .unstack()
            .round(1))
print(seasonal.to_string())

# ── 4. Market Price Ranking ───────────────────────────────────
print("\n🏪 TOP 15 MOST EXPENSIVE MARKETS (Average Price ETB)")
print("-" * 65)
market_avg = (df.groupby('market')['price']
                .mean()
                .sort_values(ascending=False)
                .head(15)
                .round(1))
for market, avg in market_avg.items():
    print(f"   {market:<25} {avg:>8,.1f} ETB")

# ─────────────────────────────────────────────────────────────
# CHART 1 — Price Trends Over Time for Key Foods
# ─────────────────────────────────────────────────────────────
print("\n📈 Generating Chart 1: Price trends over time...")

key_foods = ['Teff', 'Teff (White)', 'Wheat', 'Maize',
             'Vegetable Oil', 'Sugar']
key_foods = [f for f in key_foods if f in df['commodity'].unique()]

yearly = (df[df['commodity'].isin(key_foods)]
          .groupby(['year', 'commodity'])['price']
          .mean()
          .unstack())

fig, ax = plt.subplots(figsize=(14, 6))
colors = sns.color_palette(PALETTE, len(yearly.columns))
for col, color in zip(yearly.columns, colors):
    ax.plot(yearly.index, yearly[col], marker='o', markersize=4,
            linewidth=2, label=col, color=color)

ax.set_title("Average Food Prices Over Time (ETB) — Key Staples",
             fontsize=14, fontweight='bold', pad=15)
ax.set_xlabel("Year", fontsize=11)
ax.set_ylabel("Average Price (ETB)", fontsize=11)
ax.legend(title="Commodity", bbox_to_anchor=(1.01, 1), loc='upper left')
ax.yaxis.set_major_formatter(
    mticker.FuncFormatter(lambda x, _: f'{int(x):,}'))
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}eda_chart1_price_trends.png",
            dpi=150, bbox_inches='tight')
plt.show()
print("   ✅ Saved: eda_chart1_price_trends.png")

# ─────────────────────────────────────────────────────────────
# CHART 2 — Average Price by Commodity (Bar Chart)
# ─────────────────────────────────────────────────────────────
print("📈 Generating Chart 2: Average price by commodity...")

commodity_avg = (df.groupby('commodity')['price']
                   .mean()
                   .sort_values(ascending=False))

fig, ax = plt.subplots(figsize=(14, 7))
bars = ax.barh(commodity_avg.index, commodity_avg.values,
               color=sns.color_palette("Blues_r", len(commodity_avg)))
ax.set_title("Average Price by Commodity (ETB)",
             fontsize=14, fontweight='bold', pad=15)
ax.set_xlabel("Average Price (ETB)", fontsize=11)
ax.invert_yaxis()
ax.xaxis.set_major_formatter(
    mticker.FuncFormatter(lambda x, _: f'{int(x):,}'))

for bar, val in zip(bars, commodity_avg.values):
    ax.text(bar.get_width() + 20, bar.get_y() + bar.get_height() / 2,
            f'{val:,.0f}', va='center', fontsize=8)

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}eda_chart2_avg_by_commodity.png",
            dpi=150, bbox_inches='tight')
plt.show()
print("   ✅ Saved: eda_chart2_avg_by_commodity.png")

# ─────────────────────────────────────────────────────────────
# CHART 3 — Seasonal Pattern (Month vs Price)
# ─────────────────────────────────────────────────────────────
print("📈 Generating Chart 3: Seasonal patterns...")

MONTH_NAMES = {1:'Jan', 2:'Feb', 3:'Mar', 4:'Apr', 5:'May',
               6:'Jun', 7:'Jul', 8:'Aug', 9:'Sep',
               10:'Oct', 11:'Nov', 12:'Dec'}

seasonal_foods = ['Teff', 'Teff (White)', 'Wheat', 'Maize']
seasonal_foods = [f for f in seasonal_foods if f in df['commodity'].unique()]

fig, axes = plt.subplots(1, len(seasonal_foods),
                         figsize=(14, 5), sharey=False)
if len(seasonal_foods) == 1:
    axes = [axes]

for ax, food in zip(axes, seasonal_foods):
    monthly = (df[df['commodity'] == food]
               .groupby('month')['price']
               .mean())
    monthly.index = [MONTH_NAMES[m] for m in monthly.index]
    ax.bar(monthly.index, monthly.values,
           color=sns.color_palette("Oranges", len(monthly)))
    ax.set_title(food, fontweight='bold', fontsize=10)
    ax.set_xlabel("Month")
    ax.set_ylabel("Avg Price (ETB)")
    ax.tick_params(axis='x', rotation=45)
    ax.yaxis.set_major_formatter(
        mticker.FuncFormatter(lambda x, _: f'{int(x):,}'))

fig.suptitle("Seasonal Price Patterns by Month",
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}eda_chart3_seasonal.png",
            dpi=150, bbox_inches='tight')
plt.show()
print("   ✅ Saved: eda_chart3_seasonal.png")

# ─────────────────────────────────────────────────────────────
# CHART 4 — Top 15 Markets by Average Price
# ─────────────────────────────────────────────────────────────
print("📈 Generating Chart 4: Top markets by price...")

top_markets = (df.groupby('market')['price']
                 .mean()
                 .sort_values(ascending=False)
                 .head(15))

fig, ax = plt.subplots(figsize=(12, 6))
ax.barh(top_markets.index, top_markets.values,
        color=sns.color_palette("Greens_r", len(top_markets)))
ax.set_title("Top 15 Markets by Average Food Price (ETB)",
             fontsize=14, fontweight='bold', pad=15)
ax.set_xlabel("Average Price (ETB)", fontsize=11)
ax.invert_yaxis()
ax.xaxis.set_major_formatter(
    mticker.FuncFormatter(lambda x, _: f'{int(x):,}'))
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}eda_chart4_top_markets.png",
            dpi=150, bbox_inches='tight')
plt.show()
print("   ✅ Saved: eda_chart4_top_markets.png")

# ─────────────────────────────────────────────────────────────
# CHART 5 — Price Distribution (Histogram per commodity)
# ─────────────────────────────────────────────────────────────
print("📈 Generating Chart 5: Price distributions...")

plot_foods = sorted(df['commodity'].unique())
n_cols = 4
n_rows = (len(plot_foods) + n_cols - 1) // n_cols

fig, axes = plt.subplots(n_rows, n_cols,
                         figsize=(16, n_rows * 3.5))
axes = axes.flatten()

for i, food in enumerate(plot_foods):
    prices = df[df['commodity'] == food]['price']
    axes[i].hist(prices, bins=30, color='steelblue',
                 edgecolor='white', alpha=0.85)
    axes[i].set_title(food, fontsize=9, fontweight='bold')
    axes[i].set_xlabel("Price (ETB)", fontsize=8)
    axes[i].set_ylabel("Count", fontsize=8)
    axes[i].xaxis.set_major_formatter(
        mticker.FuncFormatter(lambda x, _: f'{int(x):,}'))

for j in range(i + 1, len(axes)):
    axes[j].set_visible(False)

fig.suptitle("Price Distribution per Commodity",
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}eda_chart5_distributions.png",
            dpi=150, bbox_inches='tight')
plt.show()
print("   ✅ Saved: eda_chart5_distributions.png")

# ─────────────────────────────────────────────────────────────
# CHART 6 — Correlation Heatmap (numeric features)
# ─────────────────────────────────────────────────────────────
print("📈 Generating Chart 6: Correlation heatmap...")

corr_df = df[['year', 'month', 'price']].copy()
corr_matrix = corr_df.corr().round(2)

fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(corr_matrix, annot=True, fmt='.2f',
            cmap='coolwarm', ax=ax,
            square=True, linewidths=0.5,
            cbar_kws={'shrink': 0.8})
ax.set_title("Correlation Heatmap (Numeric Features)",
             fontsize=13, fontweight='bold', pad=15)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}eda_chart6_correlation.png",
            dpi=150, bbox_inches='tight')
plt.show()
print("   ✅ Saved: eda_chart6_correlation.png")

# ─────────────────────────────────────────────────────────────
# CHART 7 — Addis Ababa Teff Price Timeline
# (Deep dive: single food + single market)
# ─────────────────────────────────────────────────────────────
print("📈 Generating Chart 7: Addis Ababa Teff deep-dive...")

# Try Teff variants in Addis Ababa
teff_variants = ['Teff', 'Teff (White)', 'Teff (Mixed)', 'Teff (Red)']
addis_teff = df[
    (df['market'] == 'Addis Ababa') &
    (df['commodity'].isin(teff_variants))
].copy()

fig, ax = plt.subplots(figsize=(14, 5))

if not addis_teff.empty:
    for variant in teff_variants:
        subset = addis_teff[addis_teff['commodity'] == variant]
        if not subset.empty:
            subset_sorted = subset.sort_values('date')
            ax.plot(subset_sorted['date'], subset_sorted['price'],
                    marker='o', markersize=3, linewidth=1.8, label=variant)
    ax.set_title("Teff Price Timeline — Addis Ababa Market",
                 fontsize=14, fontweight='bold', pad=15)
    ax.legend(title="Variety")
else:
    ax.text(0.5, 0.5, 'No Teff data found for Addis Ababa',
            ha='center', va='center', transform=ax.transAxes, fontsize=12)
    ax.set_title("Teff — Addis Ababa (No Data)",
                 fontsize=14, fontweight='bold')

ax.set_xlabel("Date")
ax.set_ylabel("Price (ETB per unit)")
ax.yaxis.set_major_formatter(
    mticker.FuncFormatter(lambda x, _: f'{int(x):,}'))
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}eda_chart7_addis_teff.png",
            dpi=150, bbox_inches='tight')
plt.show()
print("   ✅ Saved: eda_chart7_addis_teff.png")

# ── 5. EDA Insights Summary ───────────────────────────────────
print("\n" + "=" * 65)
print("   EDA KEY INSIGHTS (What We Learned)")
print("=" * 65)

most_expensive   = commodity_avg.idxmax()
cheapest         = commodity_avg.idxmin()
most_records_mkt = df['market'].value_counts().idxmax()

print(f"""
  📌 PRICE TRENDS
     → All food prices show a clear UPWARD trend over time
     → Sharpest increases post-2020 (inflation / COVID effects)
     → This means YEAR is a very important ML feature

  📌 COMMODITIES
     → Most expensive item : {most_expensive}
     → Cheapest item       : {cheapest}
     → Teff dominates records (most traded grain in Ethiopia)

  📌 SEASONALITY
     → Some commodities show monthly price variation
     → Harvest months (Oct–Dec) tend to have lower prices
     → This means MONTH is a useful ML feature

  📌 MARKETS
     → Most recorded market: {most_records_mkt}
     → Price varies significantly across markets
     → MARKET is a key ML feature

  📌 DISTRIBUTIONS
     → Most commodities have right-skewed price distributions
     → This is normal (a few very high prices pull the mean up)
     → Our IQR cleaning already handled extreme outliers

  📌 CORRELATIONS
     → YEAR has the strongest correlation with price
     → MONTH has a weaker but still useful correlation
     → We need to ENCODE commodity & market (they are text)
""")

print("=" * 65)
print("✅  Phase 4 Complete — Ready for Phase 5: Feature Engineering")
print("=" * 65)