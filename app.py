# ============================================================
# PHASE 10: STREAMLIT DEPLOYMENT (UPDATED — with price units)
# File: app.py
# Run with: streamlit run app.py
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))
from predict import (predict_price, get_commodities, get_markets,
                     get_price_types, get_commodity_markets,
                     get_year_range, get_unit)

# ── 0. Page Configuration ────────────────────────────────────
st.set_page_config(
    page_title = "Ethiopia Food Price Forecast",
    page_icon  = "🌾",
    layout     = "wide",
    initial_sidebar_state = "expanded",
)

# ── 1. Custom CSS ─────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #f8f9fa; }

    .prediction-box {
        background: linear-gradient(135deg, #1a472a 0%, #2d6a4f 100%);
        border-radius: 16px;
        padding: 32px;
        text-align: center;
        color: white;
        margin: 16px 0;
        box-shadow: 0 4px 20px rgba(0,0,0,0.15);
    }
    .prediction-box h1 {
        font-size: 3.2rem;
        font-weight: 800;
        margin: 8px 0;
        color: #f0f0f0;
    }
    .prediction-box h3 {
        font-size: 1.1rem;
        font-weight: 400;
        opacity: 0.85;
        margin: 0;
    }
    .prediction-box .label {
        font-size: 0.95rem;
        opacity: 0.75;
        letter-spacing: 1px;
        text-transform: uppercase;
        margin-bottom: 4px;
    }
    .prediction-box .unit-badge {
        display: inline-block;
        background: rgba(255,255,255,0.2);
        border: 1px solid rgba(255,255,255,0.4);
        border-radius: 20px;
        padding: 4px 16px;
        font-size: 1rem;
        font-weight: 600;
        margin-top: 8px;
        letter-spacing: 1px;
    }

    .metric-card {
        background: white;
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
        margin: 4px 0;
    }
    .metric-card h2 {
        font-size: 1.8rem;
        font-weight: 700;
        color: #1a472a;
        margin: 4px 0;
    }
    .metric-card p  { color: #666; font-size: 0.85rem; margin: 0; }
    .metric-card .unit-tag {
        font-size: 0.78rem;
        color: #2d6a4f;
        font-weight: 600;
        background: #e8f5e9;
        border-radius: 10px;
        padding: 2px 10px;
        display: inline-block;
        margin-top: 4px;
    }

    .unit-info-box {
        background: #e8f5e9;
        border-left: 4px solid #2d6a4f;
        border-radius: 8px;
        padding: 12px 18px;
        margin: 8px 0 16px 0;
        font-size: 0.92rem;
        color: #1a472a;
    }

    .section-header {
        background: #1a472a;
        color: white;
        padding: 10px 20px;
        border-radius: 8px;
        font-weight: 600;
        font-size: 1rem;
        margin: 20px 0 12px 0;
    }

    .badge-high {
        background: #d4edda;
        color: #155724;
        padding: 6px 14px;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 600;
    }
    .badge-moderate {
        background: #fff3cd;
        color: #856404;
        padding: 6px 14px;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 600;
    }

    #MainMenu {visibility: hidden;}
    footer     {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# ── 2. Load Data (cached) ─────────────────────────────────────
@st.cache_data
def load_history():
    return pd.read_csv("data/cleaned_food_prices.csv",
                       parse_dates=['date'])

@st.cache_data
def load_featured():
    return pd.read_csv("data/featured_food_prices.csv")

history  = load_history()
featured = load_featured()

# ── 3. Sidebar ────────────────────────────────────────────────
with st.sidebar:
    st.image(
        "https://upload.wikimedia.org/wikipedia/commons/thumb/"
        "7/71/Flag_of_Ethiopia.svg/320px-Flag_of_Ethiopia.svg.png",
        width=180
    )
    st.title("🌾 Food Price\nForecaster")
    st.caption("Ethiopia — WFP Data · 2006–2026")
    st.divider()

    # ① Commodity
    st.markdown("**① Select Food Item**")
    all_commodities = get_commodities()
    commodity = st.selectbox(
        "Food Item",
        options  = all_commodities,
        index    = all_commodities.index("Teff (White)")
                   if "Teff (White)" in all_commodities else 0,
        label_visibility = "collapsed",
    )

    # Show unit immediately after commodity selection
    unit = get_unit(commodity)
    st.markdown(
        f'<div style="background:#e8f5e9; border-radius:8px; '
        f'padding:6px 12px; margin-bottom:8px; color:#1a472a; '
        f'font-size:0.88rem;">📦 Unit: <strong>{unit}</strong> '
        f'— price shown is per {unit}</div>',
        unsafe_allow_html=True
    )

    # ② Market (filtered to commodity)
    st.markdown("**② Select Market**")
    available_markets = get_commodity_markets(commodity)
    market = st.selectbox(
        "Market",
        options  = available_markets,
        label_visibility = "collapsed",
    )

    # ③ Price type
    st.markdown("**③ Price Type**")
    price_types = get_price_types()
    price_type  = st.radio(
        "Price Type",
        options    = price_types,
        index      = 0,
        horizontal = True,
        label_visibility = "collapsed",
    )

    st.divider()

    # ④ Year
    st.markdown("**④ Select Year**")
    year = st.slider(
        "Year",
        min_value = 2006,
        max_value = 2030,
        value     = 2025,
        label_visibility = "collapsed",
    )

    # ⑤ Month
    st.markdown("**⑤ Select Month**")
    month_names_map = {
        "January":1,  "February":2,  "March":3,
        "April":4,    "May":5,        "June":6,
        "July":7,     "August":8,    "September":9,
        "October":10, "November":11, "December":12,
    }
    month_name = st.selectbox(
        "Month",
        options  = list(month_names_map.keys()),
        index    = 0,
        label_visibility = "collapsed",
    )
    month = month_names_map[month_name]

    st.divider()

    # ⑥ Optional price history
    st.markdown("**⑥ Last Known Prices (optional)**")
    st.caption(
        f"Enter recent prices **per {unit}** to improve accuracy."
    )
    use_known_price = st.checkbox("I know recent prices")

    price_lag_1  = None
    price_lag_3  = None
    price_lag_12 = None

    if use_known_price:
        price_lag_1 = st.number_input(
            f"Last month — ETB per {unit}",
            min_value = 1.0,
            max_value = 100000.0,
            value     = 2000.0,
            step      = 50.0,
        )
        price_lag_3 = st.number_input(
            f"3 months ago — ETB per {unit}",
            min_value = 1.0,
            max_value = 100000.0,
            value     = 1900.0,
            step      = 50.0,
        )
        price_lag_12 = st.number_input(
            f"12 months ago — ETB per {unit}",
            min_value = 1.0,
            max_value = 100000.0,
            value     = 1600.0,
            step      = 50.0,
        )

    st.divider()

    # Predict button
    predict_btn = st.button(
        "🔮 Predict Price",
        type = "primary",
        use_container_width = True,
    )

# ── 4. Main Area Header ───────────────────────────────────────
st.title("🌾 Ethiopian Food Price Forecasting")
st.caption(
    "Machine Learning price predictions using WFP historical data · "
    "Linear Regression vs Random Forest · University ML Project"
)
st.divider()

# ── 5. Unit Info Banner (always visible) ──────────────────────
st.markdown(
    f'<div class="unit-info-box">'
    f'📦 <strong>Price Unit for {commodity}:</strong> '
    f'The predicted price is in <strong>ETB per {unit}</strong>. '
    f'{"For grains (100 KG), divide by 100 to get price per 1 KG." if unit == "100 KG" else ""}'
    f'</div>',
    unsafe_allow_html=True
)

# ── 6. Run Prediction ─────────────────────────────────────────
if predict_btn:
    with st.spinner("Running prediction..."):
        result = predict_price(
            commodity    = commodity,
            market       = market,
            year         = year,
            month        = month,
            price_type   = price_type,
            price_lag_1  = price_lag_1,
            price_lag_3  = price_lag_3,
            price_lag_12 = price_lag_12,
        )

    if result.get('error'):
        st.error(f"❌ {result['error']}")
    else:
        rf_pred = result['rf_prediction']
        lr_pred = result['lr_prediction']

        # Per-KG conversion for grains
        per_kg_note = ""
        if unit == "100 KG":
            per_kg = rf_pred / 100
            per_kg_note = f"≈ {per_kg:,.1f} ETB per 1 KG"

        # Primary prediction box
        st.markdown(f"""
        <div class="prediction-box">
            <div class="label">
                Predicted Price · {commodity} · {market}
            </div>
            <h3>{month_name} {year} &nbsp;|&nbsp; {price_type}</h3>
            <h1>{rf_pred:,.0f} ETB</h1>
            <div class="unit-badge">per {unit}</div>
            {"<br><div style='font-size:1rem;opacity:0.85;margin-top:8px;'>"
             + per_kg_note + "</div>" if per_kg_note else ""}
            <div class="label" style="margin-top:12px;">
                Random Forest Model (Primary)
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Confidence badge
        if price_lag_1 is not None:
            st.markdown(
                '<span class="badge-high">🟢 High Confidence — '
                'based on your provided price history</span>',
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                '<span class="badge-moderate">🟡 Moderate Confidence — '
                'lag features estimated from historical averages. '
                'Enter recent prices for higher accuracy.</span>',
                unsafe_allow_html=True
            )

        st.markdown("###")

        # Three metric cards
        col1, col2, col3 = st.columns(3)

        with col1:
            per_kg_rf = f"≈ {rf_pred/100:,.1f} ETB/KG" \
                        if unit == "100 KG" else ""
            st.markdown(f"""
            <div class="metric-card">
                <p>🌲 Random Forest</p>
                <h2>{rf_pred:,.0f} ETB</h2>
                <div class="unit-tag">per {unit}</div>
                <p style="margin-top:4px">{per_kg_rf}</p>
                <p>Primary · Lower MAE</p>
            </div>
            """, unsafe_allow_html=True)

        with col2:
            per_kg_lr = f"≈ {lr_pred/100:,.1f} ETB/KG" \
                        if unit == "100 KG" else ""
            st.markdown(f"""
            <div class="metric-card">
                <p>📈 Linear Regression</p>
                <h2>{lr_pred:,.0f} ETB</h2>
                <div class="unit-tag">per {unit}</div>
                <p style="margin-top:4px">{per_kg_lr}</p>
                <p>Benchmark model</p>
            </div>
            """, unsafe_allow_html=True)

        with col3:
            diff     = abs(rf_pred - lr_pred)
            pct_diff = (diff / rf_pred * 100) if rf_pred > 0 else 0
            st.markdown(f"""
            <div class="metric-card">
                <p>📊 Model Difference</p>
                <h2>{diff:,.0f} ETB</h2>
                <div class="unit-tag">per {unit}</div>
                <p style="margin-top:4px">&nbsp;</p>
                <p>{pct_diff:.1f}% gap between models</p>
            </div>
            """, unsafe_allow_html=True)

        # Save to prediction history
        new_row = {
            'Commodity'  : commodity,
            'Market'     : market,
            'Month'      : month_name,
            'Year'       : year,
            'Type'       : price_type,
            'Unit'       : unit,
            'RF (ETB)'   : rf_pred,
            'LR (ETB)'   : lr_pred,
        }
        if 'history_log' not in st.session_state:
            st.session_state['history_log'] = []
        st.session_state['history_log'].insert(0, new_row)

# ── 7. Historical Price Chart ─────────────────────────────────
st.markdown(
    '<div class="section-header">📈 Historical Price Trend</div>',
    unsafe_allow_html=True
)

hist_subset = history[
    (history['commodity'] == commodity) &
    (history['market']    == market)
].sort_values('date')

if len(hist_subset) == 0:
    hist_subset = (
        history[history['commodity'] == commodity]
        .groupby('date')['price']
        .mean()
        .reset_index()
        .sort_values('date')
    )
    chart_title = (
        f"{commodity} — Average Across All Markets "
        f"(no direct data for {market})"
    )
else:
    chart_title = (
        f"{commodity} — {market} ({price_type}) "
        f"· Price per {unit}"
    )

if len(hist_subset) > 0:
    fig, ax = plt.subplots(figsize=(12, 4))
    date_col = 'date' if 'date' in hist_subset.columns \
               else hist_subset.index

    ax.plot(hist_subset[date_col] if isinstance(date_col, str)
            else date_col,
            hist_subset['price'],
            color='#2d6a4f', linewidth=2,
            marker='o', markersize=3, alpha=0.85)
    ax.fill_between(
        hist_subset[date_col] if isinstance(date_col, str)
        else date_col,
        hist_subset['price'],
        alpha=0.15, color='#2d6a4f'
    )

    if predict_btn and not result.get('error'):
        ax.axhline(
            y         = rf_pred,
            color     = '#e63946',
            linewidth = 1.8,
            linestyle = '--',
            label     = f'RF Prediction: {rf_pred:,.0f} ETB / {unit}',
        )
        ax.legend(fontsize=10)

    ax.set_title(chart_title, fontweight='bold', fontsize=12)
    ax.set_xlabel("Date")
    ax.set_ylabel(f"Price (ETB per {unit})")
    ax.yaxis.set_major_formatter(
        mticker.FuncFormatter(lambda x, _: f'{int(x):,}'))
    ax.grid(axis='y', alpha=0.3)
    fig.patch.set_facecolor('#f8f9fa')
    ax.set_facecolor('#f8f9fa')
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()
else:
    st.info(f"No historical data for {commodity} in {market}.")

# ── 8. Market Price Comparison ────────────────────────────────
st.markdown(
    '<div class="section-header">'
    '🏪 Average Price Across Markets</div>',
    unsafe_allow_html=True
)

market_avg = (
    history[history['commodity'] == commodity]
    .groupby('market')['price']
    .mean()
    .sort_values(ascending=False)
    .head(20)
    .reset_index()
)
market_avg.columns = ['Market', f'Avg Price (ETB per {unit})']

if len(market_avg) > 0:
    fig2, ax2 = plt.subplots(figsize=(12, 5))
    colors_bar = [
        '#e63946' if m == market else '#2d6a4f'
        for m in market_avg['Market']
    ]
    ax2.barh(
        market_avg['Market'],
        market_avg[f'Avg Price (ETB per {unit})'],
        color=colors_bar, edgecolor='white', linewidth=0.5,
    )
    ax2.set_title(
        f"Average {commodity} Price by Market "
        f"(ETB per {unit}) — highlighted: {market}",
        fontweight='bold', fontsize=11
    )
    ax2.set_xlabel(f"Average Price (ETB per {unit})")
    ax2.invert_yaxis()
    ax2.xaxis.set_major_formatter(
        mticker.FuncFormatter(lambda x, _: f'{int(x):,}'))
    ax2.set_facecolor('#f8f9fa')
    fig2.patch.set_facecolor('#f8f9fa')
    plt.tight_layout()
    st.pyplot(fig2)
    plt.close()

# ── 9. Seasonal Pattern ───────────────────────────────────────
st.markdown(
    '<div class="section-header">'
    '📅 Seasonal Price Pattern</div>',
    unsafe_allow_html=True
)

month_labels = ['Jan','Feb','Mar','Apr','May','Jun',
                'Jul','Aug','Sep','Oct','Nov','Dec']
seasonal = (
    history[history['commodity'] == commodity]
    .groupby('month')['price']
    .mean()
    .reindex(range(1, 13))
)

if seasonal.notna().sum() > 0:
    fig3, ax3 = plt.subplots(figsize=(12, 3.5))
    bar_colors = [
        '#e63946' if i + 1 == month else '#2d6a4f'
        for i in range(12)
    ]
    ax3.bar(month_labels, seasonal.values,
            color=bar_colors, edgecolor='white', linewidth=0.5)
    ax3.set_title(
        f"{commodity} — Average Price by Month "
        f"(ETB per {unit}) · highlighted: {month_name}",
        fontweight='bold', fontsize=11
    )
    ax3.set_ylabel(f"Average Price (ETB per {unit})")
    ax3.yaxis.set_major_formatter(
        mticker.FuncFormatter(lambda x, _: f'{int(x):,}'))
    ax3.set_facecolor('#f8f9fa')
    fig3.patch.set_facecolor('#f8f9fa')
    plt.tight_layout()
    st.pyplot(fig3)
    plt.close()

# ── 10. Unit Reference Table ──────────────────────────────────
st.markdown(
    '<div class="section-header">'
    '📦 Price Unit Reference Guide</div>',
    unsafe_allow_html=True
)

unit_data = {
    'Food Item': [
        'Teff, Teff (White), Teff (Red), Teff (Mixed), Teff (Sergegna)',
        'Wheat, Maize, Sorghum (White), Sorghum (Red), Rice, Barley',
        'Vegetable Oil, Palm Oil, Milk',
        'Sugar, Lentils, Haricot Beans, Chickpeas, Potatoes, Onions, Tomatoes',
        'Wheat Flour, Pasta',
    ],
    'Price Unit': [
        '100 KG',
        '100 KG',
        '1 Litre',
        '1 KG',
        '1 KG',
    ],
    'To Get Price per 1 KG': [
        'Divide predicted price by 100',
        'Divide predicted price by 100',
        'Price is already per litre',
        'Price is already per KG',
        'Price is already per KG',
    ],
}

st.dataframe(
    pd.DataFrame(unit_data),
    use_container_width = True,
    hide_index          = True,
)

# ── 11. Model Performance ─────────────────────────────────────
st.markdown(
    '<div class="section-header">'
    '🤖 Model Performance Summary</div>',
    unsafe_allow_html=True
)

perf_col1, perf_col2 = st.columns(2)
with perf_col1:
    st.markdown("**🌲 Random Forest — Primary Model**")
    st.markdown("""
| Metric | Score |
|---|---|
| R² Score | 0.97 |
| Test MAE | ~218 ETB |
| Bias | -7.5 ETB |
| Within ±200 ETB | ~87% |
| Within ±500 ETB | ~95% |
| Metric Wins | 5 / 6 |
    """)

with perf_col2:
    st.markdown("**📈 Linear Regression — Benchmark**")
    st.markdown("""
| Metric | Score |
|---|---|
| R² Score | 0.97 |
| Test MAE | ~260 ETB |
| Bias | +1.1 ETB |
| Within ±200 ETB | ~80% |
| Within ±500 ETB | ~92% |
| Metric Wins | 1 / 6 |
    """)

st.info(
    "**Why Random Forest?** Lower MAE (218 vs 260 ETB), better "
    "accuracy bands, and stronger performance across all commodity "
    "categories. Linear Regression's only advantage was marginally "
    "lower bias (+1.1 ETB vs -7.5 ETB), but at 0.25% of average "
    "price this is negligible in practice."
)

# ── 12. Prediction History ────────────────────────────────────
if st.session_state.get('history_log'):
    st.markdown(
        '<div class="section-header">🕓 Prediction History</div>',
        unsafe_allow_html=True
    )
    history_df = pd.DataFrame(st.session_state['history_log'])
    st.dataframe(
        history_df,
        use_container_width = True,
        hide_index          = True,
    )
    if st.button("🗑️ Clear History"):
        st.session_state['history_log'] = []
        st.rerun()

# ── 13. Footer ────────────────────────────────────────────────
st.divider()
st.caption(
    "🎓 University ML Assignment · Ethiopian Food Price Forecasting · "
    "Data: WFP VAM Food Prices · Models: Linear Regression & "
    "Random Forest · Built with Streamlit · "
    "⚠️ Prices shown per unit as recorded by WFP "
    "(100 KG for grains, 1 KG or 1 Litre for others)"
)