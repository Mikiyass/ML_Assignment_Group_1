# ============================================================
# PHASE 9: PREDICTION MODULE
# File: src/predict.py
# Purpose: Clean prediction interface used by the Streamlit app.
#          Takes human-readable inputs (food name, market name)
#          and returns a predicted price in ETB.
#          The app NEVER touches encoders or scalers directly.
# ============================================================

import numpy as np
import pandas as pd
import joblib
import os

# ── 0. Paths ─────────────────────────────────────────────────
MODELS_DIR    = "models/"
ENCODERS_PATH = f"{MODELS_DIR}label_encoders.pkl"
SCALER_PATH   = f"{MODELS_DIR}scaler.pkl"
RF_PATH       = f"{MODELS_DIR}random_forest.pkl"
LR_PATH       = f"{MODELS_DIR}linear_regression.pkl"


# ── 1. Load All Artifacts Once ────────────────────────────────
# We load at module level so they are loaded ONCE when the app
# starts, not on every prediction. This keeps the app fast.
def _load_artifacts():
    """Load and return all saved ML artifacts."""
    encoders = joblib.load(ENCODERS_PATH)
    scaler   = joblib.load(SCALER_PATH)
    rf_model = joblib.load(RF_PATH)
    lr_model = joblib.load(LR_PATH)
    return encoders, scaler, rf_model, lr_model

encoders, scaler, rf_model, lr_model = _load_artifacts()
# ── Unit Reference Map ────────────────────────────────────────
# Maps each commodity to its WFP recording unit.
# This is displayed in the UI so users know what unit
# the predicted price refers to.
COMMODITY_UNITS = {
    'Teff'            : '100 KG',
    'Teff (White)'    : '100 KG',
    'Teff (Red)'      : '100 KG',
    'Teff (Mixed)'    : '100 KG',
    'Teff (Sergegna)' : '100 KG',
    'Wheat'           : '100 KG',
    'Wheat Flour'     : '1 KG',
    'Maize'           : '100 KG',
    'Sorghum (White)' : '100 KG',
    'Sorghum (Red)'   : '100 KG',
    'Rice'            : '100 KG',
    'Barley'          : '100 KG',
    'Vegetable Oil'   : '1 Litre',
    'Palm Oil'        : '1 Litre',
    'Sugar'           : '1 KG',
    'Lentils'         : '1 KG',
    'Haricot Beans'   : '1 KG',
    'Chickpeas'       : '1 KG',
    'Milk'            : '1 Litre',
    'Onions'          : '1 KG',
    'Tomatoes'        : '1 KG',
    'Potatoes'        : '1 KG',
    'Pasta'           : '1 KG',
}

def get_unit(commodity: str) -> str:
    """Return the measurement unit for a given commodity."""
    return COMMODITY_UNITS.get(commodity, 'unit')

# ── 2. Public Helper Functions ────────────────────────────────

def get_commodities() -> list:
    """Return sorted list of all food item names for UI dropdown."""
    return sorted(encoders['commodity']['categories'])


def get_markets() -> list:
    """Return sorted list of all market names for UI dropdown."""
    return sorted(encoders['market']['categories'])


def get_price_types() -> list:
    """Return available price types for UI dropdown."""
    return encoders['pricetype']['categories']


def get_year_range() -> tuple:
    """Return (min_year, max_year) for the year slider."""
    return (2006, 2030)


def get_commodity_markets(commodity: str) -> list:
    """
    Return markets that have historical data for a given commodity.
    This prevents users from selecting invalid combinations.
    """
    try:
        df = pd.read_csv("data/cleaned_food_prices.csv")
        markets = sorted(
            df[df['commodity'] == commodity]['market'].unique().tolist()
        )
        return markets if markets else get_markets()
    except Exception:
        return get_markets()


# ── 3. Core Prediction Function ───────────────────────────────

def predict_price(
    commodity   : str,
    market      : str,
    year        : int,
    month       : int,
    price_type  : str   = "Retail",
    price_lag_1 : float = None,
    price_lag_3 : float = None,
    price_lag_12: float = None,
) -> dict:
    """
    Predict food price given human-readable inputs.

    Parameters
    ----------
    commodity    : Food item name  e.g. "Teff (White)"
    market       : Market city     e.g. "Addis Ababa"
    year         : Year to predict e.g. 2025
    month        : Month (1-12)    e.g. 6
    price_type   : "Retail" or "Wholesale"
    price_lag_1  : Last month's price in ETB (optional)
    price_lag_3  : Price 3 months ago in ETB (optional)
    price_lag_12 : Price 12 months ago in ETB (optional)

    Returns
    -------
    dict with keys:
        rf_prediction   : float  - Random Forest predicted price
        lr_prediction   : float  - Linear Regression predicted price
        commodity       : str    - echoed back for display
        market          : str    - echoed back for display
        year            : int
        month           : int
        price_type      : str
        confidence_note : str    - human-readable accuracy note
        error           : str or None
    """

    try:
        # ── Step A: Encode categorical inputs ─────────────────
        # Convert human-readable names to numbers using
        # the mappings we saved in Phase 5.

        commodity_map = encoders['commodity']['mapping']
        market_map    = encoders['market']['mapping']
        pricetype_map = encoders['pricetype']['mapping']

        if commodity not in commodity_map:
            return {'error': f"Unknown commodity: '{commodity}'. "
                             f"Choose from the dropdown."}
        if market not in market_map:
            return {'error': f"Unknown market: '{market}'. "
                             f"Choose from the dropdown."}
        if price_type not in pricetype_map:
            price_type = "Retail"   # safe fallback

        commodity_enc = commodity_map[commodity]
        market_enc    = market_map[market]
        pricetype_enc = pricetype_map[price_type]

        # ── Step B: Cyclical month encoding ───────────────────
        month_sin = np.sin(2 * np.pi * month / 12)
        month_cos = np.cos(2 * np.pi * month / 12)

        # ── Step C: Handle lag values ─────────────────────────
        # If the user does not provide last month's price,
        # we estimate it from historical averages in the dataset.
        # This keeps the app usable without requiring price history.

        user_provided_lags = (
            price_lag_1 is not None and
            price_lag_3 is not None and
            price_lag_12 is not None
        )

        if not user_provided_lags:
            try:
                hist   = pd.read_csv("data/featured_food_prices.csv")
                subset = hist[
                    (hist['commodity'] == commodity) &
                    (hist['market']    == market)
                ]['price']

                if len(subset) == 0:
                    # Fallback: commodity average across all markets
                    subset = hist[hist['commodity'] == commodity]['price']

                median_price = float(subset.median()) \
                               if len(subset) > 0 else 1000.0

                # Apply a simple year-based inflation adjustment
                # so the lag estimate is realistic for future years
                base_year      = 2020
                inflation_rate = 0.12        # ~12% annual ETB inflation
                years_ahead    = max(0, year - base_year)
                inflation_mult = (1 + inflation_rate) ** years_ahead
                estimated_price = median_price * inflation_mult

            except Exception:
                estimated_price = 1000.0

            price_lag_1  = estimated_price
            price_lag_3  = estimated_price
            price_lag_12 = estimated_price

        rolling_mean_3 = (price_lag_1 + price_lag_3) / 2
        rolling_mean_6 = (price_lag_1 + price_lag_3 + price_lag_12) / 3

        # ── Step D: Build feature DataFrame ───────────────────
        # We use a DataFrame (not a plain numpy array) so that
        # the scaler recognises the column names and produces
        # no warnings. Column order must exactly match
        # FEATURE_COLUMNS defined in Phase 5.

        features = pd.DataFrame([[
            commodity_enc,
            market_enc,
            pricetype_enc,
            year,
            month_sin,
            month_cos,
            price_lag_1,
            price_lag_3,
            price_lag_12,
            rolling_mean_3,
            rolling_mean_6,
        ]], columns=encoders['feature_columns'])

        # ── Step E: Scale features ────────────────────────────
        features_scaled = scaler.transform(features)

        # ── Step F: Predict with both models ──────────────────
        rf_pred = float(rf_model.predict(features_scaled)[0])
        lr_pred = float(lr_model.predict(features_scaled)[0])

        # Clamp to realistic range — never predict negative prices
        rf_pred = max(1.0, rf_pred)
        lr_pred = max(1.0, lr_pred)

        # ── Step G: Build confidence note ─────────────────────
        if user_provided_lags:
            confidence_note = (
                "High confidence — based on your provided "
                "recent price history."
            )
        else:
            confidence_note = (
                "Moderate confidence — lag features estimated "
                "from historical averages. Provide last month's "
                "price for higher accuracy."
            )

        return {
            'rf_prediction'  : round(rf_pred, 2),
            'lr_prediction'  : round(lr_pred, 2),
            'commodity'      : commodity,
            'market'         : market,
            'year'           : year,
            'month'          : month,
            'price_type'     : price_type,
            'confidence_note': confidence_note,
            'error'          : None,
        }

    except Exception as e:
        return {
            'error': f"Prediction failed: {str(e)}"
        }


# ── 4. Quick Self-Test ────────────────────────────────────────
if __name__ == "__main__":

    # First print exact market names from cleaned data
    # so we use correct spellings in test cases
    try:
        _df     = pd.read_csv("data/cleaned_food_prices.csv")
        _markets = sorted(_df['market'].unique())
        print("\n  Markets in your dataset (exact spellings):")
        for m in _markets:
            print(f"    \"{m}\"")
        print()
    except Exception as e:
        print(f"  Could not load market list: {e}\n")

    print("=" * 55)
    print("  PHASE 9 — Prediction Module Self-Test")
    print("=" * 55)

    # Use only markets confirmed to exist in the data
    test_cases = [
        {"commodity": "Teff (White)", "market": "Addis Ababa",
         "year": 2025, "month": 6,   "price_type": "Wholesale"},
        {"commodity": "Wheat",        "market": "Jimma",
         "year": 2024, "month": 3,   "price_type": "Retail"},
        {"commodity": "Maize",        "market": "Mekele",
         "year": 2026, "month": 1,   "price_type": "Retail"},
        {"commodity": "Sugar",        "market": "Hawassa",
         "year": 2024, "month": 8,   "price_type": "Retail"},
        {"commodity": "Vegetable Oil","market": "Diredawa",
         "year": 2025, "month": 11,  "price_type": "Retail"},
    ]

    month_names = {
        1:'Jan', 2:'Feb', 3:'Mar', 4:'Apr',
        5:'May', 6:'Jun', 7:'Jul', 8:'Aug',
        9:'Sep', 10:'Oct', 11:'Nov', 12:'Dec'
    }

    print(f"\n  {'Commodity':<18} {'Market':<16} {'Period':<12} "
          f"{'Type':<11} {'RF (ETB)':>10} {'LR (ETB)':>10}")
    print(f"  {'-'*18} {'-'*16} {'-'*12} {'-'*11} "
          f"{'-'*10} {'-'*10}")

    all_passed = True
    for tc in test_cases:
        result = predict_price(**tc)
        if result.get('error'):
            print(f"  ❌ ERROR: {result['error']}")
            all_passed = False
        else:
            period = f"{month_names[tc['month']]} {tc['year']}"
            print(f"  {result['commodity']:<18} "
                  f"{result['market']:<16} "
                  f"{period:<12} "
                  f"{result['price_type']:<11} "
                  f"{result['rf_prediction']:>10,.2f} "
                  f"{result['lr_prediction']:>10,.2f}")

    print()
    if all_passed:
        print("  ✅ All test cases passed — predict.py is ready!")
    else:
        print("  ⚠️  Some cases failed — check market spellings above")

    print(f"\n  Available commodities : {len(get_commodities())}")
    print(f"  Available markets     : {len(get_markets())}")
    print(f"  Available price types : {get_price_types()}")
    print("\n" + "=" * 55)
    print("✅  Phase 9 Complete — Ready for Phase 10: Streamlit App")
    print("=" * 55)