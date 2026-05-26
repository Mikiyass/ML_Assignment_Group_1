# ============================================================
# PHASE 6: MODEL TRAINING
# File: src/train_model.py
# Purpose: Train Linear Regression and Random Forest, save both
# ============================================================

import pandas as pd
import numpy as np
import joblib
import os
import time
import warnings
warnings.filterwarnings('ignore')

from sklearn.linear_model    import LinearRegression
from sklearn.ensemble        import RandomForestRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing   import StandardScaler
from sklearn.metrics         import (mean_absolute_error,
                                     mean_squared_error,
                                     r2_score)
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

# ── 0. Configuration ─────────────────────────────────────────
FEATURED_DATA_PATH = "data/featured_food_prices.csv"
ENCODERS_PATH      = "models/label_encoders.pkl"
MODELS_DIR         = "models/"
REPORTS_DIR        = "notebooks/"
RANDOM_STATE       = 42

os.makedirs(MODELS_DIR,  exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)

print("=" * 65)
print("   PHASE 6: MODEL TRAINING")
print("=" * 65)

# ── 1. Load Data & Encoders ───────────────────────────────────
df       = pd.read_csv(FEATURED_DATA_PATH)
encoders = joblib.load(ENCODERS_PATH)

FEATURE_COLUMNS = encoders['feature_columns']
TARGET_COLUMN   = encoders['target_column']

print(f"\n✅ Featured data loaded : {len(df):,} rows")
print(f"   Features ({len(FEATURE_COLUMNS)}): {FEATURE_COLUMNS}")
print(f"   Target               : {TARGET_COLUMN}")

# ── 2. Prepare X and y ────────────────────────────────────────
# X = input features the model learns FROM
# y = the answer we want the model to predict (price in ETB)
X = df[FEATURE_COLUMNS].copy()
y = df[TARGET_COLUMN].copy()

print(f"\n📐 STEP 1 — Prepare feature matrix")
print(f"   X shape : {X.shape}  (rows × features)")
print(f"   y range : {y.min():,.1f} ETB  →  {y.max():,.1f} ETB")
print(f"   y mean  : {y.mean():,.1f} ETB")

# ── 3. Train / Test Split ─────────────────────────────────────
# Why split? We train on 80% of data and TEST on the remaining
# 20% the model has NEVER seen. This tells us real-world
# performance. If we tested on training data, we'd be cheating.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE
)

print(f"\n✂️  STEP 2 — Train / Test Split (80% / 20%)")
print(f"   Training rows : {len(X_train):,}")
print(f"   Testing rows  : {len(X_test):,}")

# ── 4. Feature Scaling ────────────────────────────────────────
# Why scale? Linear Regression is sensitive to feature scale.
# 'year' ranges 2006–2026, but 'month_sin' ranges -1 to +1.
# Without scaling, large-range features dominate.
# StandardScaler transforms every feature to mean=0, std=1.
#
# CRITICAL RULE: Fit the scaler on TRAIN data ONLY,
# then apply (transform) to both train and test.
# Fitting on test data = data leakage = fake good results.
scaler         = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)   # fit + transform
X_test_scaled  = scaler.transform(X_test)         # transform only

print(f"\n⚖️  STEP 3 — Feature Scaling (StandardScaler)")
print(f"   ✅ Fitted on training data only (no data leakage)")
print(f"   ✅ Applied to both train and test sets")

joblib.dump(scaler, f"{MODELS_DIR}scaler.pkl")
print(f"   💾 Scaler saved → models/scaler.pkl")

# ── 5. Evaluation Helper ──────────────────────────────────────
def evaluate_model(model, X_tr, X_te, y_tr, y_te, name):
    """Fit model, compute MAE / RMSE / R² on train and test."""
    print(f"\n{'─'*55}")
    print(f"  Training: {name}")
    print(f"{'─'*55}")

    start = time.time()
    model.fit(X_tr, y_tr)
    elapsed = time.time() - start
    print(f"  ✅ Done in {elapsed:.2f} seconds")

    y_pred_train = model.predict(X_tr)
    y_pred_test  = model.predict(X_te)

    results = {
        'name'         : name,
        'model'        : model,
        'y_pred_test'  : y_pred_test,
        'train_time'   : elapsed,
        'train_mae'    : mean_absolute_error(y_tr, y_pred_train),
        'train_rmse'   : np.sqrt(mean_squared_error(y_tr, y_pred_train)),
        'train_r2'     : r2_score(y_tr, y_pred_train),
        'test_mae'     : mean_absolute_error(y_te, y_pred_test),
        'test_rmse'    : np.sqrt(mean_squared_error(y_te, y_pred_test)),
        'test_r2'      : r2_score(y_te, y_pred_test),
    }

    print(f"\n  📊 TRAIN SET:")
    print(f"     MAE  : {results['train_mae']:>10,.2f} ETB")
    print(f"     RMSE : {results['train_rmse']:>10,.2f} ETB")
    print(f"     R²   : {results['train_r2']:>10.4f}")
    print(f"\n  📊 TEST SET (unseen data — this is what matters):")
    print(f"     MAE  : {results['test_mae']:>10,.2f} ETB  ← avg error per prediction")
    print(f"     RMSE : {results['test_rmse']:>10,.2f} ETB  ← penalises big errors more")
    print(f"     R²   : {results['test_r2']:>10.4f}        ← 1.0 = perfect, 0.0 = useless")

    return results

# ── 6. Cross-Validation Helper ────────────────────────────────
def cross_validate(model, X, y, name, cv=5):
    """5-fold CV gives a more honest performance estimate."""
    print(f"\n  🔄 5-fold Cross-Validation for {name} ...")
    scores = cross_val_score(model, X, y, cv=cv,
                             scoring='r2', n_jobs=-1)
    print(f"     R² per fold : {[round(s, 4) for s in scores]}")
    print(f"     Mean R²     : {scores.mean():.4f} (± {scores.std():.4f})")
    return scores

# ── 7. MODEL 1 — Linear Regression ───────────────────────────
print(f"\n{'='*65}")
print(f"  MODEL 1 — LINEAR REGRESSION")
print(f"{'='*65}")
print("""
  How it works:
  Finds the best straight-line relationship between features
  and price. Learns one weight (coefficient) per feature:

    price = w1×commodity + w2×market + w3×year + w4×lag_1 + ...

  Simple, fast, and explainable. Works well when price rises
  are relatively steady over time (which Ethiopia shows).
""")

lr_model   = LinearRegression()
lr_results = evaluate_model(
    lr_model,
    X_train_scaled, X_test_scaled,
    y_train, y_test,
    "Linear Regression"
)
lr_cv = cross_validate(
    LinearRegression(), X_train_scaled, y_train,
    "Linear Regression"
)
lr_results['cv_mean'] = lr_cv.mean()
lr_results['cv_std']  = lr_cv.std()

# ── 8. MODEL 2 — Random Forest ───────────────────────────────
print(f"\n{'='*65}")
print(f"  MODEL 2 — RANDOM FOREST REGRESSOR")
print(f"{'='*65}")
print("""
  How it works:
  Builds 200 decision trees, each trained on a random subset
  of the data. Each tree makes a prediction, and the final
  answer is the AVERAGE of all 200 votes.

  This "wisdom of crowds" approach handles:
  → Non-linear jumps (drought years, COVID price spikes)
  → Complex interactions (Teff in Addis behaves differently
    than Teff in Mekele)
  → Outlier robustness (one odd tree gets outvoted)
""")

rf_model = RandomForestRegressor(
    n_estimators      = 200,   # 200 trees — good accuracy/speed balance
    max_depth         = 20,    # prevents overfitting deep trees
    min_samples_split = 5,     # min samples needed to split a node
    min_samples_leaf  = 2,     # min samples allowed at a leaf
    n_jobs            = -1,    # use all CPU cores
    random_state      = RANDOM_STATE
)
rf_results = evaluate_model(
    rf_model,
    X_train_scaled, X_test_scaled,
    y_train, y_test,
    "Random Forest"
)
# Use 50 trees for CV (faster, still representative)
rf_cv = cross_validate(
    RandomForestRegressor(n_estimators=50,
                          random_state=RANDOM_STATE, n_jobs=-1),
    X_train_scaled, y_train,
    "Random Forest (CV)"
)
rf_results['cv_mean'] = rf_cv.mean()
rf_results['cv_std']  = rf_cv.std()

# ── 9. Feature Importance ─────────────────────────────────────
print(f"\n🌲 RANDOM FOREST — Feature Importance Ranking")
print("-" * 55)
importances = pd.Series(
    rf_model.feature_importances_,
    index=FEATURE_COLUMNS
).sort_values(ascending=False)

for feat, imp in importances.items():
    bar = "█" * int(imp * 60)
    print(f"   {feat:<22} {imp:.4f}  {bar}")

# ── 10. Save Both Models ──────────────────────────────────────
joblib.dump(lr_model, f"{MODELS_DIR}linear_regression.pkl")
joblib.dump(rf_model, f"{MODELS_DIR}random_forest.pkl")
print(f"\n💾 Models saved:")
print(f"   → models/linear_regression.pkl")
print(f"   → models/random_forest.pkl")

# ── 11. Comparison Charts ─────────────────────────────────────
print(f"\n📊 Generating comparison charts...")

fig, axes = plt.subplots(2, 3, figsize=(18, 11))
fig.suptitle("Phase 6 — Model Training Results",
             fontsize=16, fontweight='bold')

# Row 1: Metric bar charts
metrics     = ['test_mae', 'test_rmse', 'test_r2']
metric_lbls = ['Test MAE (ETB) ↓ lower better',
               'Test RMSE (ETB) ↓ lower better',
               'Test R² ↑ higher better']
colors      = ['#2196F3', '#FF5722']

for i, (metric, label) in enumerate(zip(metrics, metric_lbls)):
    ax   = axes[0, i]
    vals = [lr_results[metric], rf_results[metric]]
    bars = ax.bar(['Linear\nRegression', 'Random\nForest'],
                  vals, color=colors, width=0.5, edgecolor='white')
    ax.set_title(label, fontweight='bold', fontsize=11)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() * 1.01,
                f'{val:,.2f}', ha='center', fontsize=10,
                fontweight='bold')

# Row 2: Actual vs Predicted scatter plots + feature importance
y_test_arr = np.array(y_test)
sample_idx = np.random.choice(len(y_test),
                               min(600, len(y_test)), replace=False)
max_val    = max(y_test_arr.max(),
                 lr_results['y_pred_test'].max(),
                 rf_results['y_pred_test'].max())

for col_i, (res, color) in enumerate(
        zip([lr_results, rf_results], colors)):
    ax = axes[1, col_i]
    ax.scatter(y_test_arr[sample_idx],
               res['y_pred_test'][sample_idx],
               alpha=0.35, s=14, color=color)
    ax.plot([0, max_val], [0, max_val], 'r--',
            linewidth=1.5, label='Perfect prediction')
    ax.set_xlabel("Actual Price (ETB)")
    ax.set_ylabel("Predicted Price (ETB)")
    ax.set_title(f"{res['name']}: Actual vs Predicted",
                 fontweight='bold')
    ax.legend(fontsize=8)
    ax.xaxis.set_major_formatter(
        mticker.FuncFormatter(lambda x, _: f'{int(x):,}'))
    ax.yaxis.set_major_formatter(
        mticker.FuncFormatter(lambda x, _: f'{int(x):,}'))

# Feature importance
ax = axes[1, 2]
importances.plot(kind='barh', ax=ax,
                 color='seagreen', edgecolor='white')
ax.set_title("Feature Importance (Random Forest)",
             fontweight='bold')
ax.set_xlabel("Importance Score")
ax.invert_yaxis()

plt.tight_layout()
chart_path = f"{REPORTS_DIR}phase6_training_results.png"
plt.savefig(chart_path, dpi=150, bbox_inches='tight')
plt.show()
print(f"   ✅ Chart saved → {chart_path}")

# ── 12. Final Summary Table ───────────────────────────────────
winner = ("Random Forest"
          if rf_results['test_r2'] > lr_results['test_r2']
          else "Linear Regression")

print("\n" + "=" * 65)
print("   PHASE 6 — FINAL TRAINING SUMMARY")
print("=" * 65)
print(f"""
  ┌──────────────────────┬─────────────────┬─────────────────┐
  │ Metric               │ Linear Regr.    │ Random Forest   │
  ├──────────────────────┼─────────────────┼─────────────────┤
  │ Test MAE  (ETB)      │ {lr_results['test_mae']:>15,.1f} │ {rf_results['test_mae']:>15,.1f} │
  │ Test RMSE (ETB)      │ {lr_results['test_rmse']:>15,.1f} │ {rf_results['test_rmse']:>15,.1f} │
  │ Test R²              │ {lr_results['test_r2']:>15.4f} │ {rf_results['test_r2']:>15.4f} │
  │ CV R² mean           │ {lr_results['cv_mean']:>15.4f} │ {rf_results['cv_mean']:>15.4f} │
  │ Train time (s)       │ {lr_results['train_time']:>15.2f} │ {rf_results['train_time']:>15.2f} │
  └──────────────────────┴─────────────────┴─────────────────┘

  🏆 Better model by R²: {winner}

  Saved files:
  ├─ models/linear_regression.pkl
  ├─ models/random_forest.pkl
  └─ models/scaler.pkl
""")

print("=" * 65)
print("✅  Phase 6 Complete — Ready for Phase 7: Evaluation")
print("=" * 65)