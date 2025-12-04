import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# (Optional) seaborn for heatmap & nicer plots
import seaborn as sns

OUT_DIR = "figures"
os.makedirs(OUT_DIR, exist_ok=True)

# === 1) LOAD DATASET ===
# Option A: Load from the raw GitHub link in your report bibliography
DATA_URL = "https://raw.githubusercontent.com/vannats/cw1857/refs/heads/main/fossil_fuel_conflict_dataset_2019_2025_synthetic.csv"
df = pd.read_csv(DATA_URL)

# Option B (if you uploaded CSV to Colab):
# from google.colab import files
# uploaded = files.upload()
# csv_name = next(iter(uploaded.keys()))
# df = pd.read_csv(csv_name)

df["date"] = pd.to_datetime(df["date"])
df = df.sort_values(["benchmark", "date"]).reset_index(drop=True)

df.head()
# === 2) FEATURE ENGINEERING ===
# log return per benchmark
df["log_return"] = (
    df.groupby("benchmark", group_keys=False)["price"]
      .apply(lambda s: np.log(s).diff())
)

# rolling 20-day volatility of log returns
df["vol_20"] = (
    df.groupby("benchmark", group_keys=False)["log_return"]
      .apply(lambda s: s.rolling(20).std())
)

# sentiment momentum (3-day change) & lagged GPR (per benchmark row, but indicators are date-aligned)
df["sent_mom3"] = df.groupby("benchmark", group_keys=False)["news_sentiment_-1_1"].apply(lambda s: s.diff(3))
df["gpr_lag1"]  = df.groupby("benchmark", group_keys=False)["gpr_index_proxy"].shift(1)

df.tail()
# === 3) DATASET DESCRIPTION (AUTO TEXT) ===
n_rows = len(df)
date_min = df["date"].min().date()
date_max = df["date"].max().date()
n_days  = df["date"].nunique()
benchmarks = sorted(df["benchmark"].unique().tolist())
n_bench = len(benchmarks)
commodities = sorted(df["commodity"].unique().tolist())

# pick one benchmark row per date to describe global indicators
daily_ind = (df.sort_values("benchmark")
               .drop_duplicates("date")[["date",
                                         "conflict_intensity_0_100",
                                         "news_sentiment_-1_1",
                                         "gpr_index_proxy",
                                         "vix_proxy",
                                         "global_demand_index",
                                         "shipping_disruption_0_1"]]
            )

missing_rate = df.isna().mean().sort_values(ascending=False)

dataset_text = f"""
The dataset contains {n_rows:,} observations in long format (date × benchmark).
Temporal coverage: {date_min} to {date_max} ({n_days} daily timestamps).
Benchmarks: {n_bench} ({", ".join(benchmarks)}).
Commodity groups: {", ".join(commodities)}.

Core fields:
- price (level)
- engineered: log_return, vol_20 (rolling 20-day volatility)
- predictors: conflict_intensity_0_100, news_sentiment_-1_1, gpr_index_proxy, vix_proxy,
              global_demand_index, shipping_disruption_0_1
"""

print(dataset_text)
print("\n--- Missing rate (top) ---")
print(missing_rate.head(10))

# === FIGURE 1 (Section 3.2) ===
# Multi-panel time series showing Brent/WTI/TTF prices overlaid with GPR & conflict intensity

bench_list = ["Brent", "WTI", "TTF"]
fig, axes = plt.subplots(len(bench_list), 1, figsize=(12, 9), sharex=True)

# one indicator series per date
ind = df.sort_values("benchmark").drop_duplicates("date").set_index("date")

for ax, b in zip(axes, bench_list):
    sub = df[df["benchmark"] == b].set_index("date").sort_index()

    ax.plot(sub.index, sub["price"], label=f"{b} price")
    ax.set_ylabel("Price")
    ax.set_title(f"{b} price with GPR & conflict overlays")

    ax2 = ax.twinx()
    ax2.plot(ind.index, ind["gpr_index_proxy"], linestyle="--", label="GPR proxy")
    ax2.plot(ind.index, ind["conflict_intensity_0_100"], linestyle=":", label="Conflict (0-100)")
    ax2.set_ylabel("GPR / Conflict")

    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=9)

axes[-1].set_xlabel("Date")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/Figure1_time_series_overlay.png", dpi=200)
plt.show()
# === FIGURE 2 (Section 3.2) ===
# Correlation heatmap between price returns and geopolitical indicators

# Pivot returns wide for selected benchmarks (or all if you want)
ret_wide = (df.pivot(index="date", columns="benchmark", values="log_return")
              .sort_index())

# indicators (one row per date)
ind = df.sort_values("benchmark").drop_duplicates("date").set_index("date")
ind_cols = ["conflict_intensity_0_100", "news_sentiment_-1_1", "gpr_index_proxy",
            "vix_proxy", "global_demand_index", "shipping_disruption_0_1"]

# choose a subset of benchmarks for readability
use_bench = ["Brent", "WTI", "TTF", "HenryHub", "JKM", "Newcastle"]
use_bench = [b for b in use_bench if b in ret_wide.columns]

corr_df = pd.concat([ret_wide[use_bench], ind[ind_cols]], axis=1).dropna()
corr = corr_df.corr(numeric_only=True)

plt.figure(figsize=(12, 8))
sns.heatmap(corr, annot=False, cmap="coolwarm", center=0)
plt.title("Correlation heatmap: returns vs geopolitical / macro indicators")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/Figure2_correlation_heatmap.png", dpi=200)
plt.show()
# === FIGURE 3 (Section 3.3) ===
# Scatter plots of GPR vs next-day price returns during high/low conflict regimes

brent = df[df["benchmark"] == "Brent"].copy().sort_values("date")
brent["next_ret"] = brent["log_return"].shift(-1)

# regime split by GPR quantiles (75% = high, 25% = low)
q_low  = brent["gpr_index_proxy"].quantile(0.25)
q_high = brent["gpr_index_proxy"].quantile(0.75)

low_reg  = brent[brent["gpr_index_proxy"] <= q_low].dropna(subset=["next_ret"])
high_reg = brent[brent["gpr_index_proxy"] >= q_high].dropna(subset=["next_ret"])

fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)

axes[0].scatter(low_reg["gpr_index_proxy"], low_reg["next_ret"], alpha=0.5)
axes[0].set_title("Low GPR regime (<= 25th percentile)")
axes[0].set_xlabel("GPR proxy")
axes[0].set_ylabel("Next-day log return")

axes[1].scatter(high_reg["gpr_index_proxy"], high_reg["next_ret"], alpha=0.5)
axes[1].set_title("High GPR regime (>= 75th percentile)")
axes[1].set_xlabel("GPR proxy")

plt.tight_layout()
plt.savefig(f"{OUT_DIR}/Figure3_scatter_regimes.png", dpi=200)
plt.show()
# === MODELLING FOR SECTION 3.4 ===
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.ensemble import RandomForestRegressor

# We forecast NEXT-DAY price via predicting next-day return then converting back to price
brent = df[df["benchmark"] == "Brent"].copy().sort_values("date")
brent["y_next_ret"] = brent["log_return"].shift(-1)

# lags
brent["ret_lag1"] = brent["log_return"].shift(1)
brent["ret_lag2"] = brent["log_return"].shift(2)

# features already engineered
feat_cols = [
    "ret_lag1","ret_lag2","vol_20",
    "conflict_intensity_0_100","news_sentiment_-1_1","sent_mom3",
    "gpr_index_proxy","gpr_lag1",
    "vix_proxy","global_demand_index","shipping_disruption_0_1"
]

data = brent.dropna(subset=feat_cols + ["y_next_ret", "price"]).copy()

# out-of-sample period (2024–2025) like your Figure 6 description
cutoff = pd.Timestamp("2024-01-01")
train = data[data["date"] < cutoff]
test  = data[data["date"] >= cutoff]

X_train, y_train = train[feat_cols], train["y_next_ret"]
X_test,  y_test  = test[feat_cols],  test["y_next_ret"]

# helper to convert predicted return -> predicted next-day price
true_next_price = test["price"] * np.exp(y_test)

results = []

# Naive: predict next-day price = today's price (equivalent return=0)
naive_pred_price = test["price"]
results.append({
    "model": "Naive (price_t)",
    "RMSE": np.sqrt(mean_squared_error(true_next_price, naive_pred_price)),
    "MAE":  mean_absolute_error(true_next_price, naive_pred_price)
})

# Random Forest
rf = RandomForestRegressor(n_estimators=800, max_depth=12, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
rf_pred_ret = rf.predict(X_test)
rf_pred_price = test["price"] * np.exp(rf_pred_ret)

results.append({
    "model": "Random Forest",
    "RMSE": np.sqrt(mean_squared_error(true_next_price, rf_pred_price)),
    "MAE":  mean_absolute_error(true_next_price, rf_pred_price)
})

# XGBoost (install if needed)
try:
    from xgboost import XGBRegressor
    xgb = XGBRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        random_state=42,
        objective="reg:squarederror",
        n_jobs=-1
    )
    xgb.fit(X_train, y_train)
    xgb_pred_ret = xgb.predict(X_test)
    xgb_pred_price = test["price"] * np.exp(xgb_pred_ret)

    results.append({
        "model": "XGBoost",
        "RMSE": np.sqrt(mean_squared_error(true_next_price, xgb_pred_price)),
        "MAE":  mean_absolute_error(true_next_price, xgb_pred_price)
    })
except Exception as e:
    print("XGBoost skipped:", e)

perf = pd.DataFrame(results).sort_values("RMSE")
perf
# === FIGURE 4 (Section 3.4) ===
plt.figure(figsize=(10, 5))
x = np.arange(len(perf))

plt.bar(x - 0.2, perf["RMSE"], width=0.4, label="RMSE")
plt.bar(x + 0.2, perf["MAE"],  width=0.4, label="MAE")

plt.xticks(x, perf["model"], rotation=15)
plt.ylabel("Error")
plt.title("Model performance comparison (Brent next-day price)")
plt.legend()
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/Figure4_model_performance.png", dpi=200)
plt.show()
# === FIGURE 5 (Section 3.4) ===
# Choose best among ML models we trained (prefer XGBoost if available; otherwise RF)

best_name = perf.iloc[0]["model"]

if best_name == "XGBoost":
    importances = xgb.feature_importances_
    model_name = "XGBoost"
elif best_name == "Random Forest":
    importances = rf.feature_importances_
    model_name = "Random Forest"
else:
    # if Naive is best, still show importances from XGBoost (if exists) else RF
    if "xgb" in globals():
        importances = xgb.feature_importances_
        model_name = "XGBoost (shown)"
    else:
        importances = rf.feature_importances_
        model_name = "Random Forest (shown)"

imp = pd.Series(importances, index=feat_cols).sort_values(ascending=True)

plt.figure(figsize=(10, 6))
plt.barh(imp.index, imp.values)
plt.title(f"Feature importance ({model_name})")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/Figure5_feature_importance.png", dpi=200)
plt.show()
# === FIGURE 6 (Section 3.4) ===
# Rolling evaluation on the same 2024–2025 test window: cumulative absolute error

if "xgb" in globals():
    pred_ret = xgb.predict(X_test)
    pred_price = test["price"] * np.exp(pred_ret)
    label = "XGBoost"
else:
    pred_ret = rf.predict(X_test)
    pred_price = test["price"] * np.exp(pred_ret)
    label = "Random Forest"

err = (true_next_price - pred_price).abs()
cum_err = err.cumsum()

plt.figure(figsize=(12, 5))
plt.plot(test["date"], cum_err)
plt.title(f"Rolling forecast evaluation (cumulative absolute error) — {label} (2024–2025)")
plt.xlabel("Date")
plt.ylabel("Cumulative |error|")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/Figure6_cumulative_error.png", dpi=200)
plt.show()
