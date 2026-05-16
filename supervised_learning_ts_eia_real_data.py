"""
Time Series as Supervised Learning - EIA Electricity Generation
Sliding window approach with Random Forest for monthly generation forecasting
"""

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit


def load_config(config_path=None):
    """Load configuration from YAML file."""
    if config_path is None:
        config_path = Path(__file__).parent / "config.yaml"
    if not config_path.exists():
        return {}
    with open(config_path) as _f:
        import yaml as _yaml

        return _yaml.safe_load(_f) or {}


logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)
np.random.seed(42)


def create_features(series, window_size=12):
    """Create lagged features for supervised learning."""
    X, y = [], []
    for i in range(len(series) - window_size):
        X.append(series[i : i + window_size])
        y.append(series[i + window_size])
    return np.array(X), np.array(y)


def plot_results(dates, actual, predicted, title, filename, plot: bool = False):
    """Plot actual vs predicted with residuals."""
    if plot:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))

        # Predictions
        ax1.plot(dates, actual, label="Actual", linewidth=2, alpha=0.8)
        ax1.plot(
            dates, predicted, label="Predicted", linewidth=2, alpha=0.8, linestyle="--"
        )
        ax1.set_title(title)
        ax1.set_ylabel("Generation (thousand MWh)")
        ax1.legend()

        # Residuals
        residuals = actual - predicted
        ax2.scatter(predicted, residuals, alpha=0.6)
        ax2.axhline(y=0, color="r", linestyle="--", alpha=0.7)
        ax2.set_xlabel("Predicted (thousand MWh)")
        ax2.set_ylabel("Residuals")
        ax2.set_title("Residual Plot")

        plt.tight_layout()
        plt.savefig(filename, dpi=150, bbox_inches="tight")
        plt.close()


# Load data
df = pd.read_csv("2001-2025 Net_generation_United_States_all_sectors_monthly.csv")
df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date").reset_index(drop=True)

# Use total generation
generation = df["all fuels (utility-scale) thousand megawatthours"].values

# Create features with 12-month window
window_size = 12
X, y = create_features(generation, window_size)

# Split: train on data before 2021, test on 2021+
# This ensures no leakage and realistic forecasting scenario
train_end_idx = len(df[df["Date"] < "2021-01-01"]) - window_size
X_train, X_test = X[:train_end_idx], X[train_end_idx:]
y_train, y_test = y[:train_end_idx], y[train_end_idx:]

logger.info(f"Training samples: {len(X_train)} (2001-2020)")
logger.info(f"Test samples: {len(X_test)} (2021-2025)")

# Train model
model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

# Predictions
y_pred_train = model.predict(X_train)
y_pred_test = model.predict(X_test)

# Metrics
train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
test_mae = mean_absolute_error(y_test, y_pred_test)
test_r2 = r2_score(y_test, y_pred_test)

logger.info(f"\nTrain RMSE: {train_rmse:,.0f}")
logger.info(f"Test RMSE:  {test_rmse:,.0f} ({test_rmse / y.mean() * 100:.1f}%)")
logger.info(f"Test MAE:   {test_mae:,.0f}")
logger.info(f"Test R²:    {test_r2:.3f}")

# Time series CV
tscv = TimeSeriesSplit(n_splits=config.get('cv', {}).get('n_splits', 5))
cv_scores = []
for train_idx, val_idx in tscv.split(X_train):
    cv_model = RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1)
    cv_model.fit(X_train[train_idx], y_train[train_idx])
    cv_pred = cv_model.predict(X_train[val_idx])
    cv_scores.append(np.sqrt(mean_squared_error(y_train[val_idx], cv_pred)))

logger.info(f"\nCV RMSE: {np.mean(cv_scores):,.0f} ± {np.std(cv_scores):,.0f}")

# Get test dates (accounting for window)
test_dates = df["Date"].iloc[
    window_size + train_end_idx : window_size + train_end_idx + len(y_test)
]

# Plot results
plot_results(
    test_dates,
    y_test,
    y_pred_test,
    "US Electricity Generation Forecast (2021-2025)",
    "eia_supervised_forecast.png",
)

# Feature importance
importances = model.feature_importances_
feature_names = [f"T-{window_size - i}" for i in range(window_size)]

fig, ax = plt.subplots(figsize=tuple(config.get("output", {}).get("figsize", [10, 6])))
ax.barh(feature_names, importances)
ax.set_xlabel("Importance")
ax.set_title("Feature Importance by Lag")
plt.tight_layout()
plt.savefig("eia_feature_importance.png", dpi=150, bbox_inches="tight")
plt.close()

# Seasonal pattern
df["month"] = df["Date"].dt.month
monthly_avg = df.groupby("month")[
    "all fuels (utility-scale) thousand megawatthours"
].mean()

fig, ax = plt.subplots(figsize=tuple(config.get("output", {}).get("figsize", [10, 6])))
months = [
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
]
ax.bar(range(1, 13), monthly_avg.values, alpha=0.7)
ax.set_xticks(range(1, 13))
ax.set_xticklabels(months)
ax.set_ylabel("Average Generation (thousand MWh)")
ax.set_title("Average US Electricity Generation by Month (2001-2025)")
plt.tight_layout()
plt.savefig("eia_seasonal_pattern.png", dpi=150, bbox_inches="tight")
plt.close()

# Fuel mix trend
fig, ax = plt.subplots(figsize=(12, 6))
ax.plot(df["Date"], df["coal thousand megawatthours"], label="Coal", alpha=0.8)
ax.plot(
    df["Date"], df["natural gas thousand megawatthours"], label="Natural Gas", alpha=0.8
)
ax.plot(df["Date"], df["nuclear thousand megawatthours"], label="Nuclear", alpha=0.8)
ax.plot(
    df["Date"],
    df["conventional hydroelectric thousand megawatthours"],
    label="Hydro",
    alpha=0.8,
)
ax.set_ylabel("Generation (thousand MWh)")
ax.set_title("US Electricity Generation by Fuel Source (2001-2025)")
ax.legend()
plt.tight_layout()
plt.savefig("eia_fuel_mix.png", dpi=150, bbox_inches="tight")
plt.close()

logger.info(
    "\nOutputs: eia_supervised_forecast.png, eia_feature_importance.png, eia_seasonal_pattern.png, eia_fuel_mix.png"
)
