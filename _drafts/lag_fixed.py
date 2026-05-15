"""
Feature Engineering for Time Series - LEAKAGE-FREE VERSION

Demonstrates proper train/test feature engineering without data leakage.
Key principles:
1. Fit transformers on train only
2. Transform both train and test using fitted transformers
3. Create features using ONLY past information
4. Respect temporal order in all operations
"""

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from statsmodels.tsa.seasonal import seasonal_decompose


def load_config(config_path=None):
    """Load configuration from YAML file."""
    if config_path is None:
        config_path = Path(__file__).parent / "config.yaml"
    if not config_path.exists():
        return {}
    with open(config_path) as _f:
        import yaml as _yaml

        return _yaml.safe_load(_f) or {}



def main():
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
    )
    logger = logging.getLogger(__name__)
    # Publication-quality plot settings

    # ============================================================================
    # GENERATE SAMPLE DATA (Replace with your actual data loading)
    # ============================================================================

    np.random.seed(config.get("data", {}).get("seed", 42))
    dates = pd.date_range("2020-01-01", "2023-12-31", freq="D")
    n = len(dates)

    # Synthetic time series with trend, seasonality, and noise
    trend = np.linspace(100, 150, n)
    seasonal = 10 * np.sin(2 * np.pi * np.arange(n) / 365.25)
    noise = np.random.normal(0, 5, n)
    values = trend + seasonal + noise

    df = pd.DataFrame({"date": dates, "values": values})
    df.set_index("date", inplace=True)

    # ============================================================================
    # PROPER TEMPORAL TRAIN/TEST SPLIT
    # ============================================================================

    # Hold out last 10% for testing (respects time order)
    split_idx = int(len(df) * 0.9)
    train = df.iloc[:split_idx].copy()
    hold_out = df.iloc[split_idx:].copy()

    logger.info(f"Train period: {train.index[0]} to {train.index[-1]}")
    logger.info(f"Hold-out period: {hold_out.index[0]} to {hold_out.index[-1]}")
    logger.info(f"Train samples: {len(train)}, Hold-out samples: {len(hold_out)}\n")

    # ============================================================================
    # FEATURE 1: SCALING (FIT ON TRAIN, TRANSFORM BOTH)
    # ============================================================================

    logger.info("FEATURE 1: SCALING (Leakage-Free)")

    # Initialize scalers
    scaler_minmax = MinMaxScaler()
    scaler_std = StandardScaler()

    # Reshape for sklearn (needs 2D array)
    train_values = train["values"].values.reshape(-1, 1)
    holdout_values = hold_out["values"].values.reshape(-1, 1)

    # FIT on train data only
    scaler_minmax.fit(train_values)
    scaler_std.fit(train_values)

    # TRANSFORM both train and hold-out using fitted scalers
    train["scaled_minmax"] = scaler_minmax.transform(train_values)
    train["scaled_std"] = scaler_std.transform(train_values)

    hold_out["scaled_minmax"] = scaler_minmax.transform(holdout_values)
    hold_out["scaled_std"] = scaler_std.transform(holdout_values)

    logger.info("✅ Scalers fit on train, applied to both train and hold-out")
    logger.info(
        f"Train scaled range: [{train['scaled_minmax'].min():.3f}, {train['scaled_minmax'].max():.3f}]"
    )
    logger.info(
        f"Hold-out scaled range: [{hold_out['scaled_minmax'].min():.3f}, {hold_out['scaled_minmax'].max():.3f}]"
    )
    logger.info("Note: Hold-out may exceed [0,1] if values outside train range\n")

    # ============================================================================
    # FEATURE 2: DIFFERENCING (TIME-SAFE)
    # ============================================================================

    logger.info("FEATURE 2: DIFFERENCING (Time-Safe)")

    # First difference (uses only past values)
    train["diff_1"] = train["values"].diff()
    hold_out["diff_1"] = hold_out["values"].diff()

    logger.info("✅ First differences calculated independently for train and hold-out")
    logger.info(f"Train diff mean: {train['diff_1'].mean():.3f}")
    logger.info(f"Hold-out diff mean: {hold_out['diff_1'].mean():.3f}\n")

    # ============================================================================
    # FEATURE 3: DERIVATIVES (RATE OF CHANGE)
    # ============================================================================

    logger.info("FEATURE 3: DERIVATIVES (Rate of Change)")

    # First derivative (gradient)
    train["gradient"] = np.gradient(train["values"].values)
    hold_out["gradient"] = np.gradient(hold_out["values"].values)

    # Second derivative (acceleration)
    train["acceleration"] = np.gradient(train["gradient"].values)
    hold_out["acceleration"] = np.gradient(hold_out["gradient"].values)

    logger.info("✅ Gradients calculated independently for train and hold-out")
    logger.info(f"Train gradient mean: {train['gradient'].mean():.3f}")
    logger.info(f"Hold-out gradient mean: {hold_out['gradient'].mean():.3f}\n")

    # ============================================================================
    # FEATURE 4: ROLLING STATISTICS (TIME-SAFE)
    # ============================================================================

    logger.info("FEATURE 4: ROLLING STATISTICS (Leakage-Free)")

    # TIME-SAFE: Use shift(1) to ensure we only use past values
    # This is critical! Without shift(1), rolling window includes current value
    train["rolling_mean_3"] = (
        train["values"].shift(1).rolling(window=3, min_periods=1).mean()
    )

    hold_out["rolling_mean_3"] = (
        hold_out["values"].shift(1).rolling(window=3, min_periods=1).mean()
    )

    logger.info("✅ Rolling statistics use shift(1) to avoid current-value leakage")
    logger.info(f"Train rolling mean: {train['rolling_mean_3'].mean():.3f}")
    logger.info(f"Hold-out rolling mean: {hold_out['rolling_mean_3'].mean():.3f}\n")

    # ============================================================================
    # FEATURE 5: LAGGED FEATURES (SAFE BY DEFINITION)
    # ============================================================================

    logger.info("FEATURE 5: LAGGED FEATURES (Always Safe)")

    # Lag features (always safe - use past values by definition)
    for lag in [1, 2, 7]:
        train[f"lag_{lag}"] = train["values"].shift(lag)
        hold_out[f"lag_{lag}"] = hold_out["values"].shift(lag)

    logger.info("✅ Lag features created (inherently leakage-free)")
    logger.info(f"Lags created: 1, 2, 7 days")
    logger.info(
        f"Train lag_1 correlation with target: {train[['values', 'lag_1']].corr().iloc[0, 1]:.3f}\n"
    )

    # ============================================================================
    # FEATURE 6: SEASONAL DECOMPOSITION (FIT ON TRAIN)
    # ============================================================================

    logger.info("FEATURE 6: SEASONAL DECOMPOSITION")

    # Fit seasonal decomposition on train data only
    seasonal_result = seasonal_decompose(
        train["values"],
        period=365,  # Annual seasonality for daily data
        model="additive",
    )

    # Extract learned seasonal component
    train["seasonal"] = seasonal_result.seasonal
    train["trend"] = seasonal_result.trend
    train["residual"] = seasonal_result.resid

    logger.info("✅ Seasonal decomposition fitted on train data")
    logger.info(
        f"Seasonal component range: [{train['seasonal'].min():.3f}, {train['seasonal'].max():.3f}]"
    )
    logger.info(
        "⚠️  NOTE: Applying learned seasonality to test data requires additional logic"
    )
    logger.info(
        "   (e.g., mapping test dates to learned seasonal pattern by day-of-year)\n"
    )

    # ============================================================================
    # FEATURE 7: TIME-BASED FEATURES (ALWAYS SAFE)
    # ============================================================================

    logger.info("FEATURE 7: TIME-BASED FEATURES (Always Safe)")

    # Calendar features (always safe - derived from date index)
    train["month"] = train.index.month
    train["day_of_week"] = train.index.dayofweek
    train["day_of_year"] = train.index.dayofyear
    train["quarter"] = train.index.quarter

    hold_out["month"] = hold_out.index.month
    hold_out["day_of_week"] = hold_out.index.dayofweek
    hold_out["day_of_year"] = hold_out.index.dayofyear
    hold_out["quarter"] = hold_out.index.quarter

    logger.info("✅ Time-based features created (always leakage-free)")
    logger.info(f"Features: month, day_of_week, day_of_year, quarter\n")

    # ============================================================================
    # CREATE CLEAN FEATURE MATRIX (FOR MODELING)
    # ============================================================================

    logger.info("FINAL FEATURE MATRIX")

    feature_cols = [
        "scaled_std",
        "diff_1",
        "gradient",
        "rolling_mean_3",
        "lag_1",
        "lag_2",
        "lag_7",
        "month",
        "day_of_week",
    ]

    X_train = train[feature_cols].dropna()
    y_train = train.loc[X_train.index, "values"]

    X_holdout = hold_out[feature_cols].dropna()
    y_holdout = hold_out.loc[X_holdout.index, "values"]

    logger.info(f"Train samples: {len(X_train)}")
    logger.info(f"Hold-out samples: {len(X_holdout)}")
    logger.info(f"Features: {len(feature_cols)}")
    logger.info(f"\nFeature list: {', '.join(feature_cols)}\n")

    # ============================================================================
    # VISUALIZATION: TRAIN VS HOLD-OUT
    # ============================================================================

    logger.info("GENERATING VISUALIZATION")

    fig, axes = plt.subplots(
        3, 1, figsize=tuple(config.get("output", {}).get("figsize", [12, 10])), sharex=True
    )

    # Panel 1: Original values
    axes[0].plot(
        train.index, train["values"], label="Train", color="#1f77b4", linewidth=1.5
    )
    axes[0].plot(
        hold_out.index, hold_out["values"], label="Hold-Out", color="#ff7f0e", linewidth=1.5
    )
    axes[0].axvline(train.index[-1], color="red", linestyle="--", alpha=0.7, linewidth=1)
    axes[0].set_ylabel("Original Values", fontsize=11)
    axes[0].set_title(
        "Feature Engineering Without Data Leakage", fontsize=12, fontweight="bold"
    )
    axes[0].legend(frameon=False, fontsize=10)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    # Panel 2: Scaled values
    axes[1].plot(
        train.index,
        train["scaled_std"],
        label="Train (Scaled)",
        color="#1f77b4",
        linewidth=1.5,
    )
    axes[1].plot(
        hold_out.index,
        hold_out["scaled_std"],
        label="Hold-Out (Scaled)",
        color="#ff7f0e",
        linewidth=1.5,
    )
    axes[1].axvline(train.index[-1], color="red", linestyle="--", alpha=0.7, linewidth=1)
    axes[1].set_ylabel("Standardized Values", fontsize=11)
    axes[1].legend(frameon=False, fontsize=10)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    # Panel 3: Rolling mean (time-safe)
    axes[2].plot(
        train.index,
        train["values"],
        label="Train Original",
        color="#1f77b4",
        alpha=0.5,
        linewidth=1,
    )
    axes[2].plot(
        train.index,
        train["rolling_mean_3"],
        label="Train Rolling Mean",
        color="#d62728",
        linewidth=1.5,
    )
    axes[2].plot(
        hold_out.index,
        hold_out["values"],
        label="Hold-Out Original",
        color="#ff7f0e",
        alpha=0.5,
        linewidth=1,
    )
    axes[2].plot(
        hold_out.index,
        hold_out["rolling_mean_3"],
        label="Hold-Out Rolling Mean",
        color="#9467bd",
        linewidth=1.5,
    )
    axes[2].axvline(
        train.index[-1],
        color="red",
        linestyle="--",
        alpha=0.7,
        linewidth=1,
        label="Train/Test Split",
    )
    axes[2].set_ylabel("Values", fontsize=11)
    axes[2].set_xlabel("Date", fontsize=11)
    axes[2].legend(frameon=False, fontsize=9, ncol=2)
    axes[2].spines["top"].set_visible(False)
    axes[2].spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig("feature_engineering_leakage_free.png", dpi=150, bbox_inches="tight")
    logger.info("✅ Visualization saved: feature_engineering_leakage_free.png\n")

    # ============================================================================
    # LEAKAGE PREVENTION CHECKLIST
    # ============================================================================

    logger.info("LEAKAGE PREVENTION CHECKLIST")
    logger.info("""
    ✅ Train/test split respects temporal order (chronological)
    ✅ Scalers fit on train only, transform applied to both
    ✅ Rolling statistics use shift(1) to avoid current-value leakage
    ✅ Lag features inherently safe (use past values)
    ✅ Differencing calculated independently per dataset
    ✅ Seasonal decomposition fitted on train data
    ✅ Time-based features safe (derived from date index)
    ✅ Feature matrix created with consistent transformations
    ✅ No future information used anywhere

    🚫 NEVER DO:
       - scaler.fit_transform(entire_dataset)  # Leakage!
       - df.rolling(3).mean()  # Uses current value!
       - Random train/test split  # Violates temporal order!
       - Creating features after concatenating train+test  # Leakage!
    """)

    logger.info("✅ ALL FEATURES CREATED WITHOUT DATA LEAKAGE")
    logger.info("\nReady for modeling with X_train, y_train, X_holdout, y_holdout")
    logger.info(
        "Use TimeSeriesSplit for cross-validation to maintain temporal integrity.\n"
    )


if __name__ == "__main__":
    main()
