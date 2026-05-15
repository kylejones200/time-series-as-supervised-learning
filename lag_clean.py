"""
Feature Engineering for Time Series

All transformations respect temporal order and use only available information.
"""

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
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
    # Configuration
    np.random.seed(42)

    # Generate synthetic time series
    dates = pd.date_range("2023-01-01", "2025-10-31", freq="D")
    n = len(dates)
    trend = np.linspace(100, 150, n)
    seasonal = 10 * np.sin(2 * np.pi * np.arange(n) / 365.25)
    noise = np.random.normal(0, 5, n)

    df = pd.DataFrame({"values": trend + seasonal + noise}, index=dates)

    # Temporal train/test split
    split_idx = int(len(df) * 0.9)
    train = df.iloc[:split_idx].copy()
    test = df.iloc[split_idx:].copy()

    logger.info(f"Train: {len(train)} samples | Test: {len(test)} samples")

    # Scaling: fit on train, transform both
    scaler = StandardScaler()
    train["scaled"] = scaler.fit_transform(train[["values"]])
    test["scaled"] = scaler.transform(test[["values"]])

    # Differencing
    train["diff"] = train["values"].diff()
    test["diff"] = test["values"].diff()

    # Gradients
    train["gradient"] = np.gradient(train["values"])
    test["gradient"] = np.gradient(test["values"])

    # Rolling statistics (time-safe with shift)
    train["rolling_mean"] = train["values"].shift(1).rolling(3, min_periods=1).mean()
    test["rolling_mean"] = test["values"].shift(1).rolling(3, min_periods=1).mean()

    # Lag features
    for lag in [1, 2, 7]:
        train[f"lag_{lag}"] = train["values"].shift(lag)
        test[f"lag_{lag}"] = test["values"].shift(lag)

    # Calendar features
    train["month"] = train.index.month
    train["dayofweek"] = train.index.dayofweek
    test["month"] = test.index.month
    test["dayofweek"] = test.index.dayofweek

    # Seasonal decomposition (train only)
    seasonal_model = seasonal_decompose(train["values"], period=365, model="additive")
    train["seasonal"] = seasonal_model.seasonal
    train["trend"] = seasonal_model.trend

    # Feature matrix
    features = [
        "scaled",
        "diff",
        "gradient",
        "rolling_mean",
        "lag_1",
        "lag_2",
        "lag_7",
        "month",
        "dayofweek",
    ]

    X_train = train[features].dropna()
    y_train = train.loc[X_train.index, "values"]

    X_test = test[features].dropna()
    y_test = test.loc[X_test.index, "values"]

    logger.info(f"Features: {len(features)} | Train: {len(X_train)} | Test: {len(X_test)}")

    # Visualization
    fig, axes = plt.subplots(
        3, 1, figsize=tuple(config.get("output", {}).get("figsize", [12, 8])), sharex=True
    )

    # Original values
    axes[0].plot(
        train.index, train["values"], label="Train", linewidth=1.2, color="#2c3e50"
    )
    axes[0].plot(test.index, test["values"], label="Test", linewidth=1.2, color="#e74c3c")
    axes[0].axvline(train.index[-1], color="gray", linestyle="--", alpha=0.5, linewidth=1)
    axes[0].set_ylabel("Original Values")
    axes[0].set_title("Time Series Feature Engineering", fontweight="bold")
    axes[0].legend(frameon=False, loc="upper left")

    # Scaled values
    axes[1].plot(
        train.index, train["scaled"], label="Train (Scaled)", linewidth=1.2, color="#2c3e50"
    )
    axes[1].plot(
        test.index, test["scaled"], label="Test (Scaled)", linewidth=1.2, color="#e74c3c"
    )
    axes[1].axvline(train.index[-1], color="gray", linestyle="--", alpha=0.5, linewidth=1)
    axes[1].set_ylabel("Standardized Values")
    axes[1].legend(frameon=False, loc="upper left")

    # Rolling mean
    axes[2].plot(train.index, train["values"], alpha=0.3, linewidth=1, color="#2c3e50")
    axes[2].plot(
        train.index,
        train["rolling_mean"],
        label="Train (3-day MA)",
        linewidth=1.2,
        color="#3498db",
    )
    axes[2].plot(test.index, test["values"], alpha=0.3, linewidth=1, color="#e74c3c")
    axes[2].plot(
        test.index,
        test["rolling_mean"],
        label="Test (3-day MA)",
        linewidth=1.2,
        color="#e67e22",
    )
    axes[2].axvline(train.index[-1], color="gray", linestyle="--", alpha=0.5, linewidth=1)
    axes[2].set_ylabel("Values")
    axes[2].set_xlabel("Date")
    axes[2].legend(frameon=False, loc="upper left", ncol=2)

    plt.tight_layout()
    plt.savefig("feature_engineering_synthetic_data.png", dpi=150, bbox_inches="tight")
    logger.info("Saved: feature_engineering_synthetic_data.png")


if __name__ == "__main__":
    main()
