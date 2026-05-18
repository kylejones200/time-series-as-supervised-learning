import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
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
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    logger = logging.getLogger(__name__)
    # Ensure train and hold_out datasets are already defined
    # Assuming train and hold_out data are from the split
    # Scaling: Min-Max and Standardization (for train data only)
    scaler_minmax = MinMaxScaler()
    scaler_std = StandardScaler()
    train_values = train["values"].values.reshape(-1, 1)  # Reshape for scalers
    values_scaled_minmax = scaler_minmax.fit_transform(train_values)
    values_scaled_std = scaler_std.fit_transform(train_values)
    logger.info("Min-Max Scaled Train Values:\n", values_scaled_minmax.flatten())
    logger.info("Standardized Train Values:\n", values_scaled_std.flatten())
    # First Difference (for train data only)
    values_diff = train["values"].diff().dropna()
    logger.info("First Difference:\n", values_diff.head())
    # First and Second Derivative (Rate of Change and Acceleration) (for train data only)
    values_gradient = np.gradient(train["values"].values)
    values_acceleration = np.gradient(values_gradient)
    logger.info("First Derivative (Rate of Change):\n", values_gradient[:5])
    logger.info("Second Derivative (Acceleration):\n", values_acceleration[:5])
    # Rolling Mean (for train data only)
    rolling_mean = train["values"].rolling(window=3).mean()
    logger.info("Rolling Mean (window=3):\n", rolling_mean.head())
    # Seasonal Decomposition (for train data only)
    seasonal_decomposition = seasonal_decompose(train["values"], period=12, model="additive")
    logger.info("Seasonal Component Head:\n", seasonal_decomposition.seasonal.head())
    # Create Lagged Features and Rate of Change (for train data only)
    df_features_train = pd.DataFrame(
        {
            "value": train["values"],
            "lag_1": train["values"].shift(1),
            "lag_2": train["values"].shift(2),
            "rate_of_change": train["values"].diff(),
        }
    ).dropna()
    # Adding Time-Based Features (for train data only)
    df_features_train["month"] = train["date"].dt.month
    df_features_train["year"] = train["date"].dt.year
    logger.info("Time-Based Features (Train Data):\n", df_features_train[["month", "year"]].head())
    # Save rolling mean plot for train data
    plt.figure(figsize=tuple(config.get("output", {}).get("figsize", [10, 6])))
    plt.plot(train["date"], train["values"], label="Train Values", color="Blue")
    plt.plot(train["date"], rolling_mean, label="Rolling Mean (window=3)", color="Red")
    plt.plot(hold_out["date"], hold_out["values"], label="Hold-Out Values", color="Green")
    plt.title("Hold-Out Values")
    plt.xlabel("Date")
    plt.ylabel("Values")
    plt.legend()
    plt.grid(True)
    plt.savefig("holdout_values_ercot.png")
    plt.show()


if __name__ == "__main__":
    main()
