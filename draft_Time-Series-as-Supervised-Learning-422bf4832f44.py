# Description: Short example for Time Series as Supervised Learning.



from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit
import logging
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)




def create_sliding_window(data, window_size, forecast_horizon=1):
    """
    Create sliding windows from time series data.
    
    Parameters:
    -----------
    data : array-like
        Time series data
    window_size : int
        Number of past observations to use as input
    forecast_horizon : int
        Number of future observations to predict
        
    Returns:
    --------
    X : ndarray
        Input features (n_samples, window_size)
    y : ndarray
        Target values (n_samples, forecast_horizon)
    """
    X, y = [], []
    for i in range(len(data) - window_size - forecast_horizon + 1):
        X.append(data[i:(i + window_size)])
        y.append(data[i + window_size:i + window_size + forecast_horizon])
    return np.array(X), np.array(y)



def create_multivariate_window(data, target_col, feature_cols, 
                               window_size, forecast_horizon=1):
    """
    Create multivariate sliding windows from time series data.
    
    Parameters:
    -----------
    data : DataFrame
        Time series data with multiple columns
    target_col : str
        Name of the target column to predict
    feature_cols : list
        List of feature column names to use as inputs
    window_size : int
        Number of past time steps to use as input
    forecast_horizon : int
        Number of future time steps to predict
        
    Returns:
    --------
    X : ndarray
        Input features (n_samples, window_size, n_features)
    y : ndarray
        Target values (n_samples, forecast_horizon)
    """
    X, y = [], []
    for i in range(len(data) - window_size - forecast_horizon + 1):
        # Features window
        features = data[feature_cols].iloc[i:(i + window_size)].values
        # Target window
        target = data[target_col].iloc[i + window_size:
                                       i + window_size + forecast_horizon].values
        X.append(features)
        y.append(target)
    return np.array(X), np.array(y)

def create_multistep_window(data, window_size, forecast_steps):
    """
    Create sliding windows for multi-step forecasting.
    
    Parameters:
    -----------
    data : array-like
        Time series data
    window_size : int
        Number of past observations to use as input
    forecast_steps : int
        Number of future steps to predict
        
    Returns:
    --------
    X : ndarray
        Input features (n_samples, window_size)
    y : ndarray
        Target values (n_samples, forecast_steps)
    """
    X, y = [], []
    for i in range(len(data) - window_size - forecast_steps + 1):
        X.append(data[i:(i + window_size)])
        y.append(data[i + window_size:i + window_size + forecast_steps])
    return np.array(X), np.array(y)



def create_features(df):
    """Create time-based features from datetime index."""
    df = df.copy()
    df['hour'] = df.index.hour
    df['dayofweek'] = df.index.dayofweek
    df['month'] = df.index.month
    df['year'] = df.index.year
    return df


def create_sequence_features(data, window_size, forecast_horizon):
    """
    Create sequence features for time series forecasting.
    
    Parameters:
    -----------
    data : DataFrame
        Time series data with datetime index
    window_size : int
        Number of past time steps to use
    forecast_horizon : int
        Number of future steps to predict
        
    Returns:
    --------
    X : ndarray
        Input features (n_samples, window_size, n_features)
    y : ndarray
        Target values (n_samples, forecast_horizon)
    """
    X, y = [], []
    features = ['temp', 'hour', 'dayofweek', 'month']
    
    for i in range(len(data) - window_size - forecast_horizon + 1):
        X.append(data[features].iloc[i:(i + window_size)].values)
        y.append(data['temp'].iloc[i + window_size:
                                    i + window_size + forecast_horizon].values)
    return np.array(X), np.array(y)

def evaluate_forecast(X, y, model):
    """
    Evaluate forecasting model using time series cross-validation.
    
    Parameters:
    -----------
    X : ndarray
        Input features
    y : ndarray
        Target values
    model : sklearn estimator
        Model to evaluate
        
    Returns:
    --------
    float
        Mean RMSE across all folds
    """
    tscv = TimeSeriesSplit(n_splits=5)
    scores = []
    
    for train_idx, test_idx in tscv.split(X):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        score = mean_squared_error(y_test, predictions, squared=False)
        scores.append(score)
    
    return np.mean(scores)

"""
Complete Time Series as Supervised Learning Example
"""


def generate_temperature_data(n_days=365):
    """Generate synthetic temperature time series data."""
    np.random.seed(42)
    dates = pd.date_range(start='2023-01-01', periods=n_days, freq='D')
    
    # Create realistic temperature pattern with seasonality
    day_of_year = dates.dayofyear
    base_temp = 20 + 10 * np.sin(2 * np.pi * day_of_year / 365)
    trend = np.linspace(0, 2, n_days)  # Slight warming trend
    noise = np.random.normal(0, 3, n_days)
    
    temperature = base_temp + trend + noise
    
    df = pd.DataFrame({
        'temp': temperature,
        'date': dates
    })
    df.set_index('date', inplace=True)
    
    # Add time-based features
    df['hour'] = 12  # Assume noon readings
    df['dayofweek'] = df.index.dayofweek
    df['month'] = df.index.month
    df['dayofyear'] = df.index.dayofyear
    
    return df


def create_sliding_window(data, window_size, forecast_horizon=1):
    """Create sliding windows from time series data."""
    X, y = [], []
    for i in range(len(data) - window_size - forecast_horizon + 1):
        X.append(data[i:(i + window_size)])
        y.append(data[i + window_size:i + window_size + forecast_horizon])
    return np.array(X), np.array(y)


def create_multivariate_window(data, target_col, feature_cols, 
                               window_size, forecast_horizon=1):
    """Create multivariate sliding windows."""
    X, y = [], []
    for i in range(len(data) - window_size - forecast_horizon + 1):
        features = data[feature_cols].iloc[i:(i + window_size)].values
        target = data[target_col].iloc[i + window_size:
                                       i + window_size + forecast_horizon].values
        X.append(features)
        y.append(target)
    return np.array(X), np.array(y)


def evaluate_forecast(X, y, model, n_splits=5):
    """Evaluate model using time series cross-validation."""
    tscv = TimeSeriesSplit(n_splits=n_splits)
    scores = []
    
    for train_idx, test_idx in tscv.split(X):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        
        # Reshape for RandomForest (expects 2D input)
        n_samples_train, window_size, n_features = X_train.shape
        X_train_2d = X_train.reshape(n_samples_train, -1)
        n_samples_test = X_test.shape[0]
        X_test_2d = X_test.reshape(n_samples_test, -1)
        
        model.fit(X_train_2d, y_train.ravel())
        predictions = model.predict(X_test_2d)
        score = mean_squared_error(y_test.ravel(), predictions, squared=False)
        scores.append(score)
    
    return scores


def main(plot: bool = False):
    """Run complete example."""
    logger.info("=" * 60)
    logger.info("Time Series as Supervised Learning - Complete Example")
    logger.info("=" * 60)
    
    # Generate data
    logger.info("\n1. Generating synthetic temperature data...")
    df = generate_temperature_data(n_days=365)
    logger.info(f"   Generated {len(df)} days of data")
    logger.info(f"   Temperature range: {df['temp'].min():.1f}°C to {df['temp'].max():.1f}°C")
    
    # Univariate example
    logger.info("\n2. Univariate sliding window example...")
    window_size = 7
    forecast_horizon = 1
    
    X_uni, y_uni = create_sliding_window(
        df['temp'].values, 
        window_size=window_size, 
        forecast_horizon=forecast_horizon
    )
    logger.info(f"   Created {len(X_uni)} samples")
    logger.info(f"   Input shape: {X_uni.shape}")
    logger.info(f"   Output shape: {y_uni.shape}")
    
    # Multivariate example
    logger.info("\n3. Multivariate sliding window example...")
    feature_cols = ['temp', 'dayofweek', 'month', 'dayofyear']
    target_col = 'temp'
    
    X_multi, y_multi = create_multivariate_window(
        df, 
        target_col=target_col,
        feature_cols=feature_cols,
        window_size=window_size,
        forecast_horizon=forecast_horizon
    )
    logger.info(f"   Created {len(X_multi)} samples")
    logger.info(f"   Input shape: {X_multi.shape}")
    logger.info(f"   Output shape: {y_multi.shape}")
    
    # Model training and evaluation
    logger.info("\n4. Training and evaluating model...")
    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    
    # Reshape for RandomForest
    n_samples, window_size, n_features = X_multi.shape
    X_reshaped = X_multi.reshape(n_samples, -1)
    y_reshaped = y_multi.ravel()
    
    # Time series split
    tscv = TimeSeriesSplit(n_splits=5)
    scores = []
    
    for fold, (train_idx, test_idx) in enumerate(tscv.split(X_reshaped), 1):
        X_train, X_test = X_reshaped[train_idx], X_reshaped[test_idx]
        y_train, y_test = y_reshaped[train_idx], y_reshaped[test_idx]
        
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        rmse = mean_squared_error(y_test, predictions, squared=False)
        mae = mean_absolute_error(y_test, predictions)
        scores.append(rmse)
        
        logger.info(f"   Fold {fold}: RMSE = {rmse:.2f}°C, MAE = {mae:.2f}°C")
    
    logger.info(f"\n   Average RMSE: {np.mean(scores):.2f}°C ± {np.std(scores):.2f}°C")
    
    # Visualization
    logger.info("\n5. Creating visualization...")
    if plot:
        fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    
    # Plot original time series
        axes[0].plot(df.index, df['temp'], alpha=0.7, label='Temperature')
        axes[0].set_title('Original Temperature Time Series')
        axes[0].set_xlabel('Date')
        axes[0].set_ylabel('Temperature (°C)')
        axes[0].legend()
        # Plot predictions vs actual for last fold
        train_idx, test_idx = list(tscv.split(X_reshaped))[-1]
        X_train_final = X_reshaped[train_idx]
        X_test_final = X_reshaped[test_idx]
        y_train_final = y_reshaped[train_idx]
        y_test_final = y_reshaped[test_idx]
    
        model.fit(X_train_final, y_train_final)
        predictions_final = model.predict(X_test_final)
    
        test_dates = df.index[test_idx + window_size]
        axes[1].plot(test_dates, y_test_final, 'o-', label='Actual', alpha=0.7)
        axes[1].plot(test_dates, predictions_final, 's-', label='Predicted', alpha=0.7)
        axes[1].set_title('Forecast Performance (Last Fold)')
        axes[1].set_xlabel('Date')
        axes[1].set_ylabel('Temperature (°C)')
        axes[1].legend()
        plt.tight_layout()
        plt.savefig('time_series_supervised_learning.png', dpi=300)
        plt.close()
    logger.info("   Saved visualization to 'time_series_supervised_learning.png'")
    
    logger.info("\n" + "=" * 60)
    logger.info("Example completed successfully!")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
