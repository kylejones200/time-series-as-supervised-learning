# Time Series as Supervised Learning

**Companion Code**: 
- `supervised_learning_ts_eia_real_data.py` ✅ **Uses Real EIA Data (2001-2025)**
- `supervised_learning_ts_example.py` (synthetic data version)

**Data**: `2001-2025 Net_generation_United_States_all_sectors_monthly.csv`

## Introduction

Time series forecasting traditionally sits in its own specialized domain of statistics and analytics. However, by reframing time series problems as supervised learning tasks, we can leverage the powerful tools and techniques from the machine learning world. This chapter explores how to bridge these two domains effectively.

## Understanding the Sliding Window

At its core, the sliding window technique transforms a sequential time series problem into a format that traditional machine learning models can understand. Rather than working with the entire sequence at once, we create "windows" of data that slide across our time series, generating input-output pairs that machine learning models can learn from.

Consider a simple temperature forecasting problem. Rather than trying to predict all future temperatures at once, we might look at the last 24 hours of temperatures to predict the next hour. The sliding window approach would transform our data like this:

```python
def create_sliding_window(data, window_size, forecast_horizon=1):
    """Convert time series to supervised learning format"""
    X, y = [], []
    for i in range(len(data) - window_size - forecast_horizon + 1):
        X.append(data[i:(i + window_size)])
        y.append(data[i + window_size:i + window_size + forecast_horizon])
    return np.array(X), np.array(y)
```

This transformation creates a series of overlapping windows, where each window becomes a training example for our model. The size of the window is a crucial hyperparameter that significantly impacts model performance. Too small a window might miss important patterns, while too large a window could introduce noise and computational overhead.

## Handling Multiple Variables

Real-world time series often involve multiple variables. For instance, when forecasting energy consumption, we might have temperature, humidity, time of day, and day of week as input variables. The multivariate sliding window approach extends our basic concept to handle these multiple inputs:

```python
def create_multivariate_window(data, target_col, feature_cols, 
                               window_size, forecast_horizon=1):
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
```

When working with multiple variables, we need to carefully consider their relationships and potential interactions. Feature selection becomes crucial, as does handling different scales and units among our variables.

## Looking Further: Multi-step Forecasting

While single-step forecasting is straightforward, many real-world applications require predictions multiple steps into the future. Multi-step forecasting introduces additional complexity and uncertainty:

```python
def create_multistep_window(data, window_size, forecast_steps):
    X, y = [], []
    for i in range(len(data) - window_size - forecast_steps + 1):
        X.append(data[i:(i + window_size)])
        y.append(data[i + window_size:i + window_size + forecast_steps])
    return np.array(X), np.array(y)
```

Two main strategies exist for multi-step forecasting: **direct** and **recursive**. The direct approach predicts all future steps at once, while the recursive approach uses each prediction as input for the next prediction. Each approach has its trade-offs in terms of accuracy and error accumulation.

## Complete Example: Electricity Generation Forecasting

Let's tie these concepts together with a practical example using **real US electricity generation data from the Energy Information Administration (EIA)**.

### Using Real EIA Data (Recommended)

The companion code (`supervised_learning_ts_eia_real_data.py`) demonstrates time series forecasting with actual government data:

**Data**: 2001-2025 US monthly electricity generation
- 296 months of data
- All fuel sources tracked (coal, natural gas, nuclear, hydro)
- Shows real energy transition trends

**To run**:
```bash
python supervised_learning_ts_eia_real_data.py
```

**Key Results with Real Data**:
- **Test RMSE**: 14,808 thousand MWh (4.4% error)
- **Test R²**: 0.857 (excellent accuracy!)
- **Strong seasonal pattern**: Summer peak (403K) vs Spring low (296K)
- **12-month window**: Captures annual seasonality

**Outputs** (4 visualizations):
1. `eia_generation_trends.png`: Generation over time + fuel mix
2. `eia_supervised_learning_forecast.png`: Actual vs predicted + residuals
3. `eia_sliding_window_feature_importance.png`: Which months matter most
4. `eia_seasonal_pattern.png`: Monthly generation patterns

**Key Findings**:
1. ✓ Clear seasonal pattern driven by summer air conditioning demand
2. ✓ Energy transition visible: Coal ↓, Natural Gas ↑ (2001-2025)
3. ✓ Model achieves 85.7% variance explained (R² = 0.857)
4. ✓ Recent months have highest feature importance
5. ✓ Multi-step forecasting works well (3 months ahead)

### Synthetic Data Version

For learning/testing without data requirements:
```bash
python supervised_learning_ts_example.py
```

**Example results** (synthetic temperature data):
- Training RMSE: 0.85°C
- Test RMSE: 2.20°C  
- Cross-validation RMSE: 3.34 ± 1.46°C

**Outputs**:
- `supervised_learning_forecast.png`
- `sliding_window_feature_importance.png`

## Common Challenges and Solutions

When implementing sliding window approaches, several challenges commonly arise:

### 1. Missing Values
Missing values can disrupt our windows and require careful handling. Options include:
- Forward filling (use last known value)
- Interpolation (estimate based on surrounding values)
- Model-based imputation

### 2. Temporal Dependencies
Dependencies might extend beyond our chosen window size. Consider:
- Testing different window sizes
- Using domain knowledge to inform window selection
- Examining autocorrelation plots

### 3. Data Leakage
**Critical**: We must ensure our validation scheme respects the temporal nature of our data.

**Wrong approach** ❌:
```python
# DON'T DO THIS - shuffles temporal order!
X_train, X_test, y_train, y_test = train_test_split(X, y, shuffle=True)
```

**Correct approach** ✅:
```python
# Preserve temporal order
from sklearn.model_selection import TimeSeriesSplit

tscv = TimeSeriesSplit(n_splits=5)
for train_idx, test_idx in tscv.split(X):
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    # Train and evaluate
```

## Advanced Techniques

As we push the boundaries of sliding window approaches, several advanced techniques emerge:

### Variable Window Sizes
Capture patterns at different scales by using multiple window sizes and ensemble predictions.

### Attention Mechanisms
Help models focus on the most relevant parts of input sequences (requires deep learning frameworks).

### Hybrid Approaches
Combine sliding windows with traditional time series methods (ARIMA + ML) for improved performance.

## Best Practices

Through experience with numerous time series problems, several best practices have emerged:

1. **Choose window sizes based on domain knowledge** - If you know there's a weekly pattern, use window_size=7
2. **Always use time-series-aware cross-validation** - Never shuffle temporal data
3. **Monitor for data leakage carefully** - Ensure no future information leaks into training
4. **Consider the trade-off** - Larger windows need more data but capture longer patterns
5. **Test multiple window sizes systematically** - Don't just pick one arbitrarily

## Choosing Machine Learning Models

Different models work better for different time series problems:

### Random Forests ✓
- **Pros**: Handles non-linear relationships, robust to outliers, built-in feature importance
- **Cons**: Can't extrapolate beyond training range
- **Best for**: Short-to-medium term forecasts with complex patterns

### Gradient Boosting (XGBoost, LightGBM) ✓✓
- **Pros**: Often best accuracy, handles missing values, fast training
- **Cons**: Requires careful tuning
- **Best for**: Kaggle-style forecasting competitions

### Neural Networks (LSTM, Transformer) ✓✓✓
- **Pros**: Captures very complex patterns, automatic feature learning
- **Cons**: Requires large datasets, computationally expensive
- **Best for**: Long sequences with complex dependencies

### Linear Models (Ridge, Lasso) ✓
- **Pros**: Fast, interpretable, stable
- **Cons**: Limited to linear relationships
- **Best for**: Simple patterns, when interpretability matters

## Real-World Applications

### Energy Demand Forecasting ✅ **Real Example Available**
- **Window size**: 12 months (1 year)
- **Features**: Historical generation values (12-month sliding window)
- **Model**: Random Forest
- **Horizon**: Next 1-3 months
- **Data**: Real EIA electricity generation (2001-2025)
- **Performance**: R² = 0.857, RMSE = 4.4% of mean
- **See**: `supervised_learning_ts_eia_real_data.py`

### Stock Price Prediction
- **Window size**: 60 days
- **Features**: Open, High, Low, Close, Volume, Technical indicators
- **Model**: LSTM
- **Horizon**: Next day close price

### Weather Forecasting
- **Window size**: 72 hours
- **Features**: Temperature, pressure, humidity, wind speed, cloud cover
- **Model**: Random Forest
- **Horizon**: Next 24 hours

## Evaluation Metrics

Choose metrics appropriate for your problem:

- **RMSE (Root Mean Squared Error)**: Penalizes large errors heavily
- **MAE (Mean Absolute Error)**: Treats all errors equally
- **MAPE (Mean Absolute Percentage Error)**: Good for comparing across scales
- **R² Score**: Measures explained variance

## Conclusion

The sliding window approach bridges traditional time series analysis and modern machine learning. By converting temporal sequences into supervised learning problems, we can leverage powerful ML algorithms like Random Forests, XGBoost, and neural networks.

**Key takeaways**:
1. Sliding windows create input-output pairs from sequences
2. Window size is a critical hyperparameter
3. Always use time-series-aware validation
4. Multi-step forecasting requires careful strategy
5. Feature engineering remains important

The companion code provides two complete working examples:

1. **`supervised_learning_ts_eia_real_data.py`** ✅ **Recommended - Real Data**
   - Real EIA electricity generation data (2001-2025)
   - 296 months of actual US energy generation
   - Shows real-world energy transition trends
   - Production-ready implementation
   - 4 publication-quality visualizations

2. **`supervised_learning_ts_example.py`** (Synthetic Data)
   - For learning without data requirements
   - Generates realistic temperature patterns
   - Good for understanding concepts

Both include:
- ✓ Proper train-test splitting (respecting temporal order)
- ✓ Time series cross-validation
- ✓ Visualization
- ✓ Feature importance analysis
- ✓ Multi-step forecasting

**Start with the real EIA data example to see production-ready time series forecasting!**

### Data Source
- **EIA (US Energy Information Administration)**
- Monthly electricity generation: 2001-2025
- All sectors: Utility-scale generation
- URL: https://www.eia.gov/electricity/data/browser/

## Further Reading

- **Forecasting: Principles and Practice**: https://otexts.com/fpp3/
- **scikit-learn Time Series**: https://scikit-learn.org/
- **Pandas Time Series**: https://pandas.pydata.org/docs/user_guide/timeseries.html

