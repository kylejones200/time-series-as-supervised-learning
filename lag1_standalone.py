"""
Exponential Smoothing forecast example with synthetic data
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.metrics import mean_absolute_percentage_error

plt.rcParams['figure.dpi'] = 150
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.size'] = 10
plt.rcParams['axes.spines.top'] = False
plt.rcParams['axes.spines.right'] = False
np.random.seed(42)

# Generate synthetic hourly data with daily seasonality
dates = pd.date_range('2023-01-01', '2023-12-31', freq='H')
n = len(dates)
trend = np.linspace(5000, 6000, n)
daily_seasonal = 500 * np.sin(2 * np.pi * np.arange(n) / 24)
noise = np.random.normal(0, 200, n)

df = pd.DataFrame({
    'date': dates,
    'values': trend + daily_seasonal + noise
})

# Train/test split
split_idx = int(len(df) * 0.9)
train = df.iloc[:split_idx].copy()
hold_out = df.iloc[split_idx:].copy()

print(f"Train: {len(train)} samples | Test: {len(hold_out)} samples")

# Fit model
model = ExponentialSmoothing(
    train['values'],
    trend='additive',
    seasonal='additive',
    seasonal_periods=24
)
fitted_model = model.fit()

# Forecast
forecast = fitted_model.forecast(steps=len(hold_out))
hold_out['forecast'] = forecast.values

# Evaluate
mape = mean_absolute_percentage_error(hold_out['values'], hold_out['forecast'])
print(f"MAPE: {mape * 100:.2f}%")

# Visualize
fig, ax = plt.subplots(figsize=(12, 5))

ax.plot(train['date'], train['values'], label='Train', color='#2c3e50', linewidth=1.2)
ax.plot(hold_out['date'], hold_out['values'], label='Test (Actual)', color='#27ae60', linewidth=1.2)
ax.plot(hold_out['date'], hold_out['forecast'], label='Forecast', color='#e74c3c', 
        linestyle='--', linewidth=1.2)

ax.set_title(f'Exponential Smoothing Forecast (MAPE: {mape * 100:.2f}%)', fontweight='bold')
ax.set_xlabel('Date')
ax.set_ylabel('Values')
ax.legend(frameon=False)

plt.tight_layout()
plt.savefig('forecast_holdout_clean.png', dpi=150, bbox_inches='tight')
print("Saved: forecast_holdout_clean.png")

