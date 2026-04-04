"""
Exponential Smoothing forecast example
Assumes train and hold_out DataFrames already exist
"""

import matplotlib.pyplot as plt
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.metrics import mean_absolute_percentage_error

plt.rcParams['figure.dpi'] = 150
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.size'] = 10
plt.rcParams['axes.spines.top'] = False
plt.rcParams['axes.spines.right'] = False

"""
Exponential Smoothing forecast example
Assumes train and hold_out DataFrames already exist
"""

import matplotlib.pyplot as plt
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.metrics import mean_absolute_percentage_error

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
plt.savefig('forecast_holdout_synthetic_data.png', dpi=150, bbox_inches='tight')
print("Saved: forecast_holdout_synthetic_data.png")