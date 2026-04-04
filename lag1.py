from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.metrics import mean_absolute_percentage_error

# Fit an Exponential Smoothing model on the training data
# Adjust seasonal_periods and trend/seasonal type as per data characteristics
model = ExponentialSmoothing(
    train['values'],
    trend="additive",
    seasonal="additive",
    seasonal_periods=24  # Assuming daily seasonality in hourly data
)
fitted_model = model.fit()

# Forecast values for the hold-out period
forecast_values = fitted_model.forecast(steps=len(hold_out))

# Add forecast to the hold_out DataFrame for easier plotting
hold_out['forecast'] = forecast_values.values

# Calculate MAPE (Mean Absolute Percentage Error)
mape_value = mean_absolute_percentage_error(hold_out['values'], hold_out['forecast'])
print(f"MAPE: {mape_value * 100:.2f}%")

# Plot the results
plt.figure(figsize=(12, 6))

# Plot training data
plt.plot(train['date'], train['values'], label="Training Data", color='blue')

# Plot hold-out data
plt.plot(hold_out['date'], hold_out['values'], label="Hold-Out Data (Actual)", color='green')

# Plot forecasted data
plt.plot(hold_out['date'], hold_out['forecast'], label="Forecast", color='red', linestyle="--")

# Customize the plot
plt.title(f"Forecasting Hold-Out Data \n MAPE: {mape_value * 100:.2f}%")
plt.xlabel("Date")
plt.ylabel("Load Values")
plt.legend()
plt.grid(True)
plt.tight_layout()

# Save the plot
plt.savefig("forecast_holdout_ercot.png")
plt.show()