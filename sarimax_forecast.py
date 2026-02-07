import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from sklearn.metrics import mean_squared_error, mean_absolute_error
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Generate data
np.random.seed(42)
dates = pd.date_range(start='2018-01-01', end='2023-12-01', freq='MS')
n = len(dates)
temperature = 20 + 15 * np.sin(2 * np.pi * np.arange(n) / 12) + np.random.normal(0, 2, n)
trend = np.linspace(100, 120, n)
seasonal = 30 * np.sin(2 * np.pi * np.arange(n) / 12)
consumption = trend + seasonal - 0.5 * (temperature - 20) + np.random.normal(0, 5, n)

df = pd.DataFrame({'consumption': consumption, 'temperature': temperature}, index=dates)
print(f"Dataset shape: {df.shape}\n{df.head()}\n")

# Train-test split
train_size = int(len(df) * 0.8)
train, test = df[:train_size], df[train_size:]

# SARIMA model
sarima_fit = SARIMAX(train['consumption'], order=(1, 0, 1), seasonal_order=(1, 0, 1, 12)).fit(disp=False)
print(f"\nSARIMA AIC: {sarima_fit.aic:.2f}")

# SARIMAX model
sarimax_fit = SARIMAX(train['consumption'], exog=train[['temperature']], 
                      order=(1, 0, 1), seasonal_order=(1, 0, 1, 12)).fit(disp=False)
print(f"SARIMAX AIC: {sarimax_fit.aic:.2f}")

# Forecasting
sarima_pred = sarima_fit.forecast(steps=len(test))
sarimax_pred = sarimax_fit.forecast(steps=len(test), exog=test[['temperature']])

# Metrics
print(f"\nSARIMA  - RMSE: {np.sqrt(mean_squared_error(test['consumption'], sarima_pred)):.2f}, MAE: {mean_absolute_error(test['consumption'], sarima_pred):.2f}")
print(f"SARIMAX - RMSE: {np.sqrt(mean_squared_error(test['consumption'], sarimax_pred)):.2f}, MAE: {mean_absolute_error(test['consumption'], sarimax_pred):.2f}")

# Visualizations
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Time series
axes[0, 0].plot(train.index, train['consumption'], label='Train')
axes[0, 0].plot(test.index, test['consumption'], label='Actual')
axes[0, 0].plot(test.index, sarimax_pred, label='SARIMAX', linestyle='--')
axes[0, 0].set_title('Forecast vs Actual')
axes[0, 0].legend()
axes[0, 0].grid(alpha=0.3)

# ACF/PACF
plot_acf(train['consumption'], lags=24, ax=axes[0, 1])
plot_pacf(train['consumption'], lags=24, ax=axes[1, 0])

# Residuals
residuals = sarimax_fit.resid
axes[1, 1].hist(residuals, bins=20)
axes[1, 1].set_title('Residuals Distribution')

plt.tight_layout()
plt.savefig('sarimax_results.png', dpi=100)
print("\nPlot saved as 'sarimax_results.png'")
plt.show()
