import requests
import pandas as pd
import numpy as np
from ta.momentum import RSIIndicator
from ta.volatility import BollingerBands
import matplotlib.pyplot as plt

# For XGBoost
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

# For Prophet
from prophet import Prophet

# --- Data Fetching & Preprocessing ---
def fetch_bitcoin_data(days=1095):
    url = "https://min-api.cryptocompare.com/data/v2/histoday"
    params = {'fsym': 'BTC', 'tsym': 'USD', 'limit': days - 1}
    response = requests.get(url, params=params)
    data = response.json()
    if data['Response'] != 'Success':
        print("API Error:", data)
        return None
    prices = pd.DataFrame(data['Data']['Data'])
    prices['timestamp'] = pd.to_datetime(prices['time'], unit='s')
    prices.set_index('timestamp', inplace=True)
    return prices[['close']]

df = fetch_bitcoin_data(1200)
df.rename(columns={'close': 'Price'}, inplace=True)
df['RSI'] = RSIIndicator(df['Price'], window=14).rsi()
# Rolling volatility as % (annualized)
df['Volatility'] = df['Price'].pct_change().rolling(window=14).std() * np.sqrt(365)
df = df.dropna().reset_index()

# --- Strategy 1: XGBoost with Lagged Features ---
def make_lagged_features(df, target_shift=30, lags=30):
    data = df.copy()
    for lag in range(1, lags+1):
        data[f'Price_lag_{lag}'] = data['Price'].shift(lag)
        data[f'RSI_lag_{lag}'] = data['RSI'].shift(lag)
        data[f'Vol_lag_{lag}'] = data['Volatility'].shift(lag)
    data['Target'] = data['Price'].shift(-target_shift)
    data = data.dropna()
    return data

ml_data = make_lagged_features(df, target_shift=30, lags=30)
features = [col for col in ml_data.columns if 'lag' in col]
X = ml_data[features].values
y = ml_data['Target'].values

# Split for validation (last 90 for OOS validation)
X_train, X_val = X[:-90], X[-90:]
y_train, y_val = y[:-90], y[-90:]

xgb = XGBRegressor(n_estimators=200, max_depth=5, learning_rate=0.05, random_state=42)
xgb.fit(X_train, y_train)
y_pred = xgb.predict(X_val)

print("XGBoost RMSE (last 90 samples):", np.sqrt(mean_squared_error(y_val, y_pred)))

# Predict next 30 days from the most recent known values
latest_row = ml_data.iloc[-1][features].values.reshape(1, -1)
xgb_30day_pred = xgb.predict(latest_row)[0]

# --- Strategy 2: Prophet with RSI & Volatility Regressors ---
prophet_df = df[['timestamp','Price','RSI','Volatility']].rename(
    columns={'timestamp':'ds','Price':'y'})
prophet = Prophet(daily_seasonality=True, yearly_seasonality=True)
prophet.add_regressor('RSI')
prophet.add_regressor('Volatility')
prophet.fit(prophet_df)

future = prophet.make_future_dataframe(periods=120)
# Add future RSI & volatility (here, extend last known value)
future['RSI'] = list(df['RSI']) + [df['RSI'].iloc[-1]]*120
future['Volatility'] = list(df['Volatility']) + [df['Volatility'].iloc[-1]]*120

forecast = prophet.predict(future)

# --- Plotting ---
plt.figure(figsize=(16,7))
plt.plot(df['timestamp'], df['Price'], label="Actual BTC Price")
plt.plot(df['timestamp'].iloc[-90:], y_pred, label="XGBoost 30-day Ahead Prediction", linestyle='--')
plt.axhline(xgb_30day_pred, color='red', linestyle=':', label='XGBoost Next 30-day Forecast', alpha=0.7)
plt.plot(forecast['ds'], forecast['yhat'], label="Prophet Forecast", alpha=0.7)
plt.xlabel("Date")
plt.ylabel("BTC Price")
plt.legend()
plt.title("BTC Price: Actual vs XGBoost and Prophet Forecasts")
plt.show()

# Show Prophet next 30, 90, 120 day price forecast
print("\nProphet Next 30-day Price:", forecast['yhat'].iloc[-120])
print("Prophet Next 90-day Price:", forecast['yhat'].iloc[-30])
print("Prophet Next 120-day Price:", forecast['yhat'].iloc[-1])
print("XGBoost Next 30-day Price:", xgb_30day_pred)
