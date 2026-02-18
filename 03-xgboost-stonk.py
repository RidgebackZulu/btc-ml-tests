import yfinance as yf
import pandas as pd
import numpy as np
import datetime
import time
import xgboost as xgb
from sklearn.metrics import accuracy_score
from ta.momentum import RSIIndicator, StochasticOscillator, ROCIndicator
from ta.trend import MACD

ticker = "SPY"  # Dutch Bros Inc.

# --------------------------
# 1. Download Historical Stock Data for BROS using yfinance with retry mechanism
# --------------------------
def download_data_with_retry(ticker, period="1y", interval="1d", max_retries=5, wait_seconds=60):
    attempt = 0
    df = None
    while attempt < max_retries:
        try:
            print(f"Attempt {attempt+1} to download data for {ticker}...")
            df = yf.download(ticker, period=period, interval=interval, auto_adjust=True)
            if not df.empty:
                print("Data download successful.")
                return df
            else:
                raise Exception("Empty DataFrame received.")
        except Exception as e:
            print("Error downloading data:", e)
            attempt += 1
            print(f"Waiting for {wait_seconds} seconds before retrying...")
            time.sleep(wait_seconds)
    return pd.DataFrame()  # return empty DataFrame if failed

df = download_data_with_retry(ticker, period="1y", interval="1d")
if df.empty:
    raise Exception("No data retrieved for ticker: " + ticker)

# Handle MultiIndex columns or tuple column names
if isinstance(df.columns, pd.MultiIndex):
    # If MultiIndex, take the first level (e.g., 'Open', 'High', etc.) and lowercase
    df.columns = [col[0].lower() for col in df.columns]
elif all(isinstance(col, tuple) for col in df.columns):
    # If columns are tuples, extract the first element and lowercase
    df.columns = [col[0].lower() for col in df.columns]
else:
    # If simple column names, just lowercase them
    df.columns = [col.lower() for col in df.columns]

df = df.reset_index()

# Explicitly flatten any 2D structures and convert to Series
for col in ["open", "high", "low", "close", "volume"]:
    if isinstance(df[col], pd.DataFrame) or (isinstance(df[col], np.ndarray) and df[col].ndim > 1):
        df[col] = df[col].ravel()  # Flatten to 1D array
    df[col] = pd.Series(df[col], index=df.index)  # Convert to Series

df.set_index("Date", inplace=True)
df.sort_index(inplace=True)

# --------------------------
# 2. Compute Technical Indicators on Historical Data
# --------------------------
def add_technical_indicators(data):
    data = data.copy()
    # Assume columns are already Series; no need to re-convert unless necessary
    # 14-day RSI for responsiveness
    data['RSI'] = RSIIndicator(close=data['close'], window=14).rsi()
    # MACD using default parameters (fast=12, slow=26, signal=9)
    data['MACD'] = MACD(close=data['close']).macd()
    # 14-day Rate of Change (ROC) for momentum
    data['Momentum'] = ROCIndicator(close=data['close'], window=14).roc()
    # Stochastic Oscillator with a 14-day window and 3-day smoothing
    stoch = StochasticOscillator(high=data['high'], low=data['low'], close=data['close'], window=14, smooth_window=3)
    data['Stoch_K'] = stoch.stoch()
    data['Stoch_D'] = stoch.stoch_signal()
    return data

df = add_technical_indicators(df)
df.dropna(inplace=True)

# --------------------------
# 3. Create the Target Variable
# --------------------------
# Binary target: 1 if next day's close > today's close, else 0
df['Target'] = np.where(df['close'].shift(-1) > df['close'], 1, 0)
df.dropna(inplace=True)  # Drop the last row with NaN target

# --------------------------
# 4. Prepare Data and Train XGBoost Model
# --------------------------
features = ['RSI', 'MACD', 'Momentum', 'Stoch_K', 'Stoch_D']
X = df[features]
y = df['Target']

# Use an 80/20 time-series split
split_idx = int(0.8 * len(df))
X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

model = xgb.XGBClassifier(objective='binary:logistic', eval_metric='logloss', use_label_encoder=False)
model.fit(X_train, y_train)

# Evaluate on historical test set
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print("Historical Test Accuracy: {:.2f}%".format(acc * 100))

# --------------------------
# 5. Calculate Average Percentage Changes for Simulation
# --------------------------
df['pct_change'] = df['close'].pct_change()
up_pct = df.loc[df['Target'] == 1, 'pct_change'].mean()   # Average gain on up days
down_pct = df.loc[df['Target'] == 0, 'pct_change'].mean()   # Average change on down days

print(f"Average Up Day Percentage Change: {up_pct:.4f}")
print(f"Average Down Day Percentage Change: {down_pct:.4f}")

# --------------------------
# 6. Simulate Next 90 Days Starting from Today
# --------------------------
window_size = 90
df_sim = df.copy()  # Simulation DataFrame
last_date = df_sim.index[-1]
last_close = df_sim['close'].iloc[-1]

forecast_results = []

for i in range(90):  # simulate next 90 days
    new_date = last_date + datetime.timedelta(days=1)
    
    # Get the most recent window of data and recalc indicators
    recent_data = df_sim.tail(window_size).copy()
    recent_data = add_technical_indicators(recent_data)
    recent_data.dropna(inplace=True)
    
    if recent_data.empty:
        print("Not enough data to compute indicators for simulation.")
        break
    
    # Use the last row in the recent window for prediction
    latest_features = recent_data.iloc[-1][features].values.reshape(1, -1)
    pred = model.predict(latest_features)[0]
    
    # Simulate next day's close based on prediction
    if pred == 1:
        simulated_close = last_close * (1 + up_pct)
    else:
        simulated_close = last_close * (1 + down_pct)
    
    # Simulate high and low as slight variations around close
    simulated_high = simulated_close * 1.001
    simulated_low = simulated_close * 0.999
    simulated_open = last_close  # previous close as open
    
    # Create a new row for the simulated day
    new_row = pd.DataFrame({
        'open': [simulated_open],
        'high': [simulated_high],
        'low': [simulated_low],
        'close': [simulated_close],
        'volume': [np.nan]
    }, index=[new_date])
    
    # Append the new simulated day
    df_sim = pd.concat([df_sim, new_row])
    
    # Record forecast details
    forecast_results.append({
        'Date': new_date.strftime('%Y-%m-%d'),
        'Predicted_Movement': pred,  # 1 for upward, 0 for downward/no move
        'Simulated_Close': simulated_close
    })
    
    # Update for next iteration
    last_date = new_date
    last_close = simulated_close

forecast_df = pd.DataFrame(forecast_results)
print("\nForecast for the Next 90 Days (starting from today):")
print(forecast_df)