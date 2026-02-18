import requests
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Fetch Bitcoin data from CryptoCompare (extend to 3 years for Monthly RSI)
def fetch_bitcoin_data(days=1095):  # 3 years = 1095 days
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

# Calculate RSI
def calculate_rsi(data, period):
    delta = data.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    return rsi

# Calculate MACD
def calculate_macd(data, fast=12, slow=26, signal=9):
    ema_fast = data.ewm(span=fast, adjust=False).mean()
    ema_slow = data.ewm(span=slow, adjust=False).mean()
    macd = ema_fast - ema_slow
    signal_line = macd.ewm(span=signal, adjust=False).mean()
    return macd, signal_line

# Calculate Bollinger Bands
def calculate_bollinger_bands(data, window=20):
    sma = data.rolling(window=window).mean()
    std = data.rolling(window=window).std()
    upper = sma + (std * 2)
    lower = sma - (std * 2)
    return sma, upper, lower

# Get data
btc = fetch_bitcoin_data(days=1095)  # 3 years for more Monthly RSI data
if btc is None:
    print("Failed to fetch data. Exiting.")
    exit()

# Daily indicators
btc['RSI_Daily'] = calculate_rsi(btc['close'], 14)
btc['SMA_50'] = btc['close'].rolling(window=50).mean()
btc['SMA_200'] = btc['close'].rolling(window=200).mean()
btc['MACD'], btc['MACD_Signal'] = calculate_macd(btc['close'])
btc['BB_SMA'], btc['BB_Upper'], btc['BB_Lower'] = calculate_bollinger_bands(btc['close'])

# Weekly indicators
btc_weekly = pd.DataFrame(btc['close'].resample('W').last(), columns=['close'])
btc_weekly['RSI_Weekly'] = calculate_rsi(btc_weekly['close'], 14)

# Monthly indicators
btc_monthly = pd.DataFrame(btc['close'].resample('M').last(), columns=['close'])
btc_monthly['RSI_Monthly'] = calculate_rsi(btc_monthly['close'], 14)

# Current values
current_price = btc['close'].iloc[-1]
current_rsi_daily = btc['RSI_Daily'].iloc[-1]
current_rsi_weekly = btc_weekly['RSI_Weekly'].iloc[-1]
current_rsi_monthly = btc_monthly['RSI_Monthly'].iloc[-1]
current_sma_50 = btc['SMA_50'].iloc[-1]
current_sma_200 = btc['SMA_200'].iloc[-1]
current_macd = btc['MACD'].iloc[-1]
current_macd_signal = btc['MACD_Signal'].iloc[-1]
bb_width = (btc['BB_Upper'].iloc[-1] - btc['BB_Lower'].iloc[-1]) / btc['BB_SMA'].iloc[-1]

print(f"Current Bitcoin Price: ${current_price:,.2f}")
print(f"Daily RSI: {current_rsi_daily:.2f}, Weekly RSI: {current_rsi_weekly:.2f}, Monthly RSI: {current_rsi_monthly:.2f}")
print(f"SMA 50: ${current_sma_50:,.2f}, SMA 200: ${current_sma_200:,.2f}")
print(f"MACD: {current_macd:.2f}, Signal: {current_macd_signal:.2f}")
print(f"Bollinger Band Width: {bb_width:.4f}")

# Historical returns by RSI range
def rsi_returns(data, rsi_col, periods):
    data_clean = data.dropna()
    data_clean[f'Returns_{periods}d'] = data_clean['close'].pct_change(periods=periods)
    rsi_bins = [0, 30, 50, 70, 100]
    rsi_labels = ['Oversold (<30)', 'Neutral Low (30-50)', 'Neutral High (50-70)', 'Overbought (>70)']
    data_clean['RSI_Range'] = pd.cut(data_clean[rsi_col], bins=rsi_bins, labels=rsi_labels, include_lowest=True)
    returns = data_clean.groupby('RSI_Range', observed=True)[f'Returns_{periods}d'].mean()
    print(f"\nReturns for {periods} days by RSI Range:\n{returns}")
    return returns.fillna(0)  # Replace NaN with 0 for missing ranges

# RSI-based predictions
rsi_returns_30d = rsi_returns(btc, 'RSI_Daily', 30)
rsi_returns_90d = rsi_returns(btc_weekly, 'RSI_Weekly', 13)  # ~90 days in weeks
rsi_returns_365d = rsi_returns(btc_monthly, 'RSI_Monthly', 12)  # ~365 days in months

def predict_rsi_price(current_price, current_rsi, returns_by_rsi, period_name):
    for rsi_range, avg_return in returns_by_rsi.items():
        if rsi_range == 'Oversold (<30)' and current_rsi < 30:
            predicted_price = current_price * (1 + avg_return)
            return predicted_price, rsi_range
        elif rsi_range == 'Neutral Low (30-50)' and 30 <= current_rsi <= 50:
            predicted_price = current_price * (1 + avg_return)
            return predicted_price, rsi_range
        elif rsi_range == 'Neutral High (50-70)' and 50 <= current_rsi <= 70:
            predicted_price = current_price * (1 + avg_return)
            return predicted_price, rsi_range
        elif rsi_range == 'Overbought (>70)' and current_rsi > 70:
            predicted_price = current_price * (1 + avg_return)
            return predicted_price, rsi_range
    return current_price, "No Matching Range"  # Default to no change if no range matches

# Trend and momentum adjustments
def adjust_prediction(predicted_price, sma_50, sma_200, macd, macd_signal, bb_width):
    trend_factor = 1.0
    if pd.isna(sma_50) or pd.isna(sma_200):
        trend_factor = 1.0  # No adjustment if NaN
    elif sma_50 > sma_200:
        trend_factor += 0.05
    elif sma_50 < sma_200:
        trend_factor -= 0.05
    momentum_factor = 1.0 if (not pd.isna(macd) and not pd.isna(macd_signal) and macd > macd_signal) else 0.95
    volatility_factor = 1 + (bb_width / 2) if not pd.isna(bb_width) else 1.0
    return predicted_price * trend_factor * momentum_factor * volatility_factor

# Predictions
rsi_pred_30d, rsi_range_30d = predict_rsi_price(current_price, current_rsi_daily, rsi_returns_30d, "30-Day")
rsi_pred_90d, rsi_range_90d = predict_rsi_price(current_price, current_rsi_weekly, rsi_returns_90d, "90-Day")
rsi_pred_365d, rsi_range_365d = predict_rsi_price(current_price, current_rsi_monthly, rsi_returns_365d, "1-Year")

pred_30d = adjust_prediction(rsi_pred_30d, current_sma_50, current_sma_200, current_macd, current_macd_signal, bb_width)
pred_90d = adjust_prediction(rsi_pred_90d, current_sma_50, current_sma_200, current_macd, current_macd_signal, bb_width)
pred_365d = adjust_prediction(rsi_pred_365d, current_sma_50, current_sma_200, current_macd, current_macd_signal, bb_width)

print(f"\nPredicted 30-Day Price (RSI: {rsi_range_30d}): ${pred_30d:,.2f}")
print(f"Predicted 90-Day Price (RSI: {rsi_range_90d}): ${pred_90d:,.2f}")
print(f"Predicted 1-Year Price (RSI: {rsi_range_365d}): ${pred_365d:,.2f}")

# Plot
plt.figure(figsize=(12, 10))
plt.subplot(3, 1, 1)
plt.plot(btc.index, btc['close'], label='Price')
plt.plot(btc.index, btc['SMA_50'], label='SMA 50')
plt.plot(btc.index, btc['SMA_200'], label='SMA 200')
plt.title('Bitcoin Price and Moving Averages')
plt.legend()

plt.subplot(3, 1, 2)
plt.plot(btc.index, btc['RSI_Daily'], label='Daily RSI')
plt.axhline(70, color='red', linestyle='--')
plt.axhline(30, color='green', linestyle='--')
plt.title('Daily RSI')
plt.legend()

plt.subplot(3, 1, 3)
plt.plot(btc.index, btc['MACD'], label='MACD')
plt.plot(btc.index, btc['MACD_Signal'], label='Signal')
plt.title('MACD')
plt.legend()

plt.tight_layout()
plt.show()