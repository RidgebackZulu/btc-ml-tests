import requests
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# --- Fetch Historical Data from Cryptocompare for 5 Years ---
url = "https://min-api.cryptocompare.com/data/v2/histoday"
params = {
    "fsym": "BTC",
    "tsym": "USD",
    "limit": 1825  # roughly 5 years (~1825 days) of data
}

response = requests.get(url, params=params)
data = response.json()
if data['Response'] != 'Success':
    raise Exception("Error fetching data from Cryptocompare API")

# Create DataFrame and convert Unix timestamp to datetime.
df = pd.DataFrame(data['Data']['Data'])
df['date'] = pd.to_datetime(df['time'], unit='s')
df.set_index('date', inplace=True)
df = df[['close']].dropna()

# --- Calculate Daily Log Returns and 30-Day Rolling Annualized Volatility ---
df['log_return'] = np.log(df['close'] / df['close'].shift(1))
df.dropna(inplace=True)
rolling_window = 30
df['rolling_vol'] = df['log_return'].rolling(window=rolling_window).std() * np.sqrt(365)

# --- Smooth Out Volatility and Price Using a 30-Period EMA ---
df['vol_ema'] = df['rolling_vol'].ewm(span=30, adjust=False).mean()
df['price_ema'] = df['close'].ewm(span=30, adjust=False).mean()

# --- Compute MACD with Custom Parameters (30, 60, 30) ---
# Fast EMA: 30-day, Slow EMA: 60-day, Signal: 30-day EMA of MACD.
df['ema_fast'] = df['close'].ewm(span=30, adjust=False).mean()
df['ema_slow'] = df['close'].ewm(span=60, adjust=False).mean()
df['MACD'] = df['ema_fast'] - df['ema_slow']
df['MACD_signal'] = df['MACD'].ewm(span=30, adjust=False).mean()
df['MACD_hist'] = df['MACD'] - df['MACD_signal']

# --- Plotting the Results ---
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), sharex=True)

# Top subplot: Smoothed Price and Volatility (dual y-axes)
ax1.plot(df.index, df['vol_ema'], label='30 EMA of Annualized Volatility', color='blue', linewidth=2)
ax1.set_ylabel('Annualized Volatility (30 EMA)', fontsize=12, color='blue')
ax1.tick_params(axis='y', labelcolor='blue')

ax1_twin = ax1.twinx()
ax1_twin.plot(df.index, df['price_ema'], label='30 EMA of Price (USD)', color='red', linewidth=2, alpha=0.8)
ax1_twin.set_ylabel('Bitcoin Price (USD, 30 EMA)', fontsize=12, color='red')
ax1_twin.tick_params(axis='y', labelcolor='red')

ax1.set_title('Bitcoin Price & Volatility (30 EMA Smoothed) Over 5 Years', fontsize=16)
ax1.grid(True, linestyle='--', alpha=0.5)

# Bottom subplot: MACD, Signal, and Histogram
ax2.plot(df.index, df['MACD'], label='MACD (30-60)', color='green', linewidth=1.5)
ax2.plot(df.index, df['MACD_signal'], label='Signal (30 EMA of MACD)', color='orange', linewidth=1.5)
# Plot histogram as bars
ax2.bar(df.index, df['MACD_hist'], label='MACD Histogram', color='gray', alpha=0.4, width=2)

ax2.axhline(0, color='black', linewidth=0.8, linestyle='--')
ax2.set_ylabel('MACD', fontsize=12)
ax2.set_title('MACD (Fast=30, Slow=60, Signal=30) Over 5 Years', fontsize=16)
ax2.legend(fontsize=10)
ax2.grid(True, linestyle='--', alpha=0.5)

plt.xlabel('Date', fontsize=12)
plt.tight_layout()
plt.show()
