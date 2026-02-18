import requests
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime

# --- Fetch Historical Data from Cryptocompare for 5 Years ---
# Five years is roughly 5 * 365 = 1825 days.
url = "https://min-api.cryptocompare.com/data/v2/histoday"
params = {
    "fsym": "BTC",
    "tsym": "USD",
    "limit": 1825  # approximately 1825 days of data (~5 years)
}

response = requests.get(url, params=params)
data = response.json()

if data['Response'] != 'Success':
    raise Exception("Error fetching data from Cryptocompare API")

# Convert the returned list of daily bars into a DataFrame.
df = pd.DataFrame(data['Data']['Data'])
df['date'] = pd.to_datetime(df['time'], unit='s')
df.set_index('date', inplace=True)

# We'll use the closing price.
df = df[['close']].dropna()

# --- Compute Daily Log Returns and 30-Day Rolling Annualized Volatility ---
df['log_return'] = np.log(df['close'] / df['close'].shift(1))
df.dropna(inplace=True)

rolling_window = 30
# Calculate the standard deviation of daily returns over a 30-day window and annualize it.
df['rolling_vol'] = df['log_return'].rolling(window=rolling_window).std() * np.sqrt(365)

# --- Plot Price and Volatility on the Same Chart with Dual Axes ---
plt.figure(figsize=(14, 7))

# Primary axis: 30-Day Rolling Annualized Volatility
ax1 = plt.gca()
ax1.plot(df.index, df['rolling_vol'], label='30-Day Rolling Annualized Volatility', color='blue', linewidth=2)
ax1.set_ylabel('Annualized Volatility', fontsize=14, color='blue')
ax1.tick_params(axis='y', labelcolor='blue')

# Secondary axis: Bitcoin Daily Price
ax2 = ax1.twinx()
ax2.plot(df.index, df['close'], label='Bitcoin Price (USD)', color='red', linewidth=2, alpha=0.7)
ax2.set_ylabel('Price (USD)', fontsize=14, color='red')
ax2.tick_params(axis='y', labelcolor='red')

plt.title('Bitcoin Daily Price & 30-Day Rolling Annualized Volatility (5-Year History)', fontsize=16)
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()
