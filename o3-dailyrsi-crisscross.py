import requests
import pandas as pd
import numpy as np
from scipy.signal import find_peaks

# --- Fetch Historical Data from Cryptocompare ---
url = "https://min-api.cryptocompare.com/data/v2/histoday"
params = {
    "fsym": "BTC",
    "tsym": "USD",
    "limit": 180  # approximately 6 months of data
}

response = requests.get(url, params=params)
data = response.json()

if data['Response'] != 'Success':
    raise Exception("Error fetching data from Cryptocompare API")

# Create DataFrame from daily bars.
df = pd.DataFrame(data['Data']['Data'])
df['date'] = pd.to_datetime(df['time'], unit='s')
df.set_index('date', inplace=True)
df.dropna(inplace=True)

# --- Calculate Stochastic Oscillator (%K and %D) ---
lookback = 14  # 14-day lookback for %K
df['Lowest_Low'] = df['low'].rolling(window=lookback).min()
df['Highest_High'] = df['high'].rolling(window=lookback).max()
df['%K'] = 100 * (df['close'] - df['Lowest_Low']) / (df['Highest_High'] - df['Lowest_Low'])
df['%D'] = df['%K'].rolling(window=3).mean()

df.dropna(subset=['%K', '%D'], inplace=True)

# --- Analyze the Last 90 Days ---
df_last90 = df.tail(90).copy()

# Use scipy's find_peaks to locate local maxima in %K.
# Adjust 'distance' parameter if needed to avoid counting noise.
peaks, _ = find_peaks(df_last90['%K'], distance=3)
# Optionally, you can also find troughs (by finding peaks in -%K)
troughs, _ = find_peaks(-df_last90['%K'], distance=3)

# Calculate the time differences (in days) between consecutive peaks.
if len(peaks) > 1:
    # Convert the index (timestamps) to numeric (in days)
    peak_dates = df_last90.iloc[peaks].index
    # Calculate differences in days:
    peak_intervals = np.diff(peak_dates.astype(np.int64)) / 1e9 / (3600 * 24)
    avg_cycle_period = np.mean(peak_intervals)  # average days per cycle
    frequency = 1 / avg_cycle_period         # cycles per day
else:
    avg_cycle_period = np.nan
    frequency = np.nan

print(f"Number of %K peaks over the last 90 days: {len(peaks)}")
print(f"Average cycle period (days between peaks): {avg_cycle_period:.2f}")
print(f"Estimated frequency of oscillations: {frequency:.2f} cycles per day")
