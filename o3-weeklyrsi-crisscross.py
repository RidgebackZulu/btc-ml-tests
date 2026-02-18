import requests
import pandas as pd
import numpy as np
from scipy.signal import find_peaks

# --- Fetch Historical Daily Data from Cryptocompare ---
url = "https://min-api.cryptocompare.com/data/v2/histoday"
params = {
    "fsym": "BTC",
    "tsym": "USD",
    "limit": 180  # roughly 6 months of daily data
}
response = requests.get(url, params=params)
data = response.json()
if data['Response'] != 'Success':
    raise Exception("Error fetching data from Cryptocompare API")

# Create a DataFrame and convert the Unix timestamp to datetime
df = pd.DataFrame(data['Data']['Data'])
df['date'] = pd.to_datetime(df['time'], unit='s')
df.set_index('date', inplace=True)
df = df[['high', 'low', 'close']].dropna()

# --- Resample to Weekly Data ---
# For weekly data, we take the last close of the week,
# the maximum high, and the minimum low for that week.
weekly = df.resample('W').agg({
    'high': 'max',
    'low': 'min',
    'close': 'last'
})
weekly.dropna(inplace=True)

# --- Calculate Weekly RSI ---
def compute_rsi(series, period):
    delta = series.diff()
    gain = delta.where(delta > 0, 0)
    loss = -delta.where(delta < 0, 0)
    # Use simple moving average for gains and losses
    avg_gain = gain.rolling(window=period, min_periods=period).mean()
    avg_loss = loss.rolling(window=period, min_periods=period).mean()
    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    return rsi

# Using a 6-week period for RSI on weekly data
period = 6
weekly['RSI'] = compute_rsi(weekly['close'], period)
weekly.dropna(subset=['RSI'], inplace=True)

# --- Count Oscillation Cycles in Weekly RSI ---
# Here we define a cycle as the time between successive peaks in the RSI.
# We use scipy's find_peaks to detect local maxima.
peaks, _ = find_peaks(weekly['RSI'], distance=1)  # 'distance' can be adjusted

if len(peaks) > 1:
    peak_dates = weekly.iloc[peaks].index
    # Calculate differences between successive peaks (in weeks)
    peak_intervals = np.diff(peak_dates.astype(np.int64)) / 1e9 / (3600 * 24 * 7)
    avg_cycle_period = np.mean(peak_intervals)
    frequency = 1 / avg_cycle_period  # cycles per week
else:
    avg_cycle_period = np.nan
    frequency = np.nan

print(f"Number of RSI peaks over the last 6 months (weekly data): {len(peaks)}")
print(f"Average cycle period (weeks between peaks): {avg_cycle_period:.2f}")
print(f"Estimated frequency of oscillations: {frequency:.2f} cycles per week")
