import pandas as pd
import matplotlib.pyplot as plt

# Load Bitcoin data
btc_data = pd.read_csv('bitcoin_weekly.csv', parse_dates=['timeOpen'], usecols=['timeOpen', 'close'])
btc_data.set_index('timeOpen', inplace=True)
btc_monthly = btc_data.resample('M').mean()

# Adjust for your M2 Money Supply CSV format
m2_data = pd.read_csv('m2_weekly.csv', parse_dates=['observation_date'], usecols=['observation_date', 'M2SL'])
m2_data.set_index('observation_date', inplace=True)
m2_monthly = m2_data.resample('M').mean()

# Merge datasets
merged = pd.merge(btc_monthly, m2_monthly, left_index=True, right_index=True, how='inner')
merged.columns = ['BTC', 'M2']

# Shift BTC price backward by 1 month
merged['BTC_shifted'] = merged['BTC'].shift(-1)
merged.dropna(inplace=True)

# Plotting
fig, ax1 = plt.subplots(figsize=(14, 7))
ax1.plot(merged.index, merged['BTC_shifted'], label='BTC Price (shifted 1 month)', color='blue')
ax1.set_ylabel('BTC Price (USD)', color='blue')

ax2 = ax1.twinx()
ax2.plot(merged.index, merged['M2'], label='M2 Money Supply', color='green')
ax2.set_ylabel('M2 Money Supply', color='green')

plt.title('Bitcoin vs M2 Money Supply (BTC shifted by 1 month)')
plt.tight_layout()
plt.show()

# Calculate correlation
correlation = merged['BTC_shifted'].corr(merged['M2'])
print(f"Correlation (BTC shifted by 1 month): {correlation:.2f}")
