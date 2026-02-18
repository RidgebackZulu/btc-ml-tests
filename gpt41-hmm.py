import requests
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from ta.momentum import RSIIndicator
from hmmlearn.hmm import GaussianHMM

def fetch_bitcoin_data(days=1095):  # 3 years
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

# Fetch data
df = fetch_bitcoin_data(days=1095)  # 3 years
df = df.rename(columns={'close': 'Price'})

# Compute RSI
rsi_length = 14
rsi = RSIIndicator(df['Price'], window=rsi_length)
df['RSI'] = rsi.rsi()

# Drop NaNs from RSI calculation
df = df.dropna().reset_index()

# Reshape RSI for HMM input
rsi_series = df['RSI'].values.reshape(-1, 1)

# Fit HMM (2 regimes: bull and bear)
model = GaussianHMM(n_components=2, covariance_type='diag', n_iter=1000, random_state=42)
model.fit(rsi_series)

# Predict hidden states
hidden_states = model.predict(rsi_series)
df['Regime'] = hidden_states

# Plot the results
plt.figure(figsize=(15, 7))
for state in range(model.n_components):
    mask = df['Regime'] == state
    plt.plot(df['timestamp'][mask], df['Price'][mask], '.', label=f'Regime {state+1}', alpha=0.7)

plt.title("BTC-USD Price Colored by HMM RSI Regimes")
plt.xlabel("Date")
plt.ylabel("BTC Price (USD)")
plt.legend()
plt.tight_layout()
plt.show()

# Show state mean RSI
for state in range(model.n_components):
    mean_rsi = np.mean(df['RSI'][df['Regime']==state])
    print(f"Regime {state+1}: Mean RSI={mean_rsi:.2f}")

