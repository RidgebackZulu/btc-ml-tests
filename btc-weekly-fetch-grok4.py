import requests
import pandas as pd
from datetime import datetime, timedelta

# Fetch historical daily Bitcoin prices from CoinGecko API for the last 4 years
url = "https://api.coingecko.com/api/v3/coins/bitcoin/market_chart"
days = int(365)  # Approximate days in 1 years
params = {
    'vs_currency': 'usd',
    'days': days,
    'interval': 'daily'
}
headers = {
    'x-cg-demo-api-key': 'CG-hhRcyP2WJhZrkfPBbdUXWGo5'  # Replace with your Demo API key
}

response = requests.get(url, params=params, headers=headers)
if response.status_code != 200:
    raise ValueError(f"API request failed with status code {response.status_code}")

data = response.json()
prices = pd.DataFrame(data['prices'], columns=['timestamp', 'price'])
prices['date'] = pd.to_datetime(prices['timestamp'], unit='ms')
prices.set_index('date', inplace=True)
prices.drop('timestamp', axis=1, inplace=True)

# Resample to weekly prices (using last price of each week)
weekly_prices = prices['price'].resample('W').last()

# Save to CSV file
weekly_prices.to_csv('BTC-weekly-prices.csv')

print("Weekly Bitcoin prices saved to BTC-weekly-prices.csv")