from pycoingecko import CoinGeckoAPI
import pandas as pd

# Fetch data
cg = CoinGeckoAPI()
data = cg.get_coin_market_chart_by_id(id='bitcoin', vs_currency='usd', days=10)
prices_data = data['prices']
df = pd.DataFrame(prices_data, columns=['timestamp', 'price'])
df['date'] = pd.to_datetime(df['timestamp'], unit='ms')
prices = df[['date', 'price']]

# Example: Print the last 5 days
print(prices.tail())