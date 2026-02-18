import requests
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timezone, timedelta

API_URL = "https://min-api.cryptocompare.com/data/v2/histoday"
params = {
    "fsym": "BTC",
    "tsym": "USD",
    "limit": 1460,
    "toTs": int(datetime(2025, 6, 25, tzinfo=timezone.utc).timestamp()),
}
response = requests.get(API_URL, params=params)
response.raise_for_status()
data = response.json().get('Data', {}).get('Data', [])

if not data:
    raise ValueError("No data received from API.")

prices = np.array([day['close'] for day in data if day['close']])

if len(prices) < 2:
    raise ValueError("Insufficient data to compute log returns.")

log_returns = np.diff(np.log(prices))
volatility = np.std(log_returns)

num_simulations = 500
forecast_days = 180
last_price = prices[-1]

simulations = np.zeros((forecast_days, num_simulations))

for sim in range(num_simulations):
    daily_returns = np.random.normal(0, volatility, forecast_days)
    price_series = last_price * np.exp(np.cumsum(daily_returns))
    simulations[:, sim] = price_series

plt.figure(figsize=(12, 7))
plt.plot(simulations, color='lightgrey', alpha=0.2)
plt.plot(np.mean(simulations, axis=1), color='blue', linewidth=2, label='Average Simulation')

plt.title('Monte Carlo Simulation of BTC Price (Next 6 Months)', fontsize=16)
plt.xlabel('Days', fontsize=14)
plt.ylabel('BTC Price (USD)', fontsize=14)
plt.grid(True, linestyle='--', alpha=0.5)
plt.legend()

start_date = datetime(2025, 6, 26)
end_date = start_date + timedelta(days=forecast_days)
plt.xticks(
    ticks=[0, forecast_days // 2, forecast_days - 1],
    labels=[
        start_date.strftime('%Y-%m-%d'),
        (start_date + timedelta(days=forecast_days // 2)).strftime('%Y-%m-%d'),
        end_date.strftime('%Y-%m-%d')
    ]
)

plt.tight_layout()
plt.show()
