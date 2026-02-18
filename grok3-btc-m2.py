import requests
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import numpy as np
from fredapi import Fred

# Set up FRED API (replace with your API key)
fred = Fred(api_key='YOUR_FRED_API_KEY')  # Replace with your FRED API key

# Define the time range (5 years from today, March 11, 2025)
end_date = datetime(2025, 3, 11)
start_date = end_date - timedelta(days=5*365)

# --- Fetch Bitcoin Data from CoinGecko ---
def get_bitcoin_data(start_date, end_date):
    url = "https://api.coingecko.com/api/v3/coins/bitcoin/market_chart/range"
    params = {
        "vs_currency": "usd",
        "from": int(start_date.timestamp()),
        "to": int(end_date.timestamp())
    }
    try:
        response = requests.get(url, params=params)
        response.raise_for_status()  # Raise an exception for bad status codes
        data = response.json()
        
        # Debugging: Print the raw response
        print("CoinGecko API Response:", data)
        
        if "prices" not in data:
            raise ValueError("No 'prices' key in API response. Check API data.")
        
        # Extract weekly prices
        prices = data["prices"]
        df = pd.DataFrame(prices, columns=["timestamp", "price"])
        df["date"] = pd.to_datetime(df["timestamp"], unit="ms")
        df.set_index("date", inplace=True)
        df = df.resample("W").mean()  # Resample to weekly
        return df["price"]
    except requests.RequestException as e:
        print(f"Error fetching Bitcoin data: {e}")
        return None
    except ValueError as e:
        print(f"Data error: {e}")
        return None

# --- Fetch M2 Money Supply from FRED ---
def get_m2_data(start_date, end_date):
    try:
        m2 = fred.get_series("M2SL", observation_start=start_date.strftime("%Y-%m-%d"), 
                             observation_end=end_date.strftime("%Y-%m-%d"))
        df = pd.DataFrame(m2, columns=["m2"])
        df.index = pd.to_datetime(df.index)
        df = df.resample("W").mean()  # Resample to weekly
        return df["m2"]
    except Exception as e:
        print(f"Error fetching M2 data: {e}")
        return None

# Fetch the data
btc_prices = get_bitcoin_data(start_date, end_date)
if btc_prices is None:
    print("Failed to retrieve Bitcoin data. Exiting.")
    exit()

m2_supply = get_m2_data(start_date, end_date)
if m2_supply is None:
    print("Failed to retrieve M2 data. Exiting.")
    exit()

# Align the data by merging on the index (dates)
combined_df = pd.concat([btc_prices, m2_supply], axis=1, join="inner")
combined_df.columns = ["btc_price", "m2"]

# Shift BTC prices by 2 weeks
combined_df["btc_price_shifted"] = combined_df["btc_price"].shift(2)

# Drop NaN values after shifting
combined_df.dropna(inplace=True)

# --- Plotting ---
fig, ax1 = plt.subplots(figsize=(12, 6))

# Plot Bitcoin price (unshifted and shifted)
ax1.plot(combined_df.index, combined_df["btc_price"], color="blue", label="BTC Price (USD)")
ax1.plot(combined_df.index, combined_df["btc_price_shifted"], color="cyan", linestyle="--", 
         label="BTC Price (2-week lag)")
ax1.set_xlabel("Date")
ax1.set_ylabel("Bitcoin Price (USD)", color="blue")
ax1.tick_params(axis="y", labelcolor="blue")
ax1.legend(loc="upper left")

# Plot M2 on a secondary axis
ax2 = ax1.twinx()
ax2.plot(combined_df.index, combined_df["m2"], color="green", label="M2 Money Supply")
ax2.set_ylabel("M2 Money Supply (Billions USD)", color="green")
ax2.tick_params(axis="y", labelcolor="green")
ax2.legend(loc="upper right")

plt.title("Bitcoin Price vs. M2 Money Supply (Weekly, Last 5 Years)")
plt.grid(True)
plt.show()

# --- Calculate Correlations ---
correlation = combined_df["btc_price"].corr(combined_df["m2"])
correlation_shifted = combined_df["btc_price_shifted"].corr(combined_df["m2"])

print(f"Correlation between BTC Price and M2: {correlation:.4f}")
print(f"Correlation between BTC Price (2-week lag) and M2: {correlation_shifted:.4f}")