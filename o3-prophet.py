import requests
import pandas as pd
import numpy as np
from prophet import Prophet
import matplotlib.pyplot as plt

# Fetch Bitcoin price data
def fetch_bitcoin_data(days=2000):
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

# Prepare data for Prophet
def prepare_data_for_prophet(data):
    df = data.reset_index().rename(columns={'timestamp': 'ds', 'close': 'y'})
    return df[['ds', 'y']]

# Fit Prophet model and predict
def predict_with_prophet(data, periods=[30, 90, 365]):
    # Prepare data
    prophet_df = prepare_data_for_prophet(data)
    
    # Define Bitcoin halving events as custom holidays
    halvings = pd.DataFrame({
        'holiday': 'halving',
        'ds': pd.to_datetime(['2012-11-28', '2016-07-09', '2020-05-11', '2024-04-20']),
        'lower_window': -30,  # Impact starts 30 days before
        'upper_window': 90    # Impact lasts 90 days after
    })
    
    # Initialize and fit Prophet model with custom holidays
    model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=False,
        changepoint_prior_scale=0.05,
        seasonality_prior_scale=10.0,
        holidays=halvings  # Pass halvings directly here
    )
    model.add_country_holidays(country_name='US')  # Add US holidays
    
    # Fit the model
    model.fit(prophet_df)
    
    # Make future predictions
    predictions = {}
    for period in periods:
        future = model.make_future_dataframe(periods=period, freq='D')
        forecast = model.predict(future)
        predictions[period] = forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].tail(period)
    
    return model, predictions

# Main execution
btc = fetch_bitcoin_data(days=2000)
if btc is None:
    exit()

# Fit Prophet model and get predictions
model, predictions = predict_with_prophet(btc)

# Extract current price and predicted prices
current_price = btc['close'].iloc[-1]
pred_30d = predictions[30].iloc[-1]['yhat']
pred_90d = predictions[90].iloc[-1]['yhat']
pred_365d = predictions[365].iloc[-1]['yhat']

# Print predictions
print(f"\nCurrent Price (Feb 22, 2025): ${current_price:,.2f}")
print("Predicted Prices (Prophet Model):")
print(f"30 Days (Mar 24, 2025): ${pred_30d:,.2f}")
print(f"90 Days (May 23, 2025): ${pred_90d:,.2f}")
print(f"12 Months (Feb 22, 2026): ${pred_365d:,.2f}")

# Plot predictions
plt.figure(figsize=(12, 6))
plt.plot(btc.index[-100:], btc['close'][-100:], label='Historical Price', color='blue')
future_dates_30 = predictions[30]['ds']
future_dates_90 = predictions[90]['ds']
future_dates_365 = predictions[365]['ds']
plt.plot(future_dates_30, predictions[30]['yhat'], label='30-Day Prediction', color='orange')
plt.plot(future_dates_90, predictions[90]['yhat'], label='90-Day Prediction', color='green')
plt.plot(future_dates_365, predictions[365]['yhat'], label='365-Day Prediction', color='red')
plt.fill_between(future_dates_365, predictions[365]['yhat_lower'], predictions[365]['yhat_upper'], color='red', alpha=0.1)
plt.title('Bitcoin Price Prediction (Prophet Model)')
plt.xlabel('Date')
plt.ylabel('Price (USD)')
plt.legend()
plt.show()

# Optional: Plot components (trend, seasonality)
fig = model.plot_components(predictions[365])
plt.show()