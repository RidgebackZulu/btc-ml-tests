import requests
import pandas as pd
import numpy as np
from arch import arch_model
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas # For rendering in environments without a GUI

def fetch_bitcoin_data(days=2000):
    """
    Fetches historical Bitcoin daily price data from CryptoCompare.
    """
    url = "https://min-api.cryptocompare.com/data/v2/histoday"
    params = {'fsym': 'BTC', 'tsym': 'USD', 'limit': days - 1}
    try:
        response = requests.get(url, params=params)
        response.raise_for_status()  # Raise an exception for HTTP errors
        data = response.json()
        if data['Response'] != 'Success':
            print("API Error:", data.get('Message', 'Unknown error'))
            return None
        prices = pd.DataFrame(data['Data']['Data'])
        prices['timestamp'] = pd.to_datetime(prices['time'], unit='s')
        prices.set_index('timestamp', inplace=True)
        return prices[['close']]
    except requests.exceptions.RequestException as e:
        print(f"Request failed: {e}")
        return None
    except KeyError:
        print("Unexpected API response format.")
        return None

def plot_price_forecast_with_garch_bands(btc_prices, forecast_horizon, conditional_volatility_forecast_pct, garch_results, title="BTC Price and GARCH Forecasted Range (95% CI)"):
    """
    Plots the actual BTC prices and a forecasted price range based on GARCH volatility.
    Args:
        btc_prices (pd.DataFrame): DataFrame with historical 'close' prices.
        forecast_horizon (int): Number of days to forecast.
        conditional_volatility_forecast_pct (np.array): Forecasted daily conditional variance of *percentage* returns.
        garch_results (arch.univariate.base.ARCHModelResult): Fitted GARCH model results.
        title (str): Title for the plot.
    """
    last_actual_date = btc_prices.index[-1]
    last_actual_price = btc_prices['close'].iloc[-1]
    
    forecast_dates = pd.date_range(start=last_actual_date + pd.Timedelta(days=1), periods=forecast_horizon)

    # Get mean daily return from GARCH model (it's for percentage returns)
    mean_percentage_return = garch_results.params['mu']
    mean_decimal_return = mean_percentage_return / 100.0

    # Project the mean price path
    projected_mean_prices = []
    current_price = last_actual_price
    for _ in range(forecast_horizon):
        current_price *= (1 + mean_decimal_return)
        projected_mean_prices.append(current_price)
    
    projected_mean_prices = np.array(projected_mean_prices)

    # Convert forecasted variance of percentage returns to variance of decimal returns
    variances_decimal_returns = conditional_volatility_forecast_pct / (100.0**2)
    
    # Calculate cumulative standard deviation of the sum of future decimal returns
    # This represents the uncertainty in the multi-step ahead return
    cumulative_variances_sum_returns = np.cumsum(variances_decimal_returns)
    cumulative_std_devs_sum_returns = np.sqrt(cumulative_variances_sum_returns)

    # Define confidence interval (e.g., 1.96 for 95% CI)
    N_std_devs_for_band = 1.96 

    # Calculate upper and lower price bands
    # The deviation is scaled by the last actual price to convert return std dev to price std dev
    price_deviation = N_std_devs_for_band * last_actual_price * cumulative_std_devs_sum_returns
    
    upper_band = projected_mean_prices + price_deviation
    lower_band = projected_mean_prices - price_deviation

    # Plotting
    fig, ax = plt.subplots(figsize=(14, 7))

    # Plot historical prices
    ax.plot(btc_prices.index, btc_prices['close'], label='Historical BTC Price', color='blue')

    # Plot projected mean price path
    ax.plot(forecast_dates, projected_mean_prices, label='Projected Mean Price Path', color='green', linestyle='--')

    # Plot GARCH volatility bands
    ax.fill_between(forecast_dates, lower_band, upper_band, color='red', alpha=0.3, label=f'Forecasted Price Range ({N_std_devs_for_band*100/2:.0f}% CI based on GARCH Volatility)')

    ax.set_title(title)
    ax.set_ylabel('BTC Price (USD)')
    ax.set_xlabel('Date')
    ax.legend(loc='upper left')
    plt.grid(True)
    plt.tight_layout()

    fig.savefig('btc_garch_price_forecast.png')
    print("\nPlot saved as btc_garch_price_forecast.png")
    # plt.show() # Uncomment if your environment supports interactive plotting

def main():
    """
    Main function to fetch data, run GARCH model, and plot results.
    """
    # 1. Fetch Bitcoin data
    print("Fetching Bitcoin data...")
    # Fetch enough data for GARCH model estimation and to have a decent history for plotting
    # e.g., 2 years for model + 30 days for initial returns stability + some history for plot
    num_days_fetch = (365 * 2) + 30 
    btc_prices = fetch_bitcoin_data(days=num_days_fetch) 

    if btc_prices is None or btc_prices.empty:
        print("Could not fetch Bitcoin data or data is empty. Exiting.")
        return

    print(f"Fetched {len(btc_prices)} data points.")
    if not btc_prices.empty:
        print("Latest data point:", btc_prices.index[-1])
    else:
        print("Fetched data is empty. Cannot proceed.")
        return


    # 2. Calculate daily returns (as percentages)
    returns = btc_prices['close'].pct_change().dropna() * 100
    
    if len(returns) < 50: # Arbitrary threshold for model stability
        print(f"Not enough data points ({len(returns)}) after calculating returns to fit GARCH model. Need at least 50. Exiting.")
        return

    print(f"\nCalculated {len(returns)} daily returns.")
    print("Sample returns (last 5 days):")
    print(returns.tail())

    # 3. Specify and fit a GARCH(1,1) model
    print("\nFitting GARCH(1,1) model...")
    # Using 'Constant' mean and GARCH(1,1) for volatility.
    # rescale=False because returns are already scaled by 100.
    model = arch_model(returns, vol='Garch', p=1, q=1, mean='Constant', rescale=False)
    results = model.fit(disp='off') # disp='off' suppresses convergence output

    # 4. Print model summary
    print("\nGARCH Model Summary:")
    print(results.summary())

    # 5. Forecast conditional volatility (variance of percentage returns)
    forecast_horizon = 30
    print(f"\nForecasting conditional volatility for the next {forecast_horizon} days...")
    forecast = results.forecast(horizon=forecast_horizon, reindex=False) # reindex=False is important for direct use
    
    # conditional_volatility_forecast_pct contains forecasted variances of *percentage* returns
    conditional_volatility_forecast_pct = forecast.variance.iloc[-1].values 
    
    print("\nForecasted Conditional Variance of Percentage Returns (next 30 days):")
    print(conditional_volatility_forecast_pct)
    print("\nForecasted Conditional Volatility (Std Dev of Percentage Returns, next 30 days):")
    print(np.sqrt(conditional_volatility_forecast_pct))

    # 6. Plot results in terms of actual prices
    print("\nPlotting price forecast with GARCH bands...")
    plot_price_forecast_with_garch_bands(btc_prices, 
                                         forecast_horizon, 
                                         conditional_volatility_forecast_pct, 
                                         results)

if __name__ == '__main__':
    main()
