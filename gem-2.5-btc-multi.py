import requests
import pandas as pd
import pandas_ta as ta
import numpy as np
import lightgbm as lgb
from sklearn.preprocessing import MinMaxScaler
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt
import random
import datetime

# --- Configuration ---
FORECAST_HORIZON = 30  # Days to predict ahead
# N_HISTORICAL_DAYS_FOR_FEATURES: Not strictly needed as X is just one row of features now
# but TA calculations within calculate_ta_features will need ~50-75 days of prior data to stabilize.
# The create_X_y_price_changes will use features from day 't' to predict changes from price 't'.

TEST_SET_BUFFER = FORECAST_HORIZON + 75 # Buffer for TA calc and future data for Y

# --- 1. Data Fetching ---
def fetch_ohlcv_data(days=2000, to_symbol="USD", crypto_symbol="BTC"):
    url = "https://min-api.cryptocompare.com/data/v2/histoday"
    params = {'fsym': crypto_symbol, 'tsym': to_symbol, 'limit': days - 1}
    print(f"Fetching data for {crypto_symbol}-{to_symbol} for {days} days (up to yesterday)...")
    try:
        response = requests.get(url, params=params)
        response.raise_for_status()
        data = response.json()
        if data['Response'] != 'Success':
            print(f"API Error: {data.get('Message', 'Unknown error')}")
            return None
        
        df = pd.DataFrame(data['Data']['Data'])
        if df.empty:
            print("API returned no data.")
            return None
            
        df['timestamp'] = pd.to_datetime(df['time'], unit='s')
        df.set_index('timestamp', inplace=True)
        
        df.rename(columns={'volumeto': 'volume'}, inplace=True) # Use 'volumeto' as 'volume'
        required_cols = ['open', 'high', 'low', 'close', 'volume']
        if not all(col in df.columns for col in required_cols):
            print(f"API response missing one or more required columns: {required_cols}")
            print(f"Available columns: {df.columns.tolist()}")
            return None
        return df[required_cols]
    except Exception as e:
        print(f"An error occurred during data fetching: {e}")
        return None

# --- 2. TA Feature Engineering ---
def calculate_ta_features(df):
    print("Calculating TA features...")
    df.ta.sma(length=10, append=True)
    df.ta.sma(length=20, append=True)
    df.ta.sma(length=50, append=True)
    df.ta.ema(length=10, append=True)
    df.ta.ema(length=20, append=True)
    df.ta.ema(length=50, append=True)
    df.ta.rsi(length=14, append=True)
    df.ta.macd(fast=12, slow=26, signal=9, append=True)
    df.ta.bbands(length=20, std=2, append=True)
    df.ta.atr(length=14, append=True)
    
    for lag in [1, 3, 5, 7, 14]: # Added more lags
        df[f'close_lag_{lag}'] = df['close'].shift(lag)
        df[f'volume_lag_{lag}'] = df['volume'].shift(lag)
        df[f'return_lag_{lag}'] = df['close'].pct_change(periods=lag).shift(1) # Lagged returns

    df.dropna(inplace=True)
    return df

# --- 3. Prepare Data for ML Model (X and Y as Price Changes) ---
def create_X_y_price_changes(df_with_features, forecast_horizon):
    print("Creating X and Y (price changes) datasets...")
    # Features are all columns except the original OHLCV (unless some original like 'volume' is kept)
    # Price 'close' from df_with_features.iloc[i] is Price_t
    feature_columns = [col for col in df_with_features.columns if col not in ['open', 'high', 'low', 'close']] 
    
    X_list, Y_list = [], []
    base_prices_for_Y = [] # Store Price_t for each Y sample

    for i in range(len(df_with_features) - forecast_horizon):
        # X: features at time t (current row)
        X_list.append(df_with_features.iloc[i][feature_columns].values)
        
        # Price_t: closing price at time t (current row)
        price_t = df_with_features['close'].iloc[i]
        base_prices_for_Y.append(price_t)
        
        # Y: Price changes from Price_t for t+1 to t+forecast_horizon
        future_prices = df_with_features['close'].iloc[i+1 : i+1+forecast_horizon].values
        price_changes = future_prices - price_t
        Y_list.append(price_changes)
        
    if not X_list or not Y_list:
        print("Not enough data to create X and Y (price changes).")
        return None, None, None, None

    X = np.array(X_list)
    Y_changes = np.array(Y_list)
    
    return X, Y_changes, np.array(base_prices_for_Y), feature_columns

# --- 4. MAPE Calculation ---
def mean_absolute_percentage_error(y_true, y_pred): 
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    mask = y_true != 0
    if not np.any(mask):
        return np.nan if np.any(y_pred !=0) else 0.0
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100

# --- 5. Plotting Function ---
def plot_forecast(actual_prices, predicted_prices, dates, title, filename, history_dates=None, history_prices=None):
    plt.figure(figsize=(15, 7))
    if history_dates is not None and history_prices is not None:
        plt.plot(history_dates, history_prices, label='Recent Actual Prices', color='gray', linestyle=':')
    
    plt.plot(dates, actual_prices, label='Actual Prices for Forecast Period', marker='o', markersize=4, color='blue')
    plt.plot(dates, predicted_prices, label='Predicted Prices for Forecast Period', marker='x', markersize=4, linestyle='--', color='red')
    
    # Connect history to prediction if possible
    if history_dates is not None and len(history_dates)>0 and len(predicted_prices)>0:
         # Line from last history point to first prediction point
        line_x = [history_dates[-1], dates[0]]
        line_y = [history_prices[-1], predicted_prices[0]]
        plt.plot(line_x, line_y, color='red', linestyle='--')


    plt.title(title)
    plt.xlabel('Date')
    plt.ylabel('Price (USD)')
    plt.legend()
    plt.grid(True)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(filename)
    print(f"Plot saved as {filename}")
    plt.close()

# --- 6. Main Execution ---
def main():
    print(f"Starting prediction process (predicting price changes) at {datetime.datetime.now()}")
    
    total_days_to_fetch = (365 * 5) + 75 + FORECAST_HORIZON # ~5 years + TA buffer + forecast horizon
    full_df_ohlcv = fetch_ohlcv_data(days=total_days_to_fetch)

    if full_df_ohlcv is None or full_df_ohlcv.empty:
        return

    full_df_with_features = calculate_ta_features(full_df_ohlcv.copy())
    
    if full_df_with_features.empty or len(full_df_with_features) < FORECAST_HORIZON + 10: # Need some data
        print("DataFrame is too short after TA calculation. Cannot proceed.")
        return

    X_full, Y_full_changes, base_prices_full, feature_names = create_X_y_price_changes(full_df_with_features, FORECAST_HORIZON)

    if X_full is None or Y_full_changes is None:
        print("Failed to create full X and Y (price changes) datasets.")
        return
        
    print(f"Full X shape: {X_full.shape}, Full Y_changes shape: {Y_full_changes.shape}, Base prices shape: {base_prices_full.shape}")
    
    # Ensure enough data for a meaningful split
    min_data_for_robust_test = TEST_SET_BUFFER + FORECAST_HORIZON + 200 # 200 for min training
    if X_full.shape[0] < min_data_for_robust_test:
        print(f"Not enough data for robust testing. Samples available: {X_full.shape[0]}, Min required: {min_data_for_robust_test}")
        return

    scaler_X = MinMaxScaler()
    X_full_scaled = scaler_X.fit_transform(X_full)

    # --- B. Testing on a Random 30-Day Historical Segment ---
    print("\n--- Testing on Random 30-Day Historical Segment (Predicting Price Changes) ---")
    
    max_random_start_index = len(X_full_scaled) - TEST_SET_BUFFER - 1
    if max_random_start_index < 100: # Need at least 100 prior samples for training test model
         print(f"Warning: Not enough data for optimal random test segment selection. Max start index {max_random_start_index}")
         max_random_start_index = len(X_full_scaled) - FORECAST_HORIZON - 101 # Fallback if TEST_SET_BUFFER is too large
         if max_random_start_index < 0:
            print("Cannot select random test segment. Data too short.")
            # Skip random test if not enough data, but proceed to final forecast if user wishes (not done here)
            return 


    random_test_start_index = random.randint(100, max_random_start_index)
    print(f"Randomly selected test instance index in X_full_scaled: {random_test_start_index}")

    X_train_for_test = X_full_scaled[:random_test_start_index]
    Y_train_changes_for_test = Y_full_changes[:random_test_start_index]
    
    X_test_instance_scaled = X_full_scaled[random_test_start_index:random_test_start_index+1]
    # Base price for this test instance (Price_t from which changes are predicted)
    base_price_for_test_instance = base_prices_full[random_test_start_index]
    # Actual price changes for this test instance
    Y_test_actual_changes_instance = Y_full_changes[random_test_start_index:random_test_start_index+1].flatten()
    # Actual absolute prices for comparison (reconstruct them)
    Y_test_actual_absolute_instance = base_price_for_test_instance + Y_test_actual_changes_instance
    
    test_instance_actual_dates = full_df_with_features.index[random_test_start_index + 1 : random_test_start_index + 1 + FORECAST_HORIZON]

    print(f"Training model for random segment test (training on {X_train_for_test.shape[0]} samples)...")
    lgbm_test_model = lgb.LGBMRegressor(random_state=42, n_estimators=200, learning_rate=0.03, num_leaves=35, max_depth=8, n_jobs=-1) # Adjusted params
    multioutput_test_model = MultiOutputRegressor(lgbm_test_model, n_jobs=-1) # Use n_jobs for MOR too
    multioutput_test_model.fit(X_train_for_test, Y_train_changes_for_test)

    Y_test_predicted_changes_instance = multioutput_test_model.predict(X_test_instance_scaled).flatten()
    Y_test_predicted_absolute_instance = base_price_for_test_instance + Y_test_predicted_changes_instance

    mae_test = mean_absolute_error(Y_test_actual_absolute_instance, Y_test_predicted_absolute_instance)
    rmse_test = np.sqrt(mean_squared_error(Y_test_actual_absolute_instance, Y_test_predicted_absolute_instance))
    mape_test = mean_absolute_percentage_error(Y_test_actual_absolute_instance, Y_test_predicted_absolute_instance)

    print(f"Random Segment Test MAE (Absolute Prices): {mae_test:.2f} USD")
    print(f"Random Segment Test RMSE (Absolute Prices): {rmse_test:.2f} USD")
    print(f"Random Segment Test MAPE (Absolute Prices): {mape_test:.2f}%")

    # For plotting the test, show some history before the test window
    history_len_for_plot = 30
    history_start_idx = random_test_start_index - history_len_for_plot +1 # +1 because test_actual_dates start one day after base_price_for_test_instance day
    if history_start_idx < 0: history_start_idx = 0
    
    test_plot_history_prices = full_df_with_features['close'].iloc[history_start_idx : random_test_start_index + 1].values
    test_plot_history_dates = full_df_with_features.index[history_start_idx : random_test_start_index + 1]

    plot_forecast(Y_test_actual_absolute_instance, Y_test_predicted_absolute_instance, test_instance_actual_dates,
                  "Random Historical 30-Day Segment: Actual vs. Predicted (Price Changes Method)",
                  "btc_ta_lgbm_random_segment_test_price_changes.png",
                  history_dates=test_plot_history_dates, history_prices=test_plot_history_prices)

    if mape_test > 15 or np.isnan(mape_test): # Slightly stricter threshold
        print("WARNING: MAPE on random test segment is high or NaN. Consider further tuning or feature review.")

    # --- C. Final Forecast for Next 30 Days (from "Today" - June 2, 2025) ---
    print("\n--- Final Forecast for Next 30 Days (from June 2, 2025 - Price Changes Method) ---")
    
    X_train_final = X_full_scaled[:-1] 
    Y_train_changes_final = Y_full_changes[:-1]

    print(f"Training final model on {X_train_final.shape[0]} samples...")
    lgbm_final_model_params = {'random_state': 123, 'n_estimators': 250, 'learning_rate': 0.02, 
                               'num_leaves': 40, 'max_depth': 9, 'n_jobs': -1,
                               'reg_alpha': 0.1, 'reg_lambda': 0.1} # Added regularization
    lgbm_final_model = lgb.LGBMRegressor(**lgbm_final_model_params)
    multioutput_final_model = MultiOutputRegressor(lgbm_final_model, n_jobs=-1)
    multioutput_final_model.fit(X_train_final, Y_train_changes_final)

    X_latest_scaled = X_full_scaled[-1:]
    base_price_for_final_forecast = base_prices_full[-1] # Price_t for the latest X
    
    date_of_latest_features = full_df_with_features.index[len(X_full_scaled)-1] # Date of base_price_for_final_forecast
    print(f"Base price for final forecast (Price_t on {date_of_latest_features.strftime('%Y-%m-%d')}): {base_price_for_final_forecast:.2f} USD")
    print(f"This Price_t should be from June 1, 2025, if data is current.")

    predicted_future_price_changes = multioutput_final_model.predict(X_latest_scaled).flatten()
    Y_future_predicted_absolute = base_price_for_final_forecast + predicted_future_price_changes

    forecast_start_date = datetime.datetime(2025, 6, 2) # Explicitly set as per user
    future_forecast_dates = pd.date_range(start=forecast_start_date, periods=FORECAST_HORIZON)
    
    print(f"\nPredicted Absolute Prices for the next {FORECAST_HORIZON} days (Composite Output):")
    for i, price in enumerate(Y_future_predicted_absolute):
        print(f"{future_forecast_dates[i].strftime('%Y-%m-%d')}: {price:.2f} USD")

    plot_history_len = 60
    final_plot_history_prices = full_df_with_features['close'].iloc[-plot_history_len:].values
    final_plot_history_dates = full_df_with_features.index[-plot_history_len:]
    
    plot_forecast(Y_future_predicted_absolute, # Y_future_predicted_absolute for actuals placeholder
                  Y_future_predicted_absolute, # Plotting only predictions here effectively
                  future_forecast_dates,
                  f'BTC Price Forecast: TA Features + LightGBM (Changes Method - Forecast from {forecast_start_date.strftime("%Y-%m-%d")})',
                  "btc_ta_lgbm_final_forecast_price_changes.png",
                  history_dates=final_plot_history_dates, 
                  history_prices=final_plot_history_prices)
    
    # Modify the last plot call to make it clear there are no "actuals" for the future period
    plt.figure(figsize=(15, 7))
    plt.plot(final_plot_history_dates, final_plot_history_prices, label='Recent Actual Prices', color='blue', marker='o', markersize=3)
    plt.plot(future_forecast_dates, Y_future_predicted_absolute, label=f'Forecasted Prices (Next {FORECAST_HORIZON} Days)', color='red', linestyle='--', marker='x', markersize=4)
    # Connect history to prediction
    if len(final_plot_history_dates)>0 and len(Y_future_predicted_absolute)>0 :
        line_x_final = [final_plot_history_dates[-1], future_forecast_dates[0]]
        line_y_final = [final_plot_history_prices[-1], Y_future_predicted_absolute[0]] # Connect to the first predicted absolute price
        plt.plot(line_x_final, line_y_final, color='red', linestyle='--') # Dashed line to connect

    plt.title(f'BTC Price Forecast: TA Features + LightGBM (Changes Method - Forecast from {forecast_start_date.strftime("%Y-%m-%d")})')
    plt.xlabel('Date')
    plt.ylabel('Price (USD)')
    plt.legend()
    plt.grid(True)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig("btc_ta_lgbm_final_forecast_price_changes_corrected_plot.png")
    print("\nFinal forecast plot (corrected) saved as btc_ta_lgbm_final_forecast_price_changes_corrected_plot.png")
    plt.close()


if __name__ == '__main__':
    main()