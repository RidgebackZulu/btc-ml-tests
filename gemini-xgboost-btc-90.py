import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import plotly.graph_objects as go
import datetime
import requests

# --- 1. Data Acquisition (Real Bitcoin Price Data from CryptoCompare API) ---

def fetch_bitcoin_data(days, end_date):
    """
    Fetches historical Bitcoin daily price data from CryptoCompare API.
    
    Args:
        days (int): The number of days of historical data to fetch.
        end_date (datetime.date): The end date for the historical data.
    
    Returns:
        pandas.DataFrame: DataFrame with historical BTC price data.
    """
    url = "https://min-api.cryptocompare.com/data/v2/histoday"
    
    # CryptoCompare API takes `toTs` as Unix timestamp
    to_timestamp = int(datetime.datetime.combine(end_date, datetime.time.min).timestamp())

    # The 'limit' parameter is the number of data points. If we want 'days' total,
    # and the API returns 'limit + 1' data points (including the 'toTs' day),
    # then limit should be days - 1.
    params = {
        'fsym': 'BTC',
        'tsym': 'USD',
        'limit': days - 1, # Fetch 'days' data points (0 to limit)
        'toTs': to_timestamp
    }
    
    try:
        print(f"Fetching data from CryptoCompare API for {days} days ending {end_date}...")
        response = requests.get(url, params=params)
        response.raise_for_status() # Raise an exception for HTTP errors (4xx or 5xx)
        data = response.json()

        # Check for API-specific success response
        if data.get('Response') != 'Success':
            print(f"API Error: {data.get('Message', 'Unknown API error or response not successful.')}")
            return pd.DataFrame()

        if data and data.get('Data') and data['Data'].get('Data'):
            df = pd.DataFrame(data['Data']['Data'])
            # Convert timestamp to datetime
            df['time'] = pd.to_datetime(df['time'], unit='s')
            df.rename(columns={'time': 'Date', 'open': 'Open', 'high': 'High', 'low': 'Low', 'close': 'Close', 'volumefrom': 'Volume'}, inplace=True)
            
            # Select and reorder columns
            df = df[['Date', 'Open', 'High', 'Low', 'Close', 'Volume']]
            
            # Filter out any future dates if the API returns more than requested (shouldn't happen with toTs)
            df = df[df['Date'].dt.date <= end_date]
            
            # Sort by date to ensure chronological order
            df.sort_values(by='Date', inplace=True)
            df.reset_index(drop=True, inplace=True)

            print(f"Successfully fetched {len(df)} data points.")
            return df
        else:
            print("Error: 'Data' section missing or empty in API response, even after 'Success' status.")
            return pd.DataFrame() # Return empty DataFrame
    except requests.exceptions.RequestException as e:
        print(f"Error fetching data from CryptoCompare API: {e}")
        print("Please ensure you have an active internet connection and the API endpoint is reachable.")
        print("If you encounter 'limit exceeded' errors, you might need an API key or to reduce the 'limit'.")
        return pd.DataFrame() # Return empty DataFrame
    except KeyError as e:
        print(f"Unexpected API response format (missing expected key: {e}).")
        return pd.DataFrame()

# --- Configuration for Data Acquisition and Prediction ---
HISTORICAL_DAYS = 1000 # Changed from 3000 to 1000
PREDICTION_DAYS = 90
# We only need to fetch HISTORICAL_DAYS data, as prediction will be truly future
TOTAL_DATA_NEEDED = HISTORICAL_DAYS 
CURRENT_DATE = datetime.date(2025, 7, 18) # Data will end on this date

# Fetch data ending on CURRENT_DATE
df = fetch_bitcoin_data(days=TOTAL_DATA_NEEDED, end_date=CURRENT_DATE)

if df.empty:
    print("Could not fetch data. Exiting script.")
    exit()

print(f"Fetched data for {len(df)} days, from {df['Date'].iloc[0].date()} to {df['Date'].iloc[-1].date()}.")
print(df.head())
print(df.tail())

# --- 2. Feature Engineering ---
def create_features(data):
    """
    Creates various lagged and technical indicator features for time series prediction.
    """
    df_features = data.copy()
    
    # Lagged features (previous day's prices)
    for i in range(1, 6): # Lag 1 to 5 days
        df_features[f'Close_Lag_{i}'] = df_features['Close'].shift(i)
        df_features[f'Open_Lag_{i}'] = df_features['Open'].shift(i)
        df_features[f'High_Lag_{i}'] = df_features['High'].shift(i)
        df_features[f'Low_Lag_{i}'] = df_features['Low'].shift(i)
        df_features[f'Volume_Lag_{i}'] = df_features['Volume'].shift(i)

    # Moving Averages
    df_features['SMA_7'] = df_features['Close'].rolling(window=7).mean()
    df_features['SMA_30'] = df_features['Close'].rolling(window=30).mean()
    
    # Volatility (Standard Deviation of returns)
    df_features['Daily_Return'] = df_features['Close'].pct_change()
    df_features['Volatility_7'] = df_features['Daily_Return'].rolling(window=7).std()
    
    # Time-based features
    # Convert 'Date' column to pandas datetime objects for easier access to attributes
    df_features['DayOfWeek'] = df_features['Date'].dt.dayofweek
    df_features['DayOfYear'] = df_features['Date'].dt.dayofyear
    df_features['Month'] = df_features['Date'].dt.month
    df_features['Year'] = df_features['Date'].dt.year
    
    # Target variable: Next day's closing price
    # For training, we predict the next day's price.
    df_features['Target'] = df_features['Close'].shift(-1)
    
    # Drop rows with NaN values created by lagging/rolling operations
    # We drop the last row because its 'Target' is NaN
    df_features.dropna(inplace=True)
    
    return df_features

print("\nCreating features...")
df_featured = create_features(df.copy())

# Ensure we have enough data after feature engineering
# Max window for SMA is 30, plus 1 for target shift, plus 5 for lags.
# So, we need at least 30 + 1 + 5 = 36 days of data.
if len(df_featured) < 36: 
    print(f"Error: Not enough data after feature engineering. Available: {len(df_featured)} rows.")
    print("Consider fetching more historical data or reducing feature complexity.")
    exit()

print(f"Data after feature engineering: {len(df_featured)} rows.")
print(df_featured.head())
print(df_featured.tail())

# --- 3. Data Splitting (for Training) ---
# All fetched and featured data will be used for training the model.
# We will not have a 'predict_actual_df' as we are forecasting truly future data.

train_df = df_featured.copy()

# Define features (X) and target (y)
features = [col for col in train_df.columns if col not in ['Date', 'Target', 'Daily_Return']]
X_train = train_df[features]
y_train = train_df['Target']

print(f"\nTraining data shape: {X_train.shape}")
print(f"Training target shape: {y_train.shape}")

# --- 4. XGBoost Model Training ---
print("\nTraining XGBoost Regressor model...")

model = xgb.XGBRegressor(
    objective='reg:squarederror',
    n_estimators=1000,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.7,
    colsample_bytree=0.7,
    random_state=42,
    n_jobs=-1,
    tree_method='hist',
    early_stopping_rounds=50
)

# Use a small validation set from the end of the training data for early stopping
# This split is purely for internal model validation during training, not for future actuals.
X_train_split, X_val_split, y_train_split, y_val_split = train_test_split(
    X_train, y_train, test_size=0.1, shuffle=False, random_state=42
)

model.fit(X_train_split, y_train_split,
          eval_set=[(X_val_split, y_val_split)],
          verbose=False)

print("XGBoost model training complete.")

# --- Helper function to get features for a specific date from the original df ---
def get_features_for_date(df_original, target_date, num_lags=5, sma_windows=[7, 30]):
    """
    Constructs a feature dictionary for a given target_date using historical data from df_original.
    This function is crucial for creating the starting point for recursive forecasting.
    """
    target_idx = df_original[df_original['Date'].dt.date == target_date].index
    if target_idx.empty:
        print(f"Warning: Target date {target_date} not found in original data for feature generation.")
        return None

    target_idx = target_idx[0]
    
    features_dict = {}
    
    # Current day's values (these will become lagged features for the *next* prediction)
    current_day_row = df_original.loc[target_idx]
    features_dict['Open'] = current_day_row['Open']
    features_dict['High'] = current_day_row['High']
    features_dict['Low'] = current_day_row['Low']
    features_dict['Close'] = current_day_row['Close']
    features_dict['Volume'] = current_day_row['Volume']

    # Lagged features (e.g., Close_Lag_1 is the Close price from 1 day ago relative to target_date)
    for i in range(1, num_lags + 1):
        lag_idx = target_idx - i
        if lag_idx >= 0:
            lag_row = df_original.loc[lag_idx]
            features_dict[f'Close_Lag_{i}'] = lag_row['Close']
            features_dict[f'Open_Lag_{i}'] = lag_row['Open']
            features_dict[f'High_Lag_{i}'] = lag_row['High']
            features_dict[f'Low_Lag_{i}'] = lag_row['Low']
            features_dict[f'Volume_Lag_{i}'] = lag_row['Volume']
        else:
            # If not enough history for a lag, fill with 0 or a sensible default
            features_dict[f'Close_Lag_{i}'] = 0.0
            features_dict[f'Open_Lag_{i}'] = 0.0
            features_dict[f'High_Lag_{i}'] = 0.0
            features_dict[f'Low_Lag_{i}'] = 0.0
            features_dict[f'Volume_Lag_{i}'] = 0.0

    # Moving Averages and Volatility
    # Get a slice of data up to and including target_date for rolling calculations
    # Ensure enough data points for the largest window (SMA_30)
    required_history = max(sma_windows) + 1 # +1 for current day
    recent_data_for_rolling = df_original.loc[max(0, target_idx - required_history + 1):target_idx].copy()
    
    # Calculate SMA_7
    if len(recent_data_for_rolling) >= sma_windows[0]:
        features_dict['SMA_7'] = recent_data_for_rolling['Close'].rolling(window=sma_windows[0]).mean().iloc[-1]
    else:
        features_dict['SMA_7'] = features_dict['Close'] # Fallback to current close if not enough data

    # Calculate SMA_30
    if len(recent_data_for_rolling) >= sma_windows[1]:
        features_dict['SMA_30'] = recent_data_for_rolling['Close'].rolling(window=sma_windows[1]).mean().iloc[-1]
    else:
        features_dict['SMA_30'] = features_dict['Close'] # Fallback to current close

    # Calculate Daily_Return and Volatility_7
    if len(recent_data_for_rolling) >= 2: # Need at least 2 points for pct_change
        recent_data_for_rolling['Daily_Return_Calc'] = recent_data_for_rolling['Close'].pct_change()
        features_dict['Daily_Return'] = recent_data_for_rolling['Daily_Return_Calc'].iloc[-1]
        if len(recent_data_for_rolling) >= 7:
            features_dict['Volatility_7'] = recent_data_for_rolling['Daily_Return_Calc'].rolling(window=7).std().iloc[-1]
        else:
            features_dict['Volatility_7'] = 0.0
    else:
        features_dict['Daily_Return'] = 0.0
        features_dict['Volatility_7'] = 0.0

    # Time-based features
    target_timestamp = pd.Timestamp(target_date)
    features_dict['DayOfWeek'] = target_timestamp.dayofweek
    features_dict['DayOfYear'] = target_timestamp.dayofyear
    features_dict['Month'] = target_timestamp.month
    features_dict['Year'] = target_timestamp.year
    
    return features_dict

# --- 5. Recursive Prediction for PREDICTION_DAYS (Truly Future) ---
print(f"\nPerforming recursive prediction for {PREDICTION_DAYS} days starting from {CURRENT_DATE + datetime.timedelta(days=1)}...")

# Get the features for CURRENT_DATE to start the prediction for CURRENT_DATE + 1
# This ensures the prediction starts from a point based on actual data up to CURRENT_DATE.
initial_features_for_prediction = get_features_for_date(df, CURRENT_DATE)

if initial_features_for_prediction is None:
    print(f"Error: Could not generate initial features for {CURRENT_DATE}. Exiting prediction.")
    exit()

current_features = initial_features_for_prediction.copy() # Make a copy to modify in loop
predicted_prices = []
prediction_dates = []

# The prediction starts from CURRENT_DATE + 1 day
current_prediction_date = CURRENT_DATE

for i in range(PREDICTION_DAYS):
    # Increment the date for the current prediction step
    current_prediction_date += datetime.timedelta(days=1)
    prediction_dates.append(current_prediction_date)

    # Update time-based features for the current prediction date
    current_prediction_date_dt = pd.Timestamp(current_prediction_date) # Convert to pandas Timestamp
    current_features['DayOfWeek'] = current_prediction_date_dt.dayofweek
    current_features['DayOfYear'] = current_prediction_date_dt.dayofyear
    current_features['Month'] = current_prediction_date_dt.month
    current_features['Year'] = current_prediction_date_dt.year

    # Create a DataFrame from the current features dictionary
    # Ensure the order of columns matches the training features
    input_df = pd.DataFrame([current_features], columns=features)
    
    # Predict the next day's price
    next_day_price = model.predict(input_df)[0]
    predicted_prices.append(next_day_price)
    
    # Update features for the next prediction (recursive step)
    # The new predicted price becomes the Close for the current_prediction_date
    # which will then become Close_Lag_1 for the *next* prediction.
    
    # Shift lagged features
    for j in range(5, 1, -1):
        current_features[f'Close_Lag_{j}'] = current_features[f'Close_Lag_{j-1}']
        current_features[f'Open_Lag_{j}'] = current_features[f'Open_Lag_{j-1}']
        current_features[f'High_Lag_{j}'] = current_features[f'High_Lag_{j-1}']
        current_features[f'Low_Lag_{j}'] = current_features[f'Low_Lag_{j-1}']
        current_features[f'Volume_Lag_{j}'] = current_features[f'Volume_Lag_{j-1}']

    # Set the new lag_1 to the predicted price
    current_features['Close_Lag_1'] = next_day_price
    # For Open, High, Low, Volume, we'll make a simplifying assumption:
    # They are proportional to the predicted Close price, with some random variation.
    current_features['Open_Lag_1'] = next_day_price * (1 + np.random.uniform(-0.005, 0.005))
    current_features['High_Lag_1'] = next_day_price * (1 + np.random.uniform(0.001, 0.01))
    current_features['Low_Lag_1'] = next_day_price * (1 - np.random.uniform(0.001, 0.01))
    current_features['Volume_Lag_1'] = current_features['Volume_Lag_1'] * (1 + np.random.uniform(-0.05, 0.05))

    # Re-calculate moving averages and volatility for the next step.
    # This is still a simplification. A full implementation would require
    # maintaining a list of actual + predicted prices and recalculating rolling windows.
    # For now, we'll update SMA based on the new predicted close, assuming it's appended.
    # This is an approximation.
    current_features['SMA_7'] = (current_features['SMA_7'] * 6 + next_day_price) / 7 # Very rough update
    current_features['SMA_30'] = (current_features['SMA_30'] * 29 + next_day_price) / 30 # Very rough update
    
    # Update Daily_Return and Volatility_7 (also simplified)
    if current_features['Close_Lag_1'] != 0:
        current_features['Daily_Return'] = (next_day_price - current_features['Close_Lag_1']) / current_features['Close_Lag_1']
    # Volatility is carried forward as a simplification.

print("Recursive prediction complete.")

# Create DataFrame for predictions
predictions_df = pd.DataFrame({
    'Date': prediction_dates,
    'Predicted_Close': predicted_prices
})

print("\nFirst 5 predicted prices:")
print(predictions_df.head())
print("\nLast 5 predicted prices:")
print(predictions_df.tail())

# --- 6. Evaluation (Removed for Future Prediction, as no actuals exist) ---
print("\nEvaluation metrics (MSE, RMSE, MAE, R2) are not applicable for truly future predictions,")
print("as there are no actual values to compare against.")
print("The model's performance on the historical validation set during training provides an indication of its accuracy.")


# --- 7. Graphical and Interactive Output (Plotly) ---
print("\nGenerating interactive plot...")

fig = go.Figure()

# Trace for historical training data (up to CURRENT_DATE)
fig.add_trace(go.Scatter(
    x=train_df['Date'],
    y=train_df['Close'],
    mode='lines',
    name='Historical Data (Training)',
    line=dict(color='blue')
))

# For plotting, prepend the last historical point to the predictions_df
last_historical_date = df['Date'].iloc[-1]
last_historical_close = df['Close'].iloc[-1]

# Create a DataFrame for the last historical point
last_historical_point_df = pd.DataFrame({
    'Date': [last_historical_date],
    'Predicted_Close': [last_historical_close]
})

# Concatenate to make the prediction line continuous from the last historical point
predictions_df_for_plot = pd.concat([last_historical_point_df, predictions_df], ignore_index=True)


# Trace for predicted prices (starting from CURRENT_DATE + 1, visually connected)
fig.add_trace(go.Scatter(
    x=predictions_df_for_plot['Date'],
    y=predictions_df_for_plot['Predicted_Close'],
    mode='lines',
    name=f'Predicted Prices ({PREDICTION_DAYS} Days Forward)',
    line=dict(color='red'),
    hovertemplate='<b>Date:</b> %{x}<br><b>Predicted Close:</b> %{y:.2f}<extra></extra>'
))

# Add a marker for the start of the prediction (CURRENT_DATE)
fig.add_trace(go.Scatter(
    x=[CURRENT_DATE],
    y=[train_df['Close'].iloc[-1]], # Last historical close price
    mode='markers',
    marker=dict(color='orange', size=12, symbol='star'),
    name='Prediction Start Point (Current Date)',
    showlegend=True # Show this legend item
))


# Layout and interactivity settings
fig.update_layout(
    title_text='Bitcoin Price Prediction using XGBoost (Real Data from CryptoCompare)',
    xaxis_title='Date',
    yaxis_title='Price (USD)',
    hovermode='x unified', # Shows all traces at a given x-coordinate
    template='plotly_dark', # A dark theme for better visualization
    font=dict(family="Inter, sans-serif"),
    margin=dict(l=40, r=40, t=80, b=40),
    legend=dict(x=0.01, y=0.99, bgcolor='rgba(255,255,255,0.05)', bordercolor='rgba(255,255,255,0.1)', borderwidth=1),
    xaxis_rangeslider_visible=True, # Add a range slider for easy navigation
    xaxis_rangeselector=dict(
        buttons=list([
            dict(count=1, label="1m", step="month", stepmode="backward"),
            dict(count=6, label="6m", step="month", stepmode="backward"),
            dict(count=1, label="YTD", step="year", stepmode="todate"),
            dict(count=1, label="1y", step="year", stepmode="backward"),
            dict(step="all")
        ])
    )
)

fig.show()

print("\nInteractive plot displayed.")