import requests
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import tensorflow as tf
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Bidirectional, LSTM, Dense, Attention, Input, Dropout
from tensorflow.keras.models import Model
import matplotlib.pyplot as plt

# Fetch Bitcoin data (~5.5 years, max limit for free tier)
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

# Prepare data with trend weighting
def prepare_data(data, lookback=60, future_days=[30, 90, 365]):
    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(data.values.reshape(-1, 1))
    
    # Add exponential weighting to emphasize recent data
    weights = np.exp(np.linspace(0, -1, len(scaled_data)))
    weighted_data = scaled_data * weights.reshape(-1, 1)
    
    X, y_dict = [], {30: [], 90: [], 365: []}
    for i in range(lookback, len(scaled_data) - max(future_days)):
        X.append(weighted_data[i - lookback:i, 0])
        for days in future_days:
            y_dict[days].append(scaled_data[i + days - 1, 0])  # Target remains unweighted
    
    X = np.array(X)
    X = np.reshape(X, (X.shape[0], X.shape[1], 1))
    
    split = int(0.8 * len(X))
    X_train, X_test = X[:split], X[split:]
    y_train_dict = {days: np.array(y_dict[days][:split]) for days in future_days}
    y_test_dict = {days: np.array(y_dict[days][split:]) for days in future_days}
    
    return X_train, X_test, y_train_dict, y_test_dict, scaler

# Build improved CNN-BiLSTM-Attention model
def build_model(lookback=60):
    inputs = Input(shape=(lookback, 1))
    x = Conv1D(filters=128, kernel_size=5, activation='relu', padding='same')(inputs)
    x = MaxPooling1D(pool_size=2)(x)
    x = Bidirectional(LSTM(100, return_sequences=True))(x)
    attention = Attention()([x, x])
    x = Bidirectional(LSTM(100))(attention)
    x = Dropout(0.2)(x)  # Add regularization
    outputs = [Dense(1, name=f'output_{days}', activation='relu')(x) for days in [30, 90, 365]]  # Prevent negative predictions
    model = Model(inputs=inputs, outputs=outputs)
    model.compile(optimizer='adam', 
                  loss='huber', 
                  metrics={'output_30': 'mae', 'output_90': 'mae', 'output_365': 'mae'})
    return model

# Predict future prices with trend correction
def predict_future(model, last_sequence, scaler, days, lookback=60, current_price=None):
    predictions = []
    current_sequence = last_sequence.copy()
    output_idx = {30: 0, 90: 1, 365: 2}  # Map days to output index
    target_output = output_idx[min(output_idx.keys(), key=lambda k: abs(k - days))]  # Closest horizon
    
    for i in range(days):
        pred_outputs = model.predict(current_sequence[np.newaxis, :, :], verbose=0)  # Returns list of 3 arrays
        pred = float(pred_outputs[target_output][0])  # Extract scalar from the correct output
        # Apply trend correction based on recent price
        if i == 0 and current_price is not None:
            pred = max(pred, float(scaler.transform([[current_price]])[0, 0] * 0.9))  # Anchor to current price
        predictions.append(pred)
        current_sequence = np.roll(current_sequence, -1)
        current_sequence[-1] = pred  # Assign scalar directly
    return scaler.inverse_transform(np.array(predictions).reshape(-1, 1))

# Main execution
btc = fetch_bitcoin_data(days=2000)
if btc is None:
    exit()

# Prepare data
lookback = 60
X_train, X_test, y_train_dict, y_test_dict, scaler = prepare_data(btc, lookback)

# Build and train model
model = build_model(lookback)
history = model.fit(X_train, [y_train_dict[30], y_train_dict[90], y_train_dict[365]],
                    epochs=30, batch_size=32, validation_split=0.1, verbose=1)

# Evaluate model
test_loss = model.evaluate(X_test, [y_test_dict[30], y_test_dict[90], y_test_dict[365]], verbose=0)
print(f"Test Losses: 30d={test_loss[0]:.4f}, 90d={test_loss[1]:.4f}, 365d={test_loss[2]:.4f}")

# Predict future prices
last_sequence = scaler.transform(btc['close'][-lookback:].values.reshape(-1, 1))
current_price = btc['close'].iloc[-1]
pred_30d = predict_future(model, last_sequence, scaler, 30, current_price=current_price)
pred_90d = predict_future(model, last_sequence, scaler, 90, current_price=current_price)
pred_365d = predict_future(model, last_sequence, scaler, 365, current_price=current_price)

# Print predictions
print(f"\nCurrent Price (Feb 22, 2025): ${current_price:,.2f}")
print("Predicted Prices:")
print(f"30 Days (Mar 24, 2025): ${pred_30d[-1][0]:,.2f}")
print(f"90 Days (May 23, 2025): ${pred_90d[-1][0]:,.2f}")
print(f"12 Months (Feb 22, 2026): ${pred_365d[-1][0]:,.2f}")

# Plot predictions
plt.figure(figsize=(12, 6))
plt.plot(btc.index[-100:], btc['close'][-100:], label='Historical Price')
future_dates_30 = pd.date_range(start=btc.index[-1], periods=31, freq='D')[1:]
future_dates_90 = pd.date_range(start=btc.index[-1], periods=91, freq='D')[1:]
future_dates_365 = pd.date_range(start=btc.index[-1], periods=366, freq='D')[1:]
plt.plot(future_dates_30, pred_30d, label='30-Day Prediction')
plt.plot(future_dates_90, pred_90d, label='90-Day Prediction')
plt.plot(future_dates_365, pred_365d, label='365-Day Prediction')
plt.title('Bitcoin Price Prediction (Improved CNN-BiLSTM-Attention)')
plt.xlabel('Date')
plt.ylabel('Price (USD)')
plt.legend()
plt.show()