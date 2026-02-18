import requests
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
import datetime

# --- 1. Data Fetching (Modified to include volume) ---
def fetch_bitcoin_data_with_volume(days=2000, to_symbol="USD", crypto_symbol="BTC"):
    """
    Fetches historical Bitcoin daily price and volume data from CryptoCompare.
    Returns 'close' price and 'volumeto' (volume in the 'to_symbol').
    """
    url = "https://min-api.cryptocompare.com/data/v2/histoday"
    params = {'fsym': crypto_symbol, 'tsym': to_symbol, 'limit': days - 1}
    print(f"Fetching data for {crypto_symbol} to {to_symbol} for {days} days...")
    try:
        response = requests.get(url, params=params)
        response.raise_for_status()
        data = response.json()
        if data['Response'] != 'Success':
            print("API Error:", data.get('Message', 'Unknown error'))
            return None
        
        df = pd.DataFrame(data['Data']['Data'])
        if df.empty:
            print("API returned no data.")
            return None
            
        df['timestamp'] = pd.to_datetime(df['time'], unit='s')
        df.set_index('timestamp', inplace=True)
        
        # Select relevant columns: 'close' and 'volumeto'
        # 'volumeto' is the volume in the 'to' currency (e.g., USD)
        if 'close' not in df.columns or 'volumeto' not in df.columns:
            print("API response missing 'close' or 'volumeto' columns.")
            print(f"Available columns: {df.columns.tolist()}")
            return None
            
        return df[['close', 'volumeto']]
    except requests.exceptions.RequestException as e:
        print(f"Request failed: {e}")
        return None
    except KeyError as e:
        print(f"Unexpected API response format or missing key: {e}")
        return None
    except Exception as e:
        print(f"An unexpected error occurred during data fetching: {e}")
        return None

# --- 2. Data Preprocessing for Multivariate Time Series ---
def create_multivariate_sequences(data, look_back, forecast_horizon, target_col_index=0):
    """
    Creates sequences of historical data (X) and future target data (y).
    data: numpy array of shape (num_timesteps, num_features)
    target_col_index: index of the column in 'data' to be used as the target.
    """
    X, y = [], []
    for i in range(len(data) - look_back - forecast_horizon + 1):
        X.append(data[i:(i + look_back), :]) # All features for input
        y.append(data[i + look_back : i + look_back + forecast_horizon, target_col_index]) # Only target feature for output
    return np.array(X), np.array(y)

# --- 3. Transformer Model Components (PositionalEmbedding, TransformerEncoderBlock - largely unchanged) ---
def positional_encoding_func(length, depth):
    depth = depth / 2
    positions = np.arange(length)[:, np.newaxis]
    depths = np.arange(depth)[np.newaxis, :] / depth
    angle_rates = 1 / (10000**depths)
    angle_rads = positions * angle_rates
    pos_encoding = np.concatenate([np.sin(angle_rads), np.cos(angle_rads)], axis=-1)
    return tf.cast(pos_encoding, dtype=tf.float32)

class PositionalEmbedding(layers.Layer):
    def __init__(self, sequence_length, d_model, num_features=1, **kwargs): # Added num_features
        super().__init__(**kwargs)
        self.d_model = d_model
        self.sequence_length = sequence_length
        self.num_features = num_features
        self.dense_projection = layers.Dense(d_model, name="input_projection")
        self.pos_encoding = positional_encoding_func(length=self.sequence_length, depth=d_model)

    def call(self, x): # x shape: (batch_size, sequence_length, num_features)
        projected_x = self.dense_projection(x) # (batch_size, sequence_length, d_model)
        encoded_x = projected_x + self.pos_encoding[tf.newaxis, :tf.shape(x)[1], :]
        return encoded_x
    
    def get_config(self):
        config = super().get_config()
        config.update({
            "d_model": self.d_model,
            "sequence_length": self.sequence_length,
            "num_features": self.num_features
        })
        return config

class TransformerEncoderBlock(layers.Layer):
    def __init__(self, embed_dim, num_heads, ff_dim, rate=0.1, **kwargs):
        super().__init__(**kwargs)
        self.att = layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim, name="multi_head_attention")
        self.ffn = keras.Sequential(
            [layers.Dense(ff_dim, activation="relu", name="ffn_dense_1"), layers.Dense(embed_dim, name="ffn_dense_2")],
            name="feed_forward_network"
        )
        self.layernorm1 = layers.LayerNormalization(epsilon=1e-6, name="layer_norm_1")
        self.layernorm2 = layers.LayerNormalization(epsilon=1e-6, name="layer_norm_2")
        self.dropout1 = layers.Dropout(rate, name="dropout_1")
        self.dropout2 = layers.Dropout(rate, name="dropout_2")

    def call(self, inputs, training=False):
        attn_output = self.att(inputs, inputs)
        attn_output = self.dropout1(attn_output, training=training)
        out1 = self.layernorm1(inputs + attn_output)
        ffn_output = self.ffn(out1)
        ffn_output = self.dropout2(ffn_output, training=training)
        return self.layernorm2(out1 + ffn_output)

    def get_config(self): # Ensure all constructor args are in get_config
        config = super().get_config()
        config.update({
            "embed_dim": self.att.key_dim, # or self.embed_dim if stored
            "num_heads": self.att.num_heads,
            "ff_dim": self.ffn.layers[0].units, # or self.ff_dim if stored
            "rate": self.dropout1.rate # or self.rate if stored
        })
        return config

# --- 4. Build the Transformer Model ---
def build_transformer_model(look_back, forecast_horizon, num_transformer_blocks,
                            d_model, num_heads, ff_dim, dropout_rate=0.1, num_features=1):
    inputs = keras.Input(shape=(look_back, num_features), name="input_layer")
    x = PositionalEmbedding(sequence_length=look_back, d_model=d_model, num_features=num_features, name="positional_embedding")(inputs)
    for _ in range(num_transformer_blocks):
        x = TransformerEncoderBlock(embed_dim=d_model, num_heads=num_heads, ff_dim=ff_dim, rate=dropout_rate)(x)
    x = layers.GlobalAveragePooling1D(name="global_avg_pooling")(x)
    x = layers.Dropout(dropout_rate, name="output_dropout")(x)
    # Output layer predicts `forecast_horizon` future steps for the *target variable only*.
    outputs = layers.Dense(forecast_horizon, name="output_layer")(x) # Output shape (batch, forecast_horizon)
    model = keras.Model(inputs=inputs, outputs=outputs)
    return model

# --- 5. Main Execution ---
def main():
    # Model & Data Parameters
    LOOK_BACK = 75          # Number of past days to use for prediction
    FORECAST_HORIZON = 30   # Number of future days to predict
    TARGET_COL_NAME = 'close' # Column we want to predict
    
    # Transformer Hyperparameters (Adjust these based on experimentation)
    D_MODEL = 96            # Embedding dimension
    NUM_HEADS = 6           # Number of attention heads
    FF_DIM = 192            # Hidden layer dimension in feed-forward network
    NUM_TRANSFORMER_BLOCKS = 3 # Number of encoder blocks
    DROPOUT_RATE = 0.15

    # Training Hyperparameters
    EPOCHS = 50 # Increased epochs, but EarlyStopping is key
    BATCH_SIZE = 32
    VALIDATION_SPLIT_RATIO = 0.1 # For validation during training
    TEST_SPLIT_RATIO = 0.1       # For final model evaluation on unseen data

    # 1. Fetch Data
    print("Fetching Bitcoin data with volume...")
    # Fetch enough data: e.g., 4-5 years for more robust training
    num_days_fetch = (365 * 4) + LOOK_BACK + FORECAST_HORIZON 
    btc_data_full_df = fetch_bitcoin_data_with_volume(days=num_days_fetch)

    if btc_data_full_df is None or btc_data_full_df.empty:
        print("Could not fetch Bitcoin data. Exiting.")
        return
    print(f"Fetched {len(btc_data_full_df)} data points, from {btc_data_full_df.index.min()} to {btc_data_full_df.index.max()}.")
    
    # Ensure columns are in a consistent order for scaling and sequence creation
    feature_cols = ['close', 'volumeto'] # Order matters for scaler
    data_for_scaling = btc_data_full_df[feature_cols].values
    target_col_index_in_features = feature_cols.index(TARGET_COL_NAME) # Should be 0

    # 2. Normalize Data (Scale all features)
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(data_for_scaling)
    
    # We need a separate scaler for the target variable if we want to inverse_transform ONLY the target
    # This is because the main scaler is fit on ALL features.
    # Alternatively, and simpler for now: inverse_transform the multi-feature array and pick the target column.
    # For more precise inverse transform of only the target, fit a scaler only on the target column.
    # For this example, we'll inverse transform the combined array and select.

    # 3. Create Sequences
    X, y = create_multivariate_sequences(scaled_data, LOOK_BACK, FORECAST_HORIZON, target_col_index=target_col_index_in_features)
    
    if X.shape[0] == 0:
        print("Not enough data to create sequences. Try fetching more data or reducing LOOK_BACK/FORECAST_HORIZON.")
        return
    print(f"X shape: {X.shape}, y shape: {y.shape}") # X: (N, L, F), y: (N, H)

    # 4. Split Data into Training, Validation (for EarlyStopping), and Test sets
    # Total samples: len(X)
    # Test set first
    test_samples_count = int(len(X) * TEST_SPLIT_RATIO)
    if test_samples_count == 0 and len(X) > 10: # Ensure some test samples if possible
        test_samples_count = min(5, int(len(X)*0.05)) if len(X) > 20 else 1


    X_train_val, X_test = X[:-test_samples_count], X[-test_samples_count:]
    y_train_val, y_test_actual_scaled = y[:-test_samples_count], y[-test_samples_count:]

    # Training and validation split from X_train_val
    # val_samples_count = int(len(X_train_val) * VALIDATION_SPLIT_RATIO)
    # X_train, X_val = X_train_val[:-val_samples_count], X_train_val[-val_samples_count:]
    # y_train, y_val = y_train_val[:-val_samples_count], y_train_val[-val_samples_count:]
    # Keras' validation_split in model.fit is often easier for simple splits.

    print(f"X_train_val shape: {X_train_val.shape}, y_train_val shape: {y_train_val.shape}")
    if X_test.shape[0] > 0:
        print(f"X_test shape: {X_test.shape}, y_test_actual_scaled shape: {y_test_actual_scaled.shape}")
    else:
        print("Warning: No test samples created. Consider increasing data or adjusting split ratios.")


    # 5. Build and Compile Model
    print("\nBuilding Transformer model...")
    num_features = X_train_val.shape[2] # Should be 2 (close, volumeto)
    model = build_transformer_model(
        look_back=LOOK_BACK,
        forecast_horizon=FORECAST_HORIZON,
        num_transformer_blocks=NUM_TRANSFORMER_BLOCKS,
        d_model=D_MODEL,
        num_heads=NUM_HEADS,
        ff_dim=FF_DIM,
        dropout_rate=DROPOUT_RATE,
        num_features=num_features
    )
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.0005), loss='mse', metrics=['mae']) # Added MAE
    model.summary()

    # 6. Train Model
    print("\nTraining model...")
    early_stopping = keras.callbacks.EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
    history = model.fit(
        X_train_val, y_train_val,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=VALIDATION_SPLIT_RATIO, # Use Keras' built-in validation split
        callbacks=[early_stopping],
        shuffle=True
    )

    # 7. Evaluate on Test Set (More precise test prediction)
    if X_test.shape[0] > 0:
        print("\nEvaluating on Test Set...")
        test_loss, test_mae = model.evaluate(X_test, y_test_actual_scaled, verbose=0)
        print(f"Test MSE: {test_loss:.4f}, Test MAE: {test_mae:.4f}")

        # Make predictions on the entire test set
        predicted_test_scaled = model.predict(X_test) # Shape (num_test_samples, FORECAST_HORIZON)

        # Inverse transform:
        # To inverse transform correctly, we need to create a dummy array with the same number of features
        # as the scaler was fit on, put our scaled predictions into the target column, and then inverse transform.
        
        # Example: Inverse transform the first test prediction
        sample_idx_to_plot = 0 # Plot the first test sample prediction
        
        # Create a dummy array for inverse scaling for one sample prediction
        dummy_for_inv_scaling_pred = np.zeros((FORECAST_HORIZON, num_features))
        dummy_for_inv_scaling_pred[:, target_col_index_in_features] = predicted_test_scaled[sample_idx_to_plot]
        predicted_test_prices_sample = scaler.inverse_transform(dummy_for_inv_scaling_pred)[:, target_col_index_in_features]

        # Actual prices for this test sample
        dummy_for_inv_scaling_actual = np.zeros((FORECAST_HORIZON, num_features))
        dummy_for_inv_scaling_actual[:, target_col_index_in_features] = y_test_actual_scaled[sample_idx_to_plot]
        actual_test_prices_sample = scaler.inverse_transform(dummy_for_inv_scaling_actual)[:, target_col_index_in_features]
        
        # Dates for plotting this test sample
        # The test data starts after the training/validation data.
        # Original data length: len(btc_data_full_df)
        # Total sequences: len(X)
        # Test sequences start at index: len(X) - test_samples_count
        # Each sequence y[i] corresponds to actual data starting at index i + LOOK_BACK in the original dataframe
        
        start_idx_of_test_actuals_in_df = (len(X) - test_samples_count) + LOOK_BACK + (sample_idx_to_plot * 1) # *1 because each y is one step
        
        if start_idx_of_test_actuals_in_df + FORECAST_HORIZON <= len(btc_data_full_df):
            test_sample_actual_dates = btc_data_full_df.index[start_idx_of_test_actuals_in_df : start_idx_of_test_actuals_in_df + FORECAST_HORIZON]

            plt.figure(figsize=(15, 7))
            plt.plot(test_sample_actual_dates, actual_test_prices_sample, label=f'Actual Test Prices (Sample {sample_idx_to_plot})', color='blue', marker='.')
            plt.plot(test_sample_actual_dates, predicted_test_prices_sample, label=f'Predicted Test Prices (Sample {sample_idx_to_plot})', color='red', linestyle='--', marker='.')
            plt.title(f'Test Sample Prediction vs Actual (MSE: {test_loss:.2f}, MAE: {test_mae:.2f})')
            plt.xlabel('Date')
            plt.ylabel('Price (USD)')
            plt.legend()
            plt.grid(True)
            plt.tight_layout()
            plt.savefig('btc_transformer_test_sample_forecast.png')
            print("\nTest sample plot saved as btc_transformer_test_sample_forecast.png")
        else:
            print("Could not determine dates for test sample plot due to index mismatch.")

    # 8. Forecast Next 30 Days from "Today" (June 2, 2025)
    # We need data up to June 1, 2025, to forecast starting June 2, 2025.
    # The `fetch_bitcoin_data_with_volume` gets the latest 'limit' days.
    # If run on June 2, 2025, the latest full day data from API is likely June 1, 2025.
    
    print(f"\nForecasting next {FORECAST_HORIZON} days from June 2, 2025...")
    # Get the last LOOK_BACK days of *scaled* data from the full dataset
    last_sequence_input_scaled = scaled_data[-LOOK_BACK:] # Shape (LOOK_BACK, num_features)
    last_sequence_input_scaled = last_sequence_input_scaled.reshape(1, LOOK_BACK, num_features) # Reshape for model input

    predicted_future_scaled = model.predict(last_sequence_input_scaled) # Shape (1, FORECAST_HORIZON)

    # Inverse transform the prediction
    dummy_for_inv_scaling_future = np.zeros((FORECAST_HORIZON, num_features))
    dummy_for_inv_scaling_future[:, target_col_index_in_features] = predicted_future_scaled[0] # [0] to get the 1D array
    predicted_future_prices = scaler.inverse_transform(dummy_for_inv_scaling_future)[:, target_col_index_in_features]

    print(f"\nPredicted prices for the next {FORECAST_HORIZON} days (USD):")
    # Determine forecast dates starting from June 2, 2025
    # last_date_in_data = btc_data_full_df.index[-1] # This should be June 1, 2025 if data is up-to-date
    # For this exercise, we'll assume the last date in our fetched data is indeed June 1, 2025.
    # If your data fetching ensures this, the logic is fine.
    # If not, you might need to explicitly filter btc_data_full_df up to June 1, 2025 before taking the last sequence.
    
    # For a fixed start date as requested:
    forecast_start_date = datetime.datetime(2025, 6, 2)
    future_forecast_dates = pd.date_range(start=forecast_start_date, periods=FORECAST_HORIZON)

    for i, price in enumerate(predicted_future_prices):
        print(f"{future_forecast_dates[i].strftime('%Y-%m-%d')}: {price:.2f}")

    # Plotting the future forecast
    plt.figure(figsize=(15, 7))
    # Historical data to plot (e.g., last 90 days from the end of our dataset)
    plot_history_days = 90
    
    # Ensure we don't plot beyond the actual data available
    actual_historical_prices_to_plot = btc_data_full_df[TARGET_COL_NAME].iloc[-plot_history_days:].values
    actual_historical_dates_to_plot = btc_data_full_df.index[-plot_history_days:]
    
    plt.plot(actual_historical_dates_to_plot, actual_historical_prices_to_plot, label='Recent Actual Price', color='blue')
    plt.plot(future_forecast_dates, predicted_future_prices, label=f'Forecasted Price (Next {FORECAST_HORIZON} Days from {forecast_start_date.strftime("%Y-%m-%d")})', color='red', linestyle='--')
    plt.title(f'Bitcoin Price Prediction (Forecast from {forecast_start_date.strftime("%Y-%m-%d")})')
    plt.xlabel('Date')
    plt.ylabel('Price (USD)')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig('btc_transformer_future_forecast_from_today.png')
    print("\nFuture forecast plot saved as btc_transformer_future_forecast_from_today.png")
    # plt.show()

if __name__ == '__main__':
    gpus = tf.config.experimental.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            print(f"Using GPU: {gpus}")
        except RuntimeError as e:
            print(e)
    else:
        print("No GPU found, using CPU.")
    main()
