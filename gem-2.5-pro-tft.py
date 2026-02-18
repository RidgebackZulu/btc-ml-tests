import pandas as pd
import numpy as np
import requests # For Blockchain.com API
import time     # For potential delays (less critical here usually)
from datetime import datetime, timezone # For date manipulation
import matplotlib.pyplot as plt
import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import EarlyStopping, LearningRateMonitor
from pytorch_forecasting import TimeSeriesDataSet, TemporalFusionTransformer
from pytorch_forecasting.data import GroupNormalizer
from pytorch_forecasting.metrics import QuantileLoss
import warnings
from pathlib import Path # For checking model path

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore")
pl.seed_everything(42) # For reproducibility
torch.set_float32_matmul_precision('medium')

# --- Configuration ---
API_SOURCE_NAME = "Blockchain.com"
CRYPTO_ID_DISPLAY = "BTC"       # For display purposes
VS_CURRENCY = "USD"             # Blockchain.com API provides USD prices

N_DAYS_HISTORY_CONTEXT = 300 # For plot context of historical data
N_DAYS_PREDICT = 30          # Days to predict into the future

# Model & Training parameters
MAX_ENCODER_LENGTH = 90   # How many past days the model sees for each sample
MAX_PREDICTION_LENGTH = N_DAYS_PREDICT
BATCH_SIZE = 32
N_EPOCHS = 50             # Set to a higher number for actual training (e.g., 50-100)
FAST_DEV_RUN = False      # Set to True for a quick test run (1 batch train, 1 batch val)

# --- 1. Fetch Data (Using Blockchain.com API) ---
print(f"Fetching Bitcoin prices from {API_SOURCE_NAME} API...")
days_to_fetch_total = (365 * 2) + MAX_ENCODER_LENGTH + MAX_PREDICTION_LENGTH + 30 # Extra buffer
bc_api_url = "https://api.blockchain.info/charts/market-price"
params = {
    "timespan": f"{days_to_fetch_total}days",
    "format": "json"
}
btc_data = pd.DataFrame()
fetch_successful = False
api_json_data = None
response_obj = None

try:
    print(f"Requesting data from {bc_api_url} with timespan: {params['timespan']}")
    response_obj = requests.get(bc_api_url, params=params, timeout=30)
    response_obj.raise_for_status()
    api_json_data = response_obj.json()
    if "values" not in api_json_data or not api_json_data["values"]:
        print(f"No 'values' data found in {API_SOURCE_NAME} API response. Exiting.")
        if api_json_data: print(f"API Response sample: {str(api_json_data)[:500]}")
        exit()
    price_points = api_json_data['values']
    if not price_points:
        print("Price points list from API is empty. Exiting.")
        exit()
    df_bc = pd.DataFrame(price_points)
    df_bc.rename(columns={'x': 'time', 'y': 'price'}, inplace=True)
    df_bc['date'] = pd.to_datetime(df_bc['time'], unit='s', utc=True).dt.tz_convert(None).dt.normalize()
    df_bc = df_bc[['date', 'price']].sort_values(by='date').drop_duplicates(subset=['date'], keep='last').reset_index(drop=True)
    btc_data = df_bc.copy()
    print(f"Fetched {len(btc_data)} daily price points from {API_SOURCE_NAME}.")
    fetch_successful = True
except requests.exceptions.Timeout:
    print(f"Timeout fetching data from {API_SOURCE_NAME}.")
except requests.exceptions.HTTPError as e:
    print(f"HTTP Error fetching data from {API_SOURCE_NAME}: {e}")
    if e.response is not None: print(f"Response status: {e.response.status_code}, Response text: {e.response.text[:500]}")
except requests.exceptions.RequestException as e:
    print(f"Request Error fetching data from {API_SOURCE_NAME}: {e}")
except (KeyError, ValueError) as e:
    print(f"Error parsing data from {API_SOURCE_NAME} (KeyError or ValueError): {e}")
    if api_json_data is not None: print(f"API response sample (parsed JSON): {str(api_json_data)[:500]}")
    elif response_obj is not None: print(f"API response text sample: {response_obj.text[:500]}")

if not fetch_successful or btc_data.empty:
    print("Data fetching failed or resulted in empty data. Exiting.")
    exit()
min_data_needed = MAX_ENCODER_LENGTH + MAX_PREDICTION_LENGTH + 60
if len(btc_data) < min_data_needed:
    print(f"Insufficient data fetched ({len(btc_data)} points). Need at least ~{min_data_needed} points.")
    exit()

# --- 2. Preprocess Data ---
print("Preprocessing data...")
df = btc_data[['date', 'price']].copy()
df['price'] = df['price'].ffill().bfill()
df = df.dropna()
if df.empty:
    print("Dataframe is empty after preprocessing. Exiting.")
    exit()
df["time_idx"] = (df["date"] - df["date"].min()).dt.days
df["group_id"] = f"{CRYPTO_ID_DISPLAY}-BLOCKCHAIN" # Column named 'group_id'

df["month"] = df.date.dt.month.astype(str).astype("category")
df["year"] = df.date.dt.year.astype(str).astype("category")
df["day_of_week"] = df.date.dt.dayofweek.astype(str).astype("category")
df["day_of_month"] = df.date.dt.day.astype(str).astype("category")
df["day_of_year"] = df.date.dt.dayofyear.astype(str).astype("category")

# --- 3. Create TimeSeriesDataSet ---
print("Creating TimeSeriesDataSet...")
max_time_idx_data = df["time_idx"].max()
training_cutoff = max_time_idx_data - MAX_PREDICTION_LENGTH
training_data = df[lambda x: x.time_idx <= training_cutoff]
if len(training_data) < MAX_ENCODER_LENGTH + 1 :
    print(f"Not enough data for training ({len(training_data)} points after split). Needs at least {MAX_ENCODER_LENGTH + 1} for one sequence.")
    exit()

target_normalizer = GroupNormalizer(
    groups=["group_id"], # CORRECTED: Use the column name
    transformation="softplus"
)

dataset = TimeSeriesDataSet(
    training_data,
    time_idx="time_idx",
    target="price",
    group_ids=["group_id"], # CORRECTED: Use the column name
    max_encoder_length=MAX_ENCODER_LENGTH,
    max_prediction_length=MAX_PREDICTION_LENGTH,
    static_categoricals=[],
    static_reals=[],
    time_varying_known_categoricals=["month", "year", "day_of_week", "day_of_month", "day_of_year"],
    time_varying_known_reals=[],
    time_varying_unknown_categoricals=[],
    time_varying_unknown_reals=["price"],
    target_normalizer=target_normalizer,
    add_relative_time_idx=True,
    add_target_scales=True,
    add_encoder_length=True,
    allow_missing_timesteps=True
)
validation_dataset = TimeSeriesDataSet.from_dataset(dataset, df, predict=True, stop_randomization=True)
train_dataloader = dataset.to_dataloader(train=True, batch_size=BATCH_SIZE, num_workers=0)
val_dataloader = validation_dataset.to_dataloader(train=False, batch_size=BATCH_SIZE * 2, num_workers=0)
if len(train_dataloader) == 0 or len(val_dataloader) == 0:
    print("Train or Validation Dataloader is empty. Not enough data to form sequences after splitting.")
    exit()
print(f"Training data from {training_data['date'].min().date()} to {training_data['date'].max().date()}")

# --- 4. Define and Train TFT Model ---
print("Defining TFT model...")
early_stop_callback = EarlyStopping(monitor="val_loss", min_delta=1e-4, patience=10, verbose=False, mode="min")
lr_monitor = LearningRateMonitor()
trainer = pl.Trainer(
    max_epochs=N_EPOCHS,
    accelerator="auto",
    enable_model_summary=True,
    gradient_clip_val=0.1,
    callbacks=[lr_monitor, early_stop_callback],
    fast_dev_run=FAST_DEV_RUN
)
tft = TemporalFusionTransformer.from_dataset(
    dataset,
    learning_rate=0.01,
    hidden_size=32,
    attention_head_size=4,
    dropout=0.1,
    hidden_continuous_size=16,
    output_size=7,
    loss=QuantileLoss(),
    log_interval=10,
    reduce_on_plateau_patience=4,
)
print(f"Number of parameters in network: {tft.size()/1e3:.1f}k")
print("Training model...")
trainer.fit(
    tft,
    train_dataloaders=train_dataloader,
    val_dataloaders=val_dataloader,
)
best_model_path_str = trainer.checkpoint_callback.best_model_path if trainer.checkpoint_callback else None
best_tft = None
if best_model_path_str and Path(best_model_path_str).exists():
    print(f"Loading best model from path: {best_model_path_str}")
    best_tft = TemporalFusionTransformer.load_from_checkpoint(best_model_path_str)
else:
    print("No best model checkpoint found or path invalid. Using the model's current state.")
    if best_model_path_str: print(f"(Looked for: {best_model_path_str})")
    best_tft = tft

# --- 5. Make Predictions ---
print(f"Making predictions for the next {N_DAYS_PREDICT} days...")
df_sorted_for_pred = df.sort_values("time_idx")
encoder_data = df_sorted_for_pred.tail(MAX_ENCODER_LENGTH)
if len(encoder_data) < MAX_ENCODER_LENGTH:
     print(f"Warning: Encoder data for prediction has only {len(encoder_data)} points (expected {MAX_ENCODER_LENGTH}). Predictions might be less reliable.")
raw_predictions = best_tft.predict(encoder_data, mode="quantiles")
predicted_quantiles = raw_predictions[0].cpu().numpy()
median_idx = best_tft.loss.quantiles.index(0.5)
future_predicted_prices = predicted_quantiles[:, median_idx]
last_historical_date = df_sorted_for_pred['date'].max()
future_dates = pd.date_range(start=last_historical_date + pd.Timedelta(days=1), periods=N_DAYS_PREDICT)
if len(future_predicted_prices) != N_DAYS_PREDICT:
    print(f"Warning: Prediction length ({len(future_predicted_prices)}) differs from N_DAYS_PREDICT ({N_DAYS_PREDICT}). Adjusting plot range.")
    min_len = min(len(future_predicted_prices), N_DAYS_PREDICT)
    future_predicted_prices = future_predicted_prices[:min_len]
    future_dates = future_dates[:min_len]
    predicted_quantiles = predicted_quantiles[:min_len, :]

# --- 6. Visualize Results ---
print("Visualizing results...")
plot_actuals_context = df_sorted_for_pred.tail(N_DAYS_HISTORY_CONTEXT)
plt.figure(figsize=(15, 7))
plt.plot(plot_actuals_context['date'], plot_actuals_context['price'], label=f"Historical Prices ({CRYPTO_ID_DISPLAY} - Last {N_DAYS_HISTORY_CONTEXT} days)", color='blue')
plt.plot(future_dates, future_predicted_prices, label=f"Predicted Prices (Next {len(future_dates)} Days - Median)", color='red', linestyle='--')
if predicted_quantiles.shape[1] == 7 and len(best_tft.loss.quantiles) == 7:
    try:
        lower_q_idx = best_tft.loss.quantiles.index(0.025)
        upper_q_idx = best_tft.loss.quantiles.index(0.975)
        plt.fill_between(
            future_dates,
            predicted_quantiles[:, lower_q_idx],
            predicted_quantiles[:, upper_q_idx],
            alpha=0.3, color='tomato', label=f"Prediction Quantiles ({best_tft.loss.quantiles[lower_q_idx]*100:.1f}% - {best_tft.loss.quantiles[upper_q_idx]*100:.1f}%)"
        )
    except ValueError:
        print("Could not find 0.025 or 0.975 quantiles for plotting bands. Using outer bands if available.")
        if predicted_quantiles.shape[1] > 1:
            plt.fill_between(
                future_dates,
                predicted_quantiles[:, 0],
                predicted_quantiles[:, -1],
                alpha=0.3, color='salmon', label=f"Prediction Quantiles (Outer Band)"
            )
        else:
            print("Not enough quantile bands to plot.")
plt.title(f"{CRYPTO_ID_DISPLAY} Price Prediction using TFT (Source: {API_SOURCE_NAME})")
plt.xlabel("Date")
plt.ylabel(f"Price ({VS_CURRENCY.upper()})")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
print(f"\n--- Predicted Prices (Median) for the next {len(future_dates)} days ---")
for i in range(len(future_dates)):
    print(f"{future_dates[i].strftime('%Y-%m-%d')}: ${future_predicted_prices[i]:.2f}")
print("\nScript finished.")