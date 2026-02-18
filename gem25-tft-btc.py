import datetime
import warnings
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytorch_lightning as pl
import torch
import yfinance as yf
from flask import Flask, render_template_string
from pytorch_forecasting import (TemporalFusionTransformer, TimeSeriesDataSet,
                                 QuantileLoss)
from pytorch_forecasting.data import GroupNormalizer
from pytorch_forecasting.metrics import MAE, SMAPE
from pytorch_lightning.callbacks import EarlyStopping, LearningRateMonitor
# from pytorch_lightning.loggers import TensorBoardLogger # Optional
from torch.utils.data import DataLoader
import traceback # For detailed error printing

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore")
pl.seed_everything(42) # Set seed for reproducibility

# --- Configuration ---
N_DAYS_HISTORY = 365 # Days of historical data to use for training
N_DAYS_FETCH = N_DAYS_HISTORY + 100 # Fetch more data for feature engineering / initial sequences
MAX_PREDICTION_LENGTH = 90 # Predict up to 90 days ahead
MAX_ENCODER_LENGTH = 60    # Use last 60 days to predict
BATCH_SIZE = 32           # Adjust based on memory
MAX_EPOCHS = 20           # <<< START LOW FOR TESTING (e.g., 5-10), Increase for potentially better results (e.g., 50-100)
ACCELERATOR = "cpu"       # Change to "gpu" if you have a CUDA-enabled GPU
DEVICES = 1               # Number of GPUs/CPUs to use
PLOT_HISTORY_DAYS = 180   # How many past days to show on the plot

# --- 1. Data Fetching (Robust MultiIndex Handling) ---
def get_btc_data(days_to_fetch=N_DAYS_FETCH):
    """Downloads BTC-USD daily data and handles potential MultiIndex columns."""
    print(f"Fetching last {days_to_fetch} days of BTC-USD data...")
    end_date = datetime.date.today()
    start_date = end_date - datetime.timedelta(days=days_to_fetch)
    try:
        btc_data_raw = yf.download("BTC-USD", start=start_date, end=end_date, interval="1d")

        if btc_data_raw.empty:
            raise ValueError("No data fetched. Check ticker symbol or date range.")

        print(f"Fetched {len(btc_data_raw)} data points. Initial columns: {btc_data_raw.columns}")

        # --- Robust Handling of Columns ---
        # 1. Select only the 'Close' column, handling potential MultiIndex
        if isinstance(btc_data_raw.columns, pd.MultiIndex):
            print("Detected MultiIndex columns, selecting 'Close'.")
            try:
                if ('Close', 'BTC-USD') in btc_data_raw.columns:
                    btc_data = btc_data_raw[[('Close', 'BTC-USD')]].copy()
                elif 'Close' in btc_data_raw.columns.get_level_values(0):
                     close_cols = [col for col in btc_data_raw.columns if col[0] == 'Close']
                     btc_data = btc_data_raw[[close_cols[0]]].copy()
                else:
                     raise KeyError("Could not find 'Close' column in MultiIndex.")
                btc_data.columns = ['Close'] # Rename the column to simple 'Close'
            except KeyError as e:
                 print(f"Error selecting 'Close' from MultiIndex: {e}. Available columns: {btc_data_raw.columns}")
                 raise
        elif 'Close' in btc_data_raw.columns:
             print("Detected single-level columns, selecting 'Close'.")
             btc_data = btc_data_raw[['Close']].copy() # Select 'Close' and ensure it's a DataFrame
        else:
            raise ValueError(f"Could not find 'Close' column. Available columns: {btc_data_raw.columns}")

        # 2. Ensure the index is a DatetimeIndex
        if not isinstance(btc_data.index, pd.DatetimeIndex):
            print("Converting index to DatetimeIndex.")
            btc_data.index = pd.to_datetime(btc_data.index)

        # 3. Reset index to make 'Date' a column
        btc_data = btc_data.reset_index()

        # 4. Rename the date column to 'Date' if it's called something else
        date_col_name = btc_data.columns[0]
        if date_col_name != 'Date':
            print(f"Renaming date column '{date_col_name}' to 'Date'.")
            btc_data = btc_data.rename(columns={date_col_name: 'Date'})

        # Ensure correct final columns
        if not all(col in btc_data.columns for col in ['Date', 'Close']):
             raise ValueError(f"Preprocessing failed: Expected columns ['Date', 'Close'], got {btc_data.columns}")

        print(f"Processed data columns: {btc_data.columns}")
        return btc_data[['Date', 'Close']]

    except Exception as e:
        print(f"Error fetching or processing data: {e}")
        traceback.print_exc() # Print detailed traceback for debugging
        return None

# --- 2. Data Preprocessing (Simplified Filtering & Checks) ---
# --- 2. Data Preprocessing (Add add_nan=True) ---
# --- 2. Data Preprocessing (Using add_nan=True) ---
# --- 2. Data Preprocessing (Remove add_nan argument) ---
def preprocess_data(df):
    """Preprocesses data for TimeSeriesDataSet."""
    print("Preprocessing data...")
    if df is None or df.empty or 'Date' not in df.columns or 'Close' not in df.columns:
        print("Invalid DataFrame passed to preprocess_data.")
        return None, None, None

    df = df.copy()

    # Ensure Date column is datetime
    try:
        df['Date'] = pd.to_datetime(df['Date'])
    except Exception as e:
        print(f"Error converting 'Date' column to datetime: {e}")
        return None, None, None

    df = df.sort_values('Date')
    df = df.dropna(subset=['Close']) # Drop rows where target is missing

    if df.empty:
        print("DataFrame is empty after dropping NaNs.")
        return None, None, None

    # Add time index relative to the start of the *entire* fetched dataset
    df["time_idx"] = (df["Date"] - df["Date"].min()).dt.days

    # Add group ID (only one time series)
    df["group_id"] = "BTC"
    df["group_id"] = df["group_id"].astype(str) # Ensure group ID is string

    # Create time features (known covariates)
    df["month"] = df.Date.dt.month.astype(str)
    df["dayofweek"] = df.Date.dt.dayofweek.astype(str)
    df["dayofyear"] = df.Date.dt.dayofyear.astype(str)
    df["year"] = df.Date.dt.year.astype(str)

    # Define training/validation split point based on time_idx
    max_time_idx = df["time_idx"].max()
    training_cutoff_idx = max_time_idx - MAX_PREDICTION_LENGTH
    print(f"Total available time indices: {df['time_idx'].min()} to {max_time_idx} (Length: {len(df)})")
    print(f"Max encoder length: {MAX_ENCODER_LENGTH}, Max prediction length: {MAX_PREDICTION_LENGTH}")
    print(f"Required sequence length for a single prediction point: {MAX_ENCODER_LENGTH + MAX_PREDICTION_LENGTH}")
    print(f"Training cutoff time_idx (inclusive): {training_cutoff_idx}")

    # --- Check if enough data exists for training ---
    training_data_potential = df[df.time_idx <= training_cutoff_idx]
    print(f"Number of data points available up to cutoff_idx: {len(training_data_potential)}")
    if len(training_data_potential) < MAX_ENCODER_LENGTH:
         print(f"ERROR: Not enough historical data points ({len(training_data_potential)}) before the training cutoff to form even one encoder sequence of length {MAX_ENCODER_LENGTH}.")
         return None, None, None
    if not training_data_potential.empty:
        training_span = training_data_potential['time_idx'].max() - training_data_potential['time_idx'].min() + 1
        if training_span < MAX_ENCODER_LENGTH:
            print(f"ERROR: The time span within the training data ({training_span} days) is less than the required encoder length ({MAX_ENCODER_LENGTH}).")
            return None, None, None
    else:
        print(f"ERROR: No data points available up to the training cutoff index {training_cutoff_idx}.")
        return None, None, None


    # Define the TimeSeriesDataSet FOR TRAINING
    try:
        print(f"Attempting to create training TimeSeriesDataSet using data up to time_idx {training_cutoff_idx}")
        training_dataset = TimeSeriesDataSet(
            df[lambda x: x.time_idx <= training_cutoff_idx], # Pass only the training part
            time_idx="time_idx",
            target="Close",
            group_ids=["group_id"],
            max_encoder_length=MAX_ENCODER_LENGTH,
            max_prediction_length=MAX_PREDICTION_LENGTH,
            static_categoricals=[],
            time_varying_known_categoricals=["year", "month", "dayofweek", "dayofyear"],
            time_varying_known_reals=["time_idx"],
            time_varying_unknown_categoricals=[],
            time_varying_unknown_reals=["Close"],
            target_normalizer=GroupNormalizer(groups=["group_id"], transformation="softplus"),
            add_relative_time_idx=True,
            add_target_scales=True,
            add_encoder_length=True,
            allow_missing_timesteps=True,
            # --------> REMOVED add_nan ARGUMENT ENTIRELY <--------
            # Neither 'add_nan_categorical_predictor' nor 'add_nan' seem valid
            # for this version's __init__. Let's see if the KeyError returns
            # or if it handles unknown future categories implicitly/differently.
        )

        # Create validation set FROM the training dataset definition, using the ENTIRE dataframe
        print(f"Attempting to create validation TimeSeriesDataSet using full dataframe (predict=True)")
        validation_dataset = TimeSeriesDataSet.from_dataset(
            training_dataset, df, predict=True, stop_randomization=True
        )

        # Create dataloaders
        train_dataloader = training_dataset.to_dataloader(
            train=True, batch_size=BATCH_SIZE, num_workers=0, persistent_workers=False
        )
        val_dataloader = validation_dataset.to_dataloader(
            train=False, batch_size=BATCH_SIZE * 10, num_workers=0, persistent_workers=False
        )

        print("Preprocessing complete. Datasets and Dataloaders created.")
        return train_dataloader, val_dataloader, training_dataset

    except AssertionError as ae:
        print(f"----> ASSERTION ERROR during TimeSeriesDataSet creation: {ae}")
        traceback.print_exc()
        return None, None, None
    except KeyError as ke: # If this returns, the problem is real but needs a different fix
        print(f"----> KEY ERROR during TimeSeriesDataSet creation: {ke}")
        print("----> Unknown category encountered, but 'add_nan' args failed.")
        print("----> Further investigation needed for this library version.")
        traceback.print_exc()
        return None, None, None
    except TypeError as te: # Should not happen now, but keep for safety
         print(f"----> TYPE ERROR during TimeSeriesDataSet creation: {te}")
         traceback.print_exc()
         return None, None, None
    except Exception as e:
        print(f"Error creating TimeSeriesDataSet or DataLoaders: {e}")
        traceback.print_exc()
        return None, None, None

# --- REST OF THE SCRIPT REMAINS THE SAME ---
    """Preprocesses data for TimeSeriesDataSet."""
    print("Preprocessing data...")
    if df is None or df.empty or 'Date' not in df.columns or 'Close' not in df.columns:
        print("Invalid DataFrame passed to preprocess_data.")
        return None, None, None

    df = df.copy()

    # Ensure Date column is datetime
    try:
        df['Date'] = pd.to_datetime(df['Date'])
    except Exception as e:
        print(f"Error converting 'Date' column to datetime: {e}")
        return None, None, None

    df = df.sort_values('Date')
    df = df.dropna(subset=['Close']) # Drop rows where target is missing

    if df.empty:
        print("DataFrame is empty after dropping NaNs.")
        return None, None, None

    # Add time index relative to the start of the *entire* fetched dataset
    df["time_idx"] = (df["Date"] - df["Date"].min()).dt.days

    # Add group ID (only one time series)
    df["group_id"] = "BTC"
    df["group_id"] = df["group_id"].astype(str) # Ensure group ID is string

    # Create time features (known covariates)
    df["month"] = df.Date.dt.month.astype(str)
    df["dayofweek"] = df.Date.dt.dayofweek.astype(str)
    df["dayofyear"] = df.Date.dt.dayofyear.astype(str)
    df["year"] = df.Date.dt.year.astype(str)

    # Define training/validation split point based on time_idx
    max_time_idx = df["time_idx"].max()
    training_cutoff_idx = max_time_idx - MAX_PREDICTION_LENGTH
    print(f"Total available time indices: {df['time_idx'].min()} to {max_time_idx} (Length: {len(df)})")
    print(f"Max encoder length: {MAX_ENCODER_LENGTH}, Max prediction length: {MAX_PREDICTION_LENGTH}")
    print(f"Required sequence length for a single prediction point: {MAX_ENCODER_LENGTH + MAX_PREDICTION_LENGTH}")
    print(f"Training cutoff time_idx (inclusive): {training_cutoff_idx}")

    # --- Check if enough data exists for training ---
    training_data_potential = df[df.time_idx <= training_cutoff_idx]
    print(f"Number of data points available up to cutoff_idx: {len(training_data_potential)}")
    if len(training_data_potential) < MAX_ENCODER_LENGTH:
         print(f"ERROR: Not enough historical data points ({len(training_data_potential)}) before the training cutoff to form even one encoder sequence of length {MAX_ENCODER_LENGTH}.")
         print(f"Consider increasing N_DAYS_FETCH/N_DAYS_HISTORY or reducing MAX_ENCODER_LENGTH.")
         return None, None, None
    # Check if the span of the training data is sufficient
    if not training_data_potential.empty:
        training_span = training_data_potential['time_idx'].max() - training_data_potential['time_idx'].min() + 1
        if training_span < MAX_ENCODER_LENGTH:
            print(f"ERROR: The time span within the training data ({training_span} days) is less than the required encoder length ({MAX_ENCODER_LENGTH}).")
            return None, None, None
    else:
        print(f"ERROR: No data points available up to the training cutoff index {training_cutoff_idx}.")
        return None, None, None


    # Define the TimeSeriesDataSet FOR TRAINING
    try:
        print(f"Attempting to create training TimeSeriesDataSet using data up to time_idx {training_cutoff_idx}")
        training_dataset = TimeSeriesDataSet(
            df[lambda x: x.time_idx <= training_cutoff_idx], # Pass only the training part
            time_idx="time_idx",
            target="Close",
            group_ids=["group_id"],
            max_encoder_length=MAX_ENCODER_LENGTH,
            max_prediction_length=MAX_PREDICTION_LENGTH,
            static_categoricals=[],
            time_varying_known_categoricals=["year", "month", "dayofweek", "dayofyear"],
            time_varying_known_reals=["time_idx"],
            time_varying_unknown_categoricals=[],
            time_varying_unknown_reals=["Close"],
            target_normalizer=GroupNormalizer(groups=["group_id"], transformation="softplus"),
            add_relative_time_idx=True,
            add_target_scales=True,
            add_encoder_length=True,
            allow_missing_timesteps=True,
            # --------> USE THIS ARGUMENT INSTEAD <--------
            add_nan=True  # Allows unknown future categories like '2025' by treating them as NaN
        )

        # Create validation set FROM the training dataset definition, using the ENTIRE dataframe
        print(f"Attempting to create validation TimeSeriesDataSet using full dataframe (predict=True)")
        validation_dataset = TimeSeriesDataSet.from_dataset(
            training_dataset, df, predict=True, stop_randomization=True
        )

        # Create dataloaders
        train_dataloader = training_dataset.to_dataloader(
            train=True, batch_size=BATCH_SIZE, num_workers=0, persistent_workers=False
        )
        val_dataloader = validation_dataset.to_dataloader(
            train=False, batch_size=BATCH_SIZE * 10, num_workers=0, persistent_workers=False
        )

        print("Preprocessing complete. Datasets and Dataloaders created.")
        return train_dataloader, val_dataloader, training_dataset

    except AssertionError as ae:
        print(f"----> ASSERTION ERROR during TimeSeriesDataSet creation: {ae}")
        print("----> This usually means no valid sequences could be generated.")
        print("----> Check printed values: available data points vs required sequence length.")
        traceback.print_exc()
        return None, None, None
    except KeyError as ke: # Catch the specific KeyError too
        print(f"----> KEY ERROR during TimeSeriesDataSet creation: {ke}")
        print("----> This often means an unknown category was encountered (like a future year).")
        print("----> Ensure 'add_nan=True' is set in TimeSeriesDataSet init.")
        traceback.print_exc()
        return None, None, None
    except TypeError as te: # Catch the specific TypeError
         print(f"----> TYPE ERROR during TimeSeriesDataSet creation: {te}")
         print("----> This might indicate an incorrect keyword argument for your pytorch-forecasting version.")
         traceback.print_exc()
         return None, None, None
    except Exception as e:
        print(f"Error creating TimeSeriesDataSet or DataLoaders: {e}")
        traceback.print_exc()
        return None, None, None

# --- REST OF THE SCRIPT REMAINS THE SAME ---
# (get_btc_data, train_tft_model, make_predictions, create_plot, Flask app)
    """Preprocesses data for TimeSeriesDataSet."""
    print("Preprocessing data...")
    if df is None or df.empty or 'Date' not in df.columns or 'Close' not in df.columns:
        print("Invalid DataFrame passed to preprocess_data.")
        return None, None, None

    df = df.copy()

    # Ensure Date column is datetime
    try:
        df['Date'] = pd.to_datetime(df['Date'])
    except Exception as e:
        print(f"Error converting 'Date' column to datetime: {e}")
        return None, None, None

    df = df.sort_values('Date')
    df = df.dropna(subset=['Close']) # Drop rows where target is missing

    if df.empty:
        print("DataFrame is empty after dropping NaNs.")
        return None, None, None

    # Add time index relative to the start of the *entire* fetched dataset
    df["time_idx"] = (df["Date"] - df["Date"].min()).dt.days

    # Add group ID (only one time series)
    df["group_id"] = "BTC"
    df["group_id"] = df["group_id"].astype(str) # Ensure group ID is string

    # Create time features (known covariates)
    df["month"] = df.Date.dt.month.astype(str)
    df["dayofweek"] = df.Date.dt.dayofweek.astype(str)
    df["dayofyear"] = df.Date.dt.dayofyear.astype(str)
    df["year"] = df.Date.dt.year.astype(str)

    # Define training/validation split point based on time_idx
    max_time_idx = df["time_idx"].max()
    training_cutoff_idx = max_time_idx - MAX_PREDICTION_LENGTH
    print(f"Total available time indices: {df['time_idx'].min()} to {max_time_idx} (Length: {len(df)})")
    print(f"Max encoder length: {MAX_ENCODER_LENGTH}, Max prediction length: {MAX_PREDICTION_LENGTH}")
    print(f"Required sequence length for a single prediction point: {MAX_ENCODER_LENGTH + MAX_PREDICTION_LENGTH}")
    print(f"Training cutoff time_idx (inclusive): {training_cutoff_idx}")

    # --- Check if enough data exists for training ---
    training_data_potential = df[df.time_idx <= training_cutoff_idx]
    print(f"Number of data points available up to cutoff_idx: {len(training_data_potential)}")
    if len(training_data_potential) < MAX_ENCODER_LENGTH:
         print(f"ERROR: Not enough historical data points ({len(training_data_potential)}) before the training cutoff to form even one encoder sequence of length {MAX_ENCODER_LENGTH}.")
         print(f"Consider increasing N_DAYS_FETCH/N_DAYS_HISTORY or reducing MAX_ENCODER_LENGTH.")
         return None, None, None
    # Check if the span of the training data is sufficient
    if not training_data_potential.empty:
        training_span = training_data_potential['time_idx'].max() - training_data_potential['time_idx'].min() + 1
        if training_span < MAX_ENCODER_LENGTH:
            print(f"ERROR: The time span within the training data ({training_span} days) is less than the required encoder length ({MAX_ENCODER_LENGTH}).")
            return None, None, None
    else:
        print(f"ERROR: No data points available up to the training cutoff index {training_cutoff_idx}.")
        return None, None, None


    # Define the TimeSeriesDataSet FOR TRAINING
    try:
        print(f"Attempting to create training TimeSeriesDataSet using data up to time_idx {training_cutoff_idx}")
        training_dataset = TimeSeriesDataSet(
            df[lambda x: x.time_idx <= training_cutoff_idx], # Pass only the training part
            time_idx="time_idx",
            target="Close",
            group_ids=["group_id"],
            max_encoder_length=MAX_ENCODER_LENGTH,
            max_prediction_length=MAX_PREDICTION_LENGTH,
            static_categoricals=[],
            time_varying_known_categoricals=["year", "month", "dayofweek", "dayofyear"],
            time_varying_known_reals=["time_idx"],
            time_varying_unknown_categoricals=[],
            time_varying_unknown_reals=["Close"],
            target_normalizer=GroupNormalizer(groups=["group_id"], transformation="softplus"),
            add_relative_time_idx=True,
            add_target_scales=True,
            add_encoder_length=True,
            allow_missing_timesteps=True,
            # --------> ADD THIS LINE <--------
            add_nan_categorical_predictor=True # Allows unknown future categories like '2025'
            # Note: Older versions might use 'add_nan=True' directly in categorical lists,
            # but `add_nan_categorical_predictor=True` is the preferred way now for features
            # known in the future (predictors). Check docs if this exact name causes issues.
            # If `add_nan_categorical_predictor` is not recognized, try the older way:
            # time_varying_known_categoricals={"year": {"add_nan": True}, "month": {"add_nan": True}, ...} # Example
            # But `add_nan_categorical_predictor=True` should work for recent versions.

        )

        # Create validation set FROM the training dataset definition, using the ENTIRE dataframe
        print(f"Attempting to create validation TimeSeriesDataSet using full dataframe (predict=True)")
        validation_dataset = TimeSeriesDataSet.from_dataset(
            training_dataset, df, predict=True, stop_randomization=True
        )

        # Create dataloaders
        train_dataloader = training_dataset.to_dataloader(
            train=True, batch_size=BATCH_SIZE, num_workers=0, persistent_workers=False
        )
        val_dataloader = validation_dataset.to_dataloader(
            train=False, batch_size=BATCH_SIZE * 10, num_workers=0, persistent_workers=False
        )

        print("Preprocessing complete. Datasets and Dataloaders created.")
        return train_dataloader, val_dataloader, training_dataset

    except AssertionError as ae:
        # ... (rest of exception handling remains the same) ...
        print(f"----> ASSERTION ERROR during TimeSeriesDataSet creation: {ae}")
        print("----> This usually means no valid sequences could be generated.")
        print("----> Check printed values: available data points vs required sequence length.")
        print("----> Ensure N_DAYS_HISTORY is substantially larger than MAX_ENCODER_LENGTH + MAX_PREDICTION_LENGTH.")
        traceback.print_exc()
        return None, None, None
    except KeyError as ke: # Catch the specific KeyError too
        print(f"----> KEY ERROR during TimeSeriesDataSet creation: {ke}")
        print("----> This often means an unknown category was encountered (like a future year).")
        print("----> Ensure 'add_nan_categorical_predictor=True' is set in TimeSeriesDataSet init.")
        traceback.print_exc()
        return None, None, None
    except Exception as e:
        print(f"Error creating TimeSeriesDataSet or DataLoaders: {e}")
        traceback.print_exc()
        return None, None, None

# --- REST OF THE SCRIPT REMAINS THE SAME ---
# (get_btc_data, train_tft_model, make_predictions, create_plot, Flask app)
    """Preprocesses data for TimeSeriesDataSet."""
    print("Preprocessing data...")
    if df is None or df.empty or 'Date' not in df.columns or 'Close' not in df.columns:
        print("Invalid DataFrame passed to preprocess_data.")
        return None, None, None

    df = df.copy()

    # Ensure Date column is datetime
    try:
        df['Date'] = pd.to_datetime(df['Date'])
    except Exception as e:
        print(f"Error converting 'Date' column to datetime: {e}")
        return None, None, None

    df = df.sort_values('Date')
    df = df.dropna(subset=['Close']) # Drop rows where target is missing

    if df.empty:
        print("DataFrame is empty after dropping NaNs.")
        return None, None, None

    # Add time index relative to the start of the *entire* fetched dataset
    df["time_idx"] = (df["Date"] - df["Date"].min()).dt.days

    # Add group ID (only one time series)
    df["group_id"] = "BTC"
    df["group_id"] = df["group_id"].astype(str) # Ensure group ID is string

    # Create time features (known covariates)
    df["month"] = df.Date.dt.month.astype(str)
    df["dayofweek"] = df.Date.dt.dayofweek.astype(str)
    df["dayofyear"] = df.Date.dt.dayofyear.astype(str)
    df["year"] = df.Date.dt.year.astype(str)

    # Define training/validation split point based on time_idx
    max_time_idx = df["time_idx"].max()
    training_cutoff_idx = max_time_idx - MAX_PREDICTION_LENGTH
    print(f"Total available time indices: {df['time_idx'].min()} to {max_time_idx} (Length: {len(df)})")
    print(f"Max encoder length: {MAX_ENCODER_LENGTH}, Max prediction length: {MAX_PREDICTION_LENGTH}")
    print(f"Required sequence length for a single prediction point: {MAX_ENCODER_LENGTH + MAX_PREDICTION_LENGTH}")
    print(f"Training cutoff time_idx (inclusive): {training_cutoff_idx}")

    # --- Check if enough data exists for training ---
    training_data_potential = df[df.time_idx <= training_cutoff_idx]
    print(f"Number of data points available up to cutoff_idx: {len(training_data_potential)}")
    if len(training_data_potential) < MAX_ENCODER_LENGTH:
         print(f"ERROR: Not enough historical data points ({len(training_data_potential)}) before the training cutoff to form even one encoder sequence of length {MAX_ENCODER_LENGTH}.")
         print(f"Consider increasing N_DAYS_FETCH/N_DAYS_HISTORY or reducing MAX_ENCODER_LENGTH.")
         return None, None, None
    # Check if the span of the training data is sufficient
    if not training_data_potential.empty:
        training_span = training_data_potential['time_idx'].max() - training_data_potential['time_idx'].min() + 1
        if training_span < MAX_ENCODER_LENGTH:
            print(f"ERROR: The time span within the training data ({training_span} days) is less than the required encoder length ({MAX_ENCODER_LENGTH}).")
            return None, None, None
    else:
        print(f"ERROR: No data points available up to the training cutoff index {training_cutoff_idx}.")
        return None, None, None


    # Define the TimeSeriesDataSet FOR TRAINING
    try:
        print(f"Attempting to create training TimeSeriesDataSet using data up to time_idx {training_cutoff_idx}")
        training_dataset = TimeSeriesDataSet(
            df[lambda x: x.time_idx <= training_cutoff_idx], # Pass only the training part
            time_idx="time_idx",
            target="Close",
            group_ids=["group_id"],
            max_encoder_length=MAX_ENCODER_LENGTH,
            max_prediction_length=MAX_PREDICTION_LENGTH,
            static_categoricals=[],
            time_varying_known_categoricals=["year", "month", "dayofweek", "dayofyear"],
            time_varying_known_reals=["time_idx"],
            time_varying_unknown_categoricals=[],
            time_varying_unknown_reals=["Close"],
            target_normalizer=GroupNormalizer(groups=["group_id"], transformation="softplus"),
            add_relative_time_idx=True,
            add_target_scales=True,
            add_encoder_length=True,
            allow_missing_timesteps=True
        )

        # Create validation set FROM the training dataset definition, using the ENTIRE dataframe
        print(f"Attempting to create validation TimeSeriesDataSet using full dataframe (predict=True)")
        # This uses the ENTIRE df, and `from_dataset` figures out the validation sequences automatically
        validation_dataset = TimeSeriesDataSet.from_dataset(
            training_dataset, df, predict=True, stop_randomization=True
        )

        # Create dataloaders
        train_dataloader = training_dataset.to_dataloader(
            train=True, batch_size=BATCH_SIZE, num_workers=0, persistent_workers=False
        )
        val_dataloader = validation_dataset.to_dataloader(
            train=False, batch_size=BATCH_SIZE * 10, num_workers=0, persistent_workers=False
        )

        print("Preprocessing complete. Datasets and Dataloaders created.")
        return train_dataloader, val_dataloader, training_dataset

    except AssertionError as ae:
        print(f"----> ASSERTION ERROR during TimeSeriesDataSet creation: {ae}")
        print("----> This usually means no valid sequences could be generated.")
        print("----> Check printed values: available data points vs required sequence length.")
        print("----> Ensure N_DAYS_HISTORY is substantially larger than MAX_ENCODER_LENGTH + MAX_PREDICTION_LENGTH.")
        traceback.print_exc()
        return None, None, None
    except Exception as e:
        print(f"Error creating TimeSeriesDataSet or DataLoaders: {e}")
        traceback.print_exc()
        return None, None, None

# --- 3. Model Training ---
def train_tft_model(train_loader, val_loader, training_ds):
    """Trains the Temporal Fusion Transformer model."""
    if train_loader is None or val_loader is None:
        print("Skipping training due to invalid dataloaders.")
        return None

    print("Setting up TFT model and trainer...")
    # Configure callbacks
    early_stop_callback = EarlyStopping(monitor="val_loss", min_delta=1e-4, patience=5, verbose=True, mode="min") # Increased patience slightly
    lr_logger = LearningRateMonitor()
    # logger = TensorBoardLogger("lightning_logs") # Optional

    # Setup trainer
    trainer = pl.Trainer(
        max_epochs=MAX_EPOCHS,
        accelerator=ACCELERATOR,
        devices=DEVICES,
        enable_model_summary=True,
        gradient_clip_val=0.1,
        # limit_train_batches=30, # Uncomment to limit batches/epoch for faster testing runs
        # limit_val_batches=3,   # Uncomment for faster validation runs
        callbacks=[lr_logger, early_stop_callback],
        # logger=logger,
        enable_checkpointing=True,
        log_every_n_steps=10,
    )

    # Initialize TFT model
    tft = TemporalFusionTransformer.from_dataset(
        training_ds,
        learning_rate=0.01, # Potentially start lower
        hidden_size=32,
        attention_head_size=2,
        dropout=0.15,
        hidden_continuous_size=16,
        output_size=7, # Default quantiles: [0.02, 0.1, 0.25, 0.5, 0.75, 0.9, 0.98]
        loss=QuantileLoss(),
        optimizer="AdamW",
        reduce_on_plateau_patience=4,
    )
    print(f"Number of parameters in network: {tft.size()/1e3:.1f}k")

    # Fit the model
    print(f"Starting model training for max {MAX_EPOCHS} epochs...")
    try:
        trainer.fit(
            tft,
            train_dataloaders=train_loader,
            val_dataloaders=val_loader,
        )
        print("Training finished.")

        # Load best model checkpoint
        best_model_path = trainer.checkpoint_callback.best_model_path
        if best_model_path and os.path.exists(best_model_path):
             print(f"Loading best model from: {best_model_path}")
             best_tft = TemporalFusionTransformer.load_from_checkpoint(best_model_path)
             return best_tft
        else:
             print("Could not find best model checkpoint path. Returning last model state (might not be the best).")
             tft.eval() # Ensure model is in eval mode
             return tft

    except Exception as e:
        print(f"Error during training: {e}")
        traceback.print_exc()
        # Fallback: Try to load the last saved checkpoint if available
        last_ckpt_path = getattr(trainer.checkpoint_callback, 'last_model_path', None)
        if last_ckpt_path and os.path.exists(last_ckpt_path):
             print(f"Attempting to load last checkpoint: {last_ckpt_path}")
             try:
                 return TemporalFusionTransformer.load_from_checkpoint(last_ckpt_path)
             except Exception as load_e:
                 print(f"Failed to load last checkpoint: {load_e}")
        print("No usable model checkpoint found after training error.")
        return None

# --- 4. Prediction (Corrected Inverse Transform & Quantile Indexing) ---
def make_predictions(model, dataloader, training_ds):
    """Generates predictions for the future."""
    if model is None or dataloader is None or training_ds is None:
         print("Skipping prediction due to missing model, dataloader, or dataset.")
         return None, None

    print("Generating predictions...")
    try:
        # Ensure model is on the correct device and in eval mode
        model.eval()
        if ACCELERATOR == 'gpu':
            model.to('cuda')

        # Predict using the validation dataloader as context
        # Pass accelerator to predict function's trainer_kwargs if needed
        predict_kwargs = {}
        if ACCELERATOR:
             predict_kwargs['accelerator'] = ACCELERATOR
             if DEVICES:
                 predict_kwargs['devices'] = DEVICES

        raw_predictions, x = model.predict(
            dataloader,
            mode="quantiles",
            return_x=True,
            # trainer_kwargs=predict_kwargs # Pass accelerator/devices if issues arise
        )

        # Find the prediction for the sequence ending at the latest time_idx in the batch
        last_encoder_time_idx = x['encoder_time_idx'][:, -1]
        last_sequence_idx = torch.argmax(last_encoder_time_idx).item()
        print(f"Selecting prediction sequence index: {last_sequence_idx} (based on latest encoder time)")
        raw_pred_single = raw_predictions[last_sequence_idx] # Shape: [MAX_PREDICTION_LENGTH, N_QUANTILES]

        # --- Create future dates ---
        # Get the last date from the original data used to *create* the datasets
        last_historical_date = df['Date'].max() # Use the df passed to preprocess_data
        # last_historical_date = training_ds.data['time'].max() # Alternative if df isn't accessible

        future_dates = pd.date_range(last_historical_date + pd.Timedelta(days=1), periods=MAX_PREDICTION_LENGTH)
        print(f"Predicting from {future_dates[0].date()} to {future_dates[-1].date()}")

        # --- Process Predictions ---
        quantiles = model.hparams.loss.quantiles # Get actual quantiles used
        print(f"Model trained with quantiles: {quantiles}")
        # Find indices for 0.1, 0.5, 0.9 robustly
        q_01_idx = np.argmin(np.abs(np.array(quantiles) - 0.1))
        q_05_idx = np.argmin(np.abs(np.array(quantiles) - 0.5))
        q_09_idx = np.argmin(np.abs(np.array(quantiles) - 0.9))
        print(f"Using quantile indices - P10: {q_01_idx}, P50: {q_05_idx}, P90: {q_09_idx}")

        pred_df = pd.DataFrame({
            'Date': future_dates,
            'Prediction_Low (P10)': raw_pred_single[:, q_01_idx].cpu().numpy(),
            'Prediction_Median (P50)': raw_pred_single[:, q_05_idx].cpu().numpy(),
            'Prediction_High (P90)': raw_pred_single[:, q_09_idx].cpu().numpy(),
        })

        # --- Inverse transform predictions ---
        target_scaler = training_ds.target_normalizer
        group_id_value = training_ds.data[training_ds.group_ids[0]].iloc[0] # Get the actual group_id value ('BTC')

        for col in ['Prediction_Low (P10)', 'Prediction_Median (P50)', 'Prediction_High (P90)']:
            raw_values = torch.tensor(pred_df[col].values).float()
            # Create DataFrame structure expected by GroupNormalizer.inverse_transform
            scaled_data = pd.DataFrame({
                training_ds.target: raw_values.numpy(),
                training_ds.group_ids[0]: group_id_value
            })
            # Perform inverse transform
            inversed_data = target_scaler.inverse_transform(scaled_data)
            pred_df[col] = inversed_data[training_ds.target].values

        # --- Get historical data for plotting ---
        # Extract from the original full dataframe used in preprocessing
        data_for_plot = df[['Date', 'Close', training_ds.group_ids[0]]].copy()

        # Filter for the desired plot history window relative to the first prediction date
        plot_start_date = future_dates[0] - pd.Timedelta(days=PLOT_HISTORY_DAYS)
        historical_data_plot_scaled = data_for_plot[data_for_plot['Date'] >= plot_start_date].copy()

        # Inverse transform historical data
        historical_data_plot = target_scaler.inverse_transform(historical_data_plot_scaled)
        historical_data_plot = historical_data_plot[['Date', 'Close']].sort_values('Date') # Keep only relevant cols

        print("Predictions generated and processed.")
        return historical_data_plot, pred_df

    except Exception as e:
        print(f"Error during prediction or inverse transform: {e}")
        traceback.print_exc()
        return None, None

# --- 5. Visualization ---
def create_plot(historical_df, prediction_df):
    """Creates an interactive Plotly chart."""
    if historical_df is None or prediction_df is None or historical_df.empty or prediction_df.empty:
         print("Cannot create plot due to missing or empty data.")
         return None

    print("Creating Plotly chart...")
    fig = go.Figure()

    # Add historical data trace
    fig.add_trace(go.Scatter(
        x=historical_df['Date'],
        y=historical_df['Close'],
        mode='lines',
        name='Historical Close Price',
        line=dict(color='rgb(0, 0, 139)') # Dark Blue
    ))

    # Add prediction interval traces (P10 and P90)
    # Plot P10 first, then P90, then fill between them ('tonexty')
    fig.add_trace(go.Scatter(
        x=prediction_df['Date'],
        y=prediction_df['Prediction_Low (P10)'],
        mode='lines',
        line=dict(width=0), # No line for the boundary itself
        hoverinfo='skip',
        showlegend=False
    ))
    fig.add_trace(go.Scatter(
        x=prediction_df['Date'],
        y=prediction_df['Prediction_High (P90)'],
        mode='lines',
        line=dict(width=0), # No line for the boundary itself
        fillcolor='rgba(255, 69, 0, 0.2)', # Orangey-Red fill
        fill='tonexty', # Fill area between this trace (P90) and the previous one (P10)
        name='Prediction Interval (P10-P90)',
        hoverinfo='skip' # Skip hover info for the boundary lines
    ))

    # Add median prediction trace
    fig.add_trace(go.Scatter(
        x=prediction_df['Date'],
        y=prediction_df['Prediction_Median (P50)'],
        mode='lines',
        name='Predicted Median Price (P50)',
        line=dict(color='rgb(255, 69, 0)', dash='dash') # Orangey-Red dashed line
    ))

    # Update layout
    last_hist_date_str = historical_df['Date'].iloc[-1].strftime('%Y-%m-%d')
    pred_end_date_str = prediction_df['Date'].iloc[-1].strftime('%Y-%m-%d')
    fig.update_layout(
        title=f'Bitcoin (BTC-USD) Price: Historical ({PLOT_HISTORY_DAYS} days) & TFT Prediction ({MAX_PREDICTION_LENGTH} days)',
        xaxis_title='Date',
        yaxis_title='Price (USD)',
        hovermode='x unified',
        legend=dict(x=0.01, y=0.99, bgcolor='rgba(255,255,255,0.7)'),
        xaxis_range=[historical_df['Date'].min(), prediction_df['Date'].max()], # Ensure full range is visible
        yaxis=dict(tickformat="$,.0f"), # Format y-axis as currency
        template="plotly_white" # Cleaner template
    )

    print("Plot created.")
    return fig

# --- 6. Web Application ---
app = Flask(__name__)

# Store data globally within the app context to avoid re-fetching/re-processing on every request
# WARNING: This is simple; for production, consider proper caching or background jobs.
# Initialize with None
global_data = {
    "raw_data": None,
    "train_loader": None,
    "val_loader": None,
    "training_ds": None,
    "model": None,
    "hist_df": None,
    "pred_df": None,
    "last_run_status": "Not Run Yet",
    "last_error": None,
    "plot_html": None
}

HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>Bitcoin Price Prediction</title>
    <script src='https://cdn.plot.ly/plotly-latest.min.js'></script>
    <style>
        body { font-family: system-ui, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, Cantarell, 'Open Sans', 'Helvetica Neue', sans-serif; margin: 20px 40px; background-color: #f8f9fa; color: #212529; }
        h1 { text-align: center; color: #0d6efd; margin-bottom: 30px; }
        .container { background-color: #ffffff; padding: 25px; border-radius: 8px; box-shadow: 0 4px 8px rgba(0,0,0,0.05); margin-bottom: 25px; }
        .status { border-left: 5px solid #0d6efd; background-color: #e7f1ff; }
        .status h2 { font-size: 1.2em; margin-top: 0; color: #0a58ca; }
        .status p { margin-bottom: 5px; }
        .error { border-left-color: #dc3545; background-color: #f8d7da; }
        .error h2 { color: #b02a37; }
        .error p { color: #58151c; }
        .plot-container { padding: 10px; }
        strong { color: #0a58ca; }
        .error strong { color: #b02a37; }
        button { background-color: #0d6efd; color: white; padding: 10px 20px; border: none; border-radius: 5px; font-size: 1em; cursor: pointer; transition: background-color 0.2s; }
        button:hover { background-color: #0a58ca; }
        .button-container { text-align: center; margin-bottom: 20px;}
    </style>
</head>
<body>
    <h1>Temporal Fusion Transformer - Bitcoin Price Prediction</h1>

    <div class="button-container">
        <form method="POST" action="/run">
             <button type="submit">Run/Refresh Prediction Pipeline</button>
        </form>
    </div>

    <div class="container status {% if last_error %}error{% endif %}">
        <h2>Pipeline Status</h2>
        {% if last_error %}
            <p><strong>Status:</strong> <span style="color: #b02a37;">Failed</span></p>
            <p><strong>Error:</strong> {{ last_error }}</p>
        {% else %}
            <p><strong>Status:</strong> {{ last_run_status }}</p>
        {% endif %}
         <p>Using last <strong>{{ n_days_history }}</strong> days for training | Predicting next <strong>{{ max_prediction_length }}</strong> days</p>
         <p>Encoder: <strong>{{ max_encoder_length }} days</strong> | Max Epochs: <strong>{{ max_epochs }}</strong></p>
    </div>

    <div class="container plot-container">
        {% if plot_html %}
            {{ plot_html|safe }}
        {% elif last_run_status != "Not Run Yet" and not last_error %}
            <p>Plot is generating or was not created successfully in the last run.</p>
        {% elif not last_error %}
             <p>Click the 'Run/Refresh' button to generate the prediction.</p>
        {% else %}
             <p>Cannot display plot due to error in the pipeline.</p>
        {% endif %}
    </div>

</body>
</html>
"""

# Define global df to be accessible in make_predictions
df = None

@app.route('/')
def index():
    # Just render the template with the current state
    return render_template_string(
        HTML_TEMPLATE,
        plot_html=global_data["plot_html"],
        last_error=global_data["last_error"],
        last_run_status=global_data["last_run_status"],
        n_days_history=N_DAYS_HISTORY,
        max_prediction_length=MAX_PREDICTION_LENGTH,
        max_encoder_length=MAX_ENCODER_LENGTH,
        max_epochs=MAX_EPOCHS
    )

@app.route('/run', methods=['POST'])
def run_pipeline():
    global df # Make df accessible
    status = "Initializing..."
    global_data["last_error"] = None # Clear previous error
    global_data["plot_html"] = None # Clear previous plot
    start_time = datetime.datetime.now()

    try:
        # --- Stage 1: Data Fetching ---
        status = "Fetching data..."
        global_data["last_run_status"] = status
        raw_data = get_btc_data()
        if raw_data is None:
             raise ValueError("Failed to fetch data. Check console logs.")
        global_data["raw_data"] = raw_data
        # Assign to global df for potential use in make_predictions
        df = global_data["raw_data"]

        # --- Stage 2: Preprocessing ---
        status = "Preprocessing data..."
        global_data["last_run_status"] = status
        train_loader, val_loader, training_ds = preprocess_data(df)
        if train_loader is None or val_loader is None or training_ds is None:
            raise ValueError("Failed to preprocess data. Check console logs.")
        global_data["train_loader"] = train_loader
        global_data["val_loader"] = val_loader
        global_data["training_ds"] = training_ds

        # --- Stage 3: Model Training ---
        status = f"Training model (Max Epochs: {MAX_EPOCHS})... (This may take several minutes)"
        global_data["last_run_status"] = status
        # Render intermediate status? Not easily possible without AJAX/WebSockets
        model = train_tft_model(global_data["train_loader"], global_data["val_loader"], global_data["training_ds"])
        if model is None:
            raise RuntimeError("Model training failed or did not produce a usable model. Check console logs.")
        global_data["model"] = model

        # --- Stage 4: Prediction ---
        status = "Making predictions..."
        global_data["last_run_status"] = status
        hist_df, pred_df = make_predictions(global_data["model"], global_data["val_loader"], global_data["training_ds"])
        if pred_df is None or hist_df is None:
            raise ValueError("Failed to generate predictions. Check console logs.")
        global_data["hist_df"] = hist_df
        global_data["pred_df"] = pred_df

        # --- Stage 5: Plotting ---
        status = "Creating plot..."
        global_data["last_run_status"] = status
        fig = create_plot(global_data["hist_df"], global_data["pred_df"])
        if fig:
            global_data["plot_html"] = fig.to_html(full_html=False, include_plotlyjs='cdn')
            status = "Prediction complete. Displaying results."
            global_data["last_run_status"] = status
        else:
            status = "Plot generation failed."
            global_data["last_run_status"] = status
            global_data["last_error"] = "Could not create the plot after generating predictions."

    except Exception as e:
        print(f"An error occurred in the run_pipeline: {e}")
        traceback.print_exc() # Log detailed error to console
        global_data["last_error"] = f"Pipeline failed at stage '{status}': {e}"
        global_data["last_run_status"] = "Failed."

    end_time = datetime.datetime.now()
    print(f"Total pipeline execution time: {end_time - start_time}")

    # Redirect back to the main page to display results/errors
    return index()


if __name__ == '__main__':
    print(f"Starting Flask server on http://127.0.0.1:5001 (PID: {os.getpid()})")
    print("NOTE: Training happens *within* the '/run' request and can take time.")
    print("Set N_DAYS_HISTORY, MAX_ENCODER_LENGTH, MAX_EPOCHS appropriately.")
    # Run with debug=False and threaded=False for stability with PyTorch/Lightning in request
    app.run(host='0.0.0.0', port=5001, debug=False, threaded=False)